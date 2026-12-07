"""Exchange GPU control messages without importing the remote inference implementation."""

from __future__ import annotations

import asyncio
import hmac
import inspect
import json
import secrets

SERVICE = "psrl.env.GpuControl"
METHOD = f"/{SERVICE}/Call"
METHODS = {
    "replica": frozenset({
        "validate_env_sharing", "env_control_status", "acquire_env_command", "release_env_command",
        "validate_gpu_lending", "prepare_env_gpu", "return_env_gpu", "finish_env_gpu",
    }),
    "coordinator": frozenset({"prepare_env_gpu", "finish_env_gpu", "env_partition_status"}),
}


def _encode(value):
    return json.dumps(value, allow_nan=False, separators=(",", ":")).encode()


class ControlService:
    """Expose a bounded method set on the owner's existing asyncio event loop."""

    def __init__(self, target, kind):
        self.target = target
        self.kind = kind
        self.methods = METHODS[kind]
        self.token = secrets.token_urlsafe(32)
        self.pending = set()

    def descriptor(self, address):
        """Return plain data rather than a Ray handle to the inference actor."""
        return {"address": address, "kind": self.kind, "token": self.token}

    def register(self, server):
        import grpc

        handler = grpc.unary_unary_rpc_method_handler(
            self.call, request_deserializer=json.loads, response_serializer=_encode
        )
        server.add_generic_rpc_handlers((grpc.method_handlers_generic_handler(SERVICE, {"Call": handler}),))

    async def _invoke(self, request):
        try:
            result = getattr(self.target, request["method"])(*request.get("args", []), **request.get("kwargs", {}))
            if inspect.isawaitable(result):
                result = await result
            return {"result": result}
        except Exception as exc:
            return {"error": type(exc).__name__, "message": str(exc)}

    def _completed(self, task):
        self.pending.discard(task)
        if not task.cancelled():
            task.exception()

    async def call(self, request, context):
        import grpc

        token = dict(context.invocation_metadata()).get("authorization", "")
        if not hmac.compare_digest(token, self.token):
            await context.abort(grpc.StatusCode.PERMISSION_DENIED, "Invalid GPU control capability.")
        if not isinstance(request, dict) or request.get("method") not in self.methods:
            await context.abort(grpc.StatusCode.INVALID_ARGUMENT, "Unknown GPU control method.")
        # A disconnected caller must not cancel a partially completed ownership transition.
        task = asyncio.create_task(self._invoke(request))
        self.pending.add(task)
        task.add_done_callback(self._completed)
        return await asyncio.shield(task)


class _RemoteMethod:
    def __init__(self, client, name):
        self.client = client
        self.name = name

    async def remote(self, *args, **kwargs):
        return await self.client.call(self.name, *args, **kwargs)


class ControlClient:
    """Provide awaitable control methods using only JSON and a lazy gRPC channel."""

    def __init__(self, descriptor, timeout_s=60):
        if descriptor.get("kind") not in METHODS or not descriptor.get("address") or not descriptor.get("token"):
            raise ValueError("A complete GPU control descriptor is required.")
        if timeout_s <= 0:
            raise ValueError("GPU control timeout must be positive.")
        self.descriptor = dict(descriptor)
        self.timeout_s = float(timeout_s)
        self._channel = None

    def __getstate__(self):
        return self.descriptor, self.timeout_s

    def __setstate__(self, state):
        self.__init__(*state)

    def __getattr__(self, name):
        if name not in METHODS[self.descriptor["kind"]]:
            raise AttributeError(name)
        return _RemoteMethod(self, name)

    async def call(self, method, *args, **kwargs):
        import grpc

        if method not in METHODS[self.descriptor["kind"]]:
            raise ValueError("Unknown GPU control method.")
        if self._channel is None:
            self._channel = grpc.aio.insecure_channel(
                self.descriptor["address"], options=(("grpc.enable_retries", 0), ("grpc.enable_http_proxy", 0))
            )
        response = await self._channel.unary_unary(
            METHOD, request_serializer=_encode, response_deserializer=json.loads
        )(
            {"method": method, "args": args, "kwargs": kwargs},
            timeout=self.timeout_s,
            metadata=(("authorization", self.descriptor["token"]),),
        )
        if "error" in response:
            error = ValueError if response["error"] == "ValueError" else RuntimeError
            raise error(f"Remote GPU control {method}: {response['message']}")
        return response["result"]

    async def close(self):
        if self._channel is not None:
            await self._channel.close()
            self._channel = None


async def start_control_service(target, kind, host):
    """Start a control endpoint inside a process that already owns its implementation."""
    import grpc

    service = ControlService(target, kind)
    server = grpc.aio.server()
    service.register(server)
    address = f"[{host}]" if ":" in host and not host.startswith("[") else host
    port = server.add_insecure_port(f"{address}:0")
    if not port:
        raise RuntimeError("GPU control endpoint could not bind its node address.")
    await server.start()
    return server, service, service.descriptor(f"{address}:{port}")
