"""Compare real Ray handle loading with JSON control endpoints using no GPU models."""

import argparse
import json
import os
import sys
import time
import uuid
from pathlib import Path

import ray
from psrl.workers.env_service.control_rpc import ControlClient, start_control_service
from psrl.workers.env_service.router import EnvRouterCore


class StartupRouter(EnvRouterCore):
    def snapshot(self):
        return dict(self.gpu_control_runtime_status(), pid=os.getpid(),
                    blocked=sorted(self._ledger._blocked_units),
                    active=sorted(self._gpu_commands.shared_servers))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    record = dict(scope='Actual Ray actor and gRPC control connection. No engine, weights or GPU work.',
                  started_at=time.time(), arms={})
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def save():
        args.output.write_text(json.dumps(record, indent=2)+'\n')

    save()
    started = time.monotonic()
    from psrl.workers.gen.vllm_async_server import PSRL_vLLMHttpServer
    record['driver_import_s'] = time.monotonic()-started

    class ProfileOnlyServer(PSRL_vLLMHttpServer):
        def __init__(self):
            self.owners = {}

        async def endpoint(self):
            server, service, descriptor = await start_control_service(self, 'replica', '127.0.0.1')
            self.control_server, self.control_service = server, service
            return descriptor

        async def validate_env_sharing(self, headroom_mb, margin_mb):
            if headroom_mb < 8+margin_mb:
                raise ValueError('Insufficient headroom.')
            return {'required_headroom_mb':8+margin_mb}

        def env_control_status(self):
            return {'shared_commands':dict(self.owners)}

        async def acquire_env_command(self, owner, reuse_sleeping=True):
            self.owners[owner]='resident'
            return 'resident'

        async def release_env_command(self, owner):
            self.owners.pop(owner, None)

    config = dict(node_policy='any', gpu_sharing={'safety_margin_mb':4}, units=[dict(
        unit_id='shared', node_ip='test', cpu_quota=1, memory_mb=4096, gpu_indices=[0],
        gpu_memory_mb=48000, max_containers=1, shared_rollout_replica_rank=0,
        model_headroom_mb=35, gpu_reservation='command')])
    handles=[]
    try:
        ray.init(address='local',num_cpus=2,num_gpus=0,include_dashboard=False,
                 namespace='control-rpc-'+uuid.uuid4().hex[:8],
                 _temp_dir='/tmp/crpc-'+uuid.uuid4().hex[:6],object_store_memory=100*1024*1024)
        server=ray.remote(num_cpus=1)(ProfileOnlyServer).remote()
        handles.append(server)
        descriptor=ray.get(server.endpoint.remote(),timeout=150)
        for arm in ('ray_handle','json_endpoint'):
            router=ray.remote(num_cpus=1)(StartupRouter).remote(config)
            handles.append(router)
            before=ray.get(router.snapshot.remote(),timeout=90)
            assert not before['torch_loaded'] and not before['inference_server_loaded']
            target=server if arm=='ray_handle' else ControlClient(descriptor)
            start=time.monotonic()
            ray.get(router.prepare_gpu_bindings.remote({'shared':target}, None),timeout=150)
            prepared=ray.get(router.snapshot.remote(),timeout=10)
            prepared_s=time.monotonic()-start
            ray.get(router.activate_gpu_bindings.remote(),timeout=30)
            after=ray.get(router.snapshot.remote(),timeout=10)
            ready_s=time.monotonic()-start
            start=time.monotonic()
            for _ in range(30):
                ray.get(router.shared_model_status.remote(),timeout=10)
            record['arms'][arm]=dict(before=before,prepared=prepared,after=after,
                                    binding_s=prepared_s,ready_s=ready_s,
                                    thirty_status_calls_s=time.monotonic()-start)
            assert prepared['blocked']==['shared'] and not prepared['active']
            assert after['active']==['shared']
            assert after['inference_server_loaded']==(arm=='ray_handle')
            ray.get(router.close_gpu_control_clients.remote(),timeout=10)
            ray.kill(router,no_restart=True)
            handles.remove(router)
            save()
        record['status']='complete'
    except BaseException as exc:
        record.update(status='failed',error=repr(exc))
        raise
    finally:
        for handle in handles:
            ray.kill(handle,no_restart=True)
        ray.shutdown()
        record['finished_at']=time.time()
        save()


if __name__=='__main__':
    main()
