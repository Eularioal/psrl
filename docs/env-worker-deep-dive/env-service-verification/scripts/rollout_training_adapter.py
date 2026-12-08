"""Offer a physically released Megatron GPU and recall it before consuming training data."""

import json
import socket


def control_call(path, method, **payload):
    """Wait for a bounded ownership acknowledgement from the local resource controller."""
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
        connection.settimeout(360)
        connection.connect(path)
        connection.sendall(json.dumps({"method": method, **payload}).encode() + b"\n")
        with connection.makefile("rb") as stream:
            data = stream.readline(4 * 1024 * 1024)
        if not data.endswith(b"\n"):
            raise RuntimeError("Training ownership acknowledgement is truncated.")
        reply = json.loads(data)
        if "error" in reply:
            raise RuntimeError(reply["error"])
        if reply.get("epoch") != payload["epoch"]:
            raise RuntimeError("Training ownership acknowledgement has a stale epoch.")
        return reply


class RecallChannel:
    """Retain channel ordering while recalling GPU ownership after the first CPU result arrives."""

    def __init__(self, channel, recall):
        self.channel = channel
        self.recall = recall

    def __getattr__(self, name):
        return getattr(self.channel, name)

    def get(self, *args, **kwargs):
        if kwargs.get("async_op", False):
            raise ValueError("The fixed training adapter requires synchronous CPU batch reception.")
        result = self.channel.get(*args, **kwargs)
        # No broadcast, conversion, advantage calculation or model load may precede this acknowledgement.
        self.recall()
        return result


class PrefetchedChannel:
    """Return the already received first CPU result before continuing the original channel."""

    def __init__(self, channel, first):
        self.channel = channel
        self.first = first
        self.pending = True

    def __getattr__(self, name):
        return getattr(self.channel, name)

    def get(self, *args, **kwargs):
        if self.pending:
            if kwargs.get("async_op", False):
                raise ValueError("Prefetched training data requires synchronous channel consumption.")
            self.pending = False
            return self.first
        return self.channel.get(*args, **kwargs)


def actor_class():
    """Load the optional native backend only inside the author runtime environment."""
    import torch
    from rlinf.workers.actor.megatron_actor_worker import MegatronActor

    class BorrowableMegatronActor(MegatronActor):
        def sync_model_to_rollout(self):
            result = super().sync_model_to_rollout()
            if self._rank != 0:
                raise ValueError("The fixed native adapter requires one training rank.")
            self._offload_weight_and_optimizer()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            self.resource_epoch = getattr(self, "resource_epoch", 0) + 1
            reply = control_call(self.cfg.science.socket, "training_released", epoch=self.resource_epoch)
            if not reply.get("released_verified"):
                raise RuntimeError("The training GPU has no physical release acknowledgement.")
            self.resource_offered = True
            return result

        def recall_training(self):
            if getattr(self, "resource_offered", False):
                reply = control_call(self.cfg.science.socket, "training_recall", epoch=self.resource_epoch)
                if not reply.get("training_owned"):
                    raise RuntimeError("Training cannot resume before physical ownership returns.")
                self.resource_offered = False

        def get_batch(self, channel, tag=None):
            return super().get_batch(RecallChannel(channel, self.recall_training), tag=tag)

        def run_training(self, input_channel, *args, **kwargs):
            if getattr(self, "resource_offered", False):
                first = input_channel.get()
                self.recall_training()
                input_channel = PrefetchedChannel(input_channel, first)
            return super().run_training(input_channel, *args, **kwargs)

    return BorrowableMegatronActor
