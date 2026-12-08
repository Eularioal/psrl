"""Fence an idle training GPU through the existing model control transport."""

import asyncio


class ReleasedTrainingGate:
    """Admit environment commands only while an acknowledged training loan is open."""

    def __init__(self):
        self.condition = asyncio.Condition()
        self.epoch = 0
        self.offered = False
        self.borrowed = False
        self.closing = False
        self.owners = set()

    def validate_env_sharing(self, headroom_mb, margin_mb):
        return {"resident_sharing": False, "role": "training", "release_verification_required": True}

    def env_control_status(self):
        return {
            "shared_commands": dict.fromkeys(self.owners, "sleeping"),
            "partition_state": "sleeping" if self.borrowed and not self.closing else "restoring",
            "pending_operations": 0,
            "events": [],
            "epoch": self.epoch,
            "role": "training",
        }

    async def offer(self, epoch):
        async with self.condition:
            if epoch != self.epoch + 1 or self.owners or self.borrowed or self.offered or self.closing:
                raise RuntimeError("Training release must advance one epoch after the previous recall.")
            self.epoch = epoch
            self.offered = True

    async def borrow(self):
        async with self.condition:
            if not self.offered or self.borrowed or self.closing:
                raise RuntimeError("The training GPU is not available for a new loan.")
            self.borrowed = True

    async def close(self, *, final):
        async with self.condition:
            self.closing = True
            if final:
                self.offered = False
            await self.condition.wait_for(lambda: not self.owners)
            self.borrowed = False
            self.closing = False

    async def acquire_env_command(self, owner, reuse_sleeping=True):
        async with self.condition:
            if not self.offered or not self.borrowed or self.closing or not reuse_sleeping:
                return None
            self.owners.add(owner)
            return "sleeping"

    async def release_env_command(self, owner):
        async with self.condition:
            self.owners.discard(owner)
            self.condition.notify_all()
