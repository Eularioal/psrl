"""Carry portable Science progress into engine request identifiers."""

from contextvars import ContextVar
from functools import wraps

ACTIVE_TRAJECTORY = ContextVar("paper_active_science_trajectory", default=None)


def request_id(original):
    state = ACTIVE_TRAJECTORY.get()
    if state is None:
        return original
    return f"dynarl/{len(state.tools)}/{original}"


def install_trajectory_context(cls):
    original = cls.advance

    @wraps(original)
    async def advance(self, *args, **kwargs):
        token = ACTIVE_TRAJECTORY.set(self)
        try:
            return await original(self, *args, **kwargs)
        finally:
            ACTIVE_TRAJECTORY.reset(token)

    cls.advance = advance
