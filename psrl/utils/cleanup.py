"""Attempt all registered cleanup actions while preserving the original failure."""

import logging
from contextlib import ExitStack, contextmanager

logger = logging.getLogger(__name__)


class CleanupError(RuntimeError):
    """Report cleanup failures when the protected operation itself succeeded."""

    def __init__(self, failures):
        self.failures = failures
        super().__init__(f"Resource cleanup failed: {[(name, repr(error)) for name, error in failures]!r}.")

    def __reduce__(self):
        return type(self), (self.failures,)


@contextmanager
def cleanup_scope():
    """Yield a registrar and close resources in reverse registration order."""
    failures = []
    primary = None
    stack = ExitStack()

    def attempt(name, callback):
        try:
            callback()
        except BaseException as error:
            failures.append((name, error))
            logger.error("Cleanup failed for %s.", name, exc_info=True)

    def register(name, callback):
        stack.callback(attempt, name, callback)

    try:
        yield register
    except BaseException as error:
        primary = error
        raise
    finally:
        stack.close()
        if failures and primary is None:
            raise CleanupError(failures) from failures[0][1]


def close_replay_buffer(trainer):
    """Close the buffer only if worker initialization created it."""
    buffer = getattr(trainer, "replay_buffer", None)
    if buffer is not None:
        buffer.close()
