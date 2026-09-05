"""Logging utils."""

import logging
import logging.handlers  # the submodule is not pulled in by `import logging` alone


def formatter(rank=None):
    prefix = f"[rank {rank}] " if rank is not None else ""
    return logging.Formatter(
        f"[%(asctime)-19.19s %(levelname)-1.1s] {prefix}%(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def warnings_only(record):
    """Keeps a worker rank's chatter out of the terminal without silencing its failures."""
    return record.levelno >= logging.WARNING


# holds every startup record until the run's handlers exist (with target=None the capacity
# trigger flushes nowhere); its removal from LOGGER marks the logger as configured
MEMORY_HANDLER = logging.handlers.MemoryHandler(capacity=100)

LOGGER = logging.getLogger("main")
LOGGER.setLevel(logging.DEBUG)
LOGGER.addHandler(MEMORY_HANDLER)
