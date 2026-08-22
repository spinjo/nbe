"""Logging utils."""

import logging
import logging.handlers  # submodule is not pulled in by `import logging` alone

_FORMAT = "[%(asctime)-19.19s %(levelname)-1.1s] {prefix}%(message)s"
_DATEFMT = "%Y-%m-%d %H:%M:%S"

FORMATTER = logging.Formatter(_FORMAT.format(prefix=""), datefmt=_DATEFMT)


def rank_formatter(rank):
    """FORMATTER with the rank prefixed, so a worker's records stay attributable."""
    return logging.Formatter(_FORMAT.format(prefix=f"[rank {rank}] "), datefmt=_DATEFMT)


# buffers records emitted before _init_logger; with target=None the capacity trigger flushes
# nowhere, so it holds every startup record rather than the last `capacity` of them
MEMORY_HANDLER = logging.handlers.MemoryHandler(capacity=100)

LOGGER = logging.getLogger("main")
LOGGER.setLevel(logging.DEBUG)
LOGGER.addHandler(MEMORY_HANDLER)
# module-global: a second in-process experiment skips _init_logger and keeps logging into the
# FIRST run's file. One run per process is the assumption.
LOGGING_INITIALIZED = False


class RankFilter(logging.Filter):
    """On a worker rank, only warnings and errors pass (a rank-local failure must not be silent)."""

    def __init__(self, is_master):
        super().__init__()
        self.is_master = is_master

    def filter(self, record):
        return self.is_master or record.levelno >= logging.WARNING
