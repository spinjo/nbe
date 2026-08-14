"""Logging utils."""

import logging
import logging.handlers  # submodule is not pulled in by `import logging` alone

FORMATTER = logging.Formatter(
    "[%(asctime)-19.19s %(levelname)-1.1s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
)

# Buffers records emitted before _init_logger configures the real handlers. capacity is NOT a bound
# here: with target=None the capacity trigger fires and flushes nowhere, so the buffer grows until a
# target is set -- which is fine for the handful of startup records, and why it is generous.
MEMORY_HANDLER = logging.handlers.MemoryHandler(capacity=100)
MEMORY_HANDLER.setFormatter(FORMATTER)

LOGGER = logging.getLogger("main")
LOGGER.setLevel(logging.DEBUG)
LOGGER.addHandler(MEMORY_HANDLER)
# Module-global: a second in-process experiment finds this True and skips _init_logger, so it keeps
# logging into the FIRST run's file. One run per process is the assumption.
LOGGING_INITIALIZED = False


class RankFilter(logging.Filter):
    """Drops a non-master rank's records BELOW warning; a worker's warnings and errors pass, tagged
    with the rank (a rank-local failure must not leave the run silent). Attached to the stream
    HANDLER (not the logger), so it also applies to the records MEMORY_HANDLER replays from before
    the logger was configured."""

    def __init__(self, is_master, rank=0):
        super().__init__()
        self.is_master = is_master
        self.rank = rank

    def filter(self, record):
        if self.is_master:
            return True
        if record.levelno < logging.WARNING:
            return False
        if not getattr(record, "rank_tagged", False):  # one record can reach several handlers
            record.msg, record.rank_tagged = f"[rank {self.rank}] {record.msg}", True
        return True


class FanOutHandler(logging.Handler):
    """Re-emits each record into several handlers. MEMORY_HANDLER takes exactly ONE target, so this
    is how the startup buffer (the run identity and the seed) reaches the log file AND the terminal."""

    def __init__(self, handlers):
        super().__init__(level=logging.DEBUG)
        self.handlers = list(handlers)

    def emit(self, record):
        for handler in self.handlers:
            if record.levelno >= handler.level:
                handler.handle(record)  # applies that handler's own filters (e.g. RankFilter)
