"""The run logger: buffered until the run directory exists, then to file and terminal."""

import logging
import logging.handlers  # the submodule is not pulled in by `import logging` alone

FORMATTER = logging.Formatter(
    "[%(asctime)-19.19s %(levelname)-1.1s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
)

# holds every startup record until the run's handlers exist (with target=None the capacity
# trigger flushes nowhere); its removal from LOGGER marks the logger as configured
MEMORY_HANDLER = logging.handlers.MemoryHandler(capacity=100)

LOGGER = logging.getLogger("main")
LOGGER.setLevel(logging.DEBUG)
LOGGER.addHandler(MEMORY_HANDLER)
