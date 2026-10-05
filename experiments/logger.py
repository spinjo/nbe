"""The run logger; the beans package logs through the same handlers."""

import logging

FORMATTER = logging.Formatter(
    "[%(asctime)-19.19s %(levelname)-1.1s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
)

LOGGER = logging.getLogger("main")
LIBRARY_LOGGER = logging.getLogger("beans")

_stream_handler = logging.StreamHandler()
_stream_handler.setFormatter(FORMATTER)
for _logger in (LOGGER, LIBRARY_LOGGER):
    _logger.setLevel(logging.DEBUG)
    _logger.addHandler(_stream_handler)
    _logger.propagate = False


def add_file_handler(path):
    handler = logging.FileHandler(path)
    handler.setFormatter(FORMATTER)
    for logger in (LOGGER, LIBRARY_LOGGER):
        logger.addHandler(handler)
