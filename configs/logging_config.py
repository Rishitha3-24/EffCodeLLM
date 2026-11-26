"""
logging_config.py

Logging configuration for CodeAlchemist.
"""

import logging


LOG_FORMAT = (
    "%(asctime)s | %(levelname)s | %(filename)s | %(message)s"
)

DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

LOG_LEVEL = logging.INFO


def configure_logger():

    logging.basicConfig(
        level=LOG_LEVEL,
        format=LOG_FORMAT,
        datefmt=DATE_FORMAT,
    )

    return logging.getLogger("CodeAlchemist")