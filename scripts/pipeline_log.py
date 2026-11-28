"""Console styling and the ingestion log shared by all pipeline stages."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

DEFAULT_LOG_DIR = Path(__file__).resolve().parents[1] / 'logs'
LOGGER_NAME = 'researchonit.ingestion'


class Ansi:
    RESET = "\033[0m"
    BOLD = "\033[1m"
    DIM = "\033[2m"
    ITALIC = "\033[3m"
    RED = "\033[31m"
    GREEN = "\033[32m"
    YELLOW = "\033[33m"
    BLUE = "\033[34m"
    MAGENTA = "\033[35m"
    CYAN = "\033[36m"
    GREY = "\033[90m"


def style(text: str, *codes: str) -> str:
    if not sys.stdout.isatty():
        return text
    return "".join(codes) + text + Ansi.RESET


def setup_ingestion_logging(log_dir: Path | str | None = None) -> logging.Logger:
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(logging.INFO)
    logger.propagate = False

    target_dir = Path(log_dir or DEFAULT_LOG_DIR).expanduser().resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    log_path = target_dir / 'ingestion.log'

    formatter = logging.Formatter('%(asctime)s %(levelname)s %(message)s')
    existing_files = {
        getattr(handler, 'baseFilename', None)
        for handler in logger.handlers
        if isinstance(handler, logging.FileHandler)
    }
    if str(log_path) not in existing_files:
        file_handler = logging.FileHandler(log_path, encoding='utf-8')
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    if not any(getattr(handler, '_ingestion_console', False) for handler in logger.handlers):
        # Console only shows warnings: the pipeline prints its own progress UI.
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(formatter)
        console_handler.setLevel(logging.WARNING)
        console_handler._ingestion_console = True  # type: ignore[attr-defined]
        logger.addHandler(console_handler)

    return logger


def log_pipeline_event(
    document: str,
    phase: str,
    message: str,
    log_dir: Path | str | None = None,
    level: int = logging.INFO,
) -> None:
    logger = setup_ingestion_logging(log_dir)
    logger.log(level, 'document=%s phase=%s %s', document, phase, message)
