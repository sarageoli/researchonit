import logging
import os
import sys
from pathlib import Path

import pytest

# The Settings panel's saved values (DATA_DIR/settings.json) never leak into tests.
os.environ['KB_SETTINGS_FILE'] = ''
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import pipeline_log  # noqa: E402


@pytest.fixture(autouse=True)
def no_model_discovery(monkeypatch):
    """Tests never query a real Ollama / local server / OpenAI for models."""
    from scripts import model_catalog

    monkeypatch.setattr(model_catalog, 'discover', lambda refresh=False: [])


@pytest.fixture(autouse=True)
def no_paper_repository_override(monkeypatch):
    """Tests choose the paper repository through SHARED_BIB_DIR or PAPERS_DIR
    themselves; an empty PAPERS_DIR from .env would hide SHARED_BIB_DIR."""
    monkeypatch.delenv('PAPERS_DIR', raising=False)


@pytest.fixture(autouse=True)
def fresh_model_health():
    """No model is "recently failed" at the start of a test."""
    from scripts import model_health

    model_health.reset()
    yield
    model_health.reset()


@pytest.fixture(autouse=True)
def isolated_data_dir(tmp_path, monkeypatch):
    """Keep test runs out of the real DATA_DIR (catalog.db)."""
    from kb import catalog
    from kb.config import get_settings

    from scripts import manifest_manager

    monkeypatch.setattr(get_settings(), 'data_dir', tmp_path / 'data')
    monkeypatch.setattr(manifest_manager, 'LEGACY_MANIFEST', tmp_path / 'no-legacy-manifest.json')
    yield
    catalog.close_all()


@pytest.fixture(autouse=True)
def isolated_ingestion_log(tmp_path, monkeypatch):
    """Keep test runs out of the real logs/ingestion.log."""
    logger = logging.getLogger(pipeline_log.LOGGER_NAME)
    saved = logger.handlers[:]
    logger.handlers.clear()
    monkeypatch.setattr(pipeline_log, 'DEFAULT_LOG_DIR', tmp_path / 'default_logs')
    yield
    for handler in logger.handlers:
        handler.close()
    logger.handlers[:] = saved
