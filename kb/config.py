"""Central settings: ``.env`` is loaded here, once, for the whole process.

Modules that still read ``os.getenv`` directly import this module first
(``import kb.config``) so the environment is populated before they read it.
New settings belong in :class:`Settings`; the env names stay the same.
"""

from __future__ import annotations

import json
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import List

from dotenv import load_dotenv
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT_DIR = Path(__file__).resolve().parents[1]
ENV_FILE = ROOT_DIR / '.env'

# Variables set in the real environment before start-up: they win over both
# .env and the Settings panel.
PROCESS_ENV = frozenset(os.environ)
# Real environment variables win over .env (override=False).
load_dotenv(ENV_FILE, override=False)


def settings_file() -> Path:
    """Where the Settings panel saves its values (KB_SETTINGS_FILE, default
    DATA_DIR/settings.json). An empty KB_SETTINGS_FILE disables it (tests)."""
    explicit = os.environ.get('KB_SETTINGS_FILE')
    if explicit is not None:
        return Path(explicit).expanduser() if explicit else Path()
    data = Path(os.environ.get('DATA_DIR') or 'data').expanduser()
    return (data if data.is_absolute() else ROOT_DIR / data) / 'settings.json'


def load_ui_settings() -> dict:
    path = settings_file()
    if not path.name or not path.is_file():
        return {}
    try:
        values = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}
    return {str(k): str(v) for k, v in values.items()} if isinstance(values, dict) else {}


def apply_ui_settings(values: dict) -> None:
    """Settings panel values override .env, never the real environment.
    Only names the panel offers are applied (kb.settings.FIELDS)."""
    from kb.settings import FIELDS

    for name, value in values.items():
        if name in FIELDS and name not in PROCESS_ENV:
            os.environ[name] = value


apply_ui_settings(load_ui_settings())


def papers_dir_setting() -> str:
    """The paper repository folder as configured: PAPERS_DIR, or its older
    name SHARED_BIB_DIR when PAPERS_DIR is not set at all."""
    if 'PAPERS_DIR' in os.environ:
        return os.environ['PAPERS_DIR'].strip()
    return os.environ.get('SHARED_BIB_DIR', '').strip()


def _mark_started() -> None:
    from kb import settings

    settings.snapshot_startup()


_mark_started()


def loopback(url: str) -> str:
    """``localhost`` -> ``127.0.0.1`` in a URL. Python resolves ``localhost``
    to IPv6 ``::1`` first; when the server (e.g. Ollama) listens on IPv4 only,
    Windows spends about 2 s on the refused attempt before falling back, on
    every request. The IPv4 address goes straight there."""
    return re.sub(r'^(\w+://)localhost(?=[:/]|$)', r'\g<1>127.0.0.1', (url or '').strip(), flags=re.I)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(extra='ignore', case_sensitive=False)

    # Where runtime state lives (catalog, trash, backups). Relative paths are
    # resolved against the project root.
    data_dir: Path = Field(Path('data'), alias='DATA_DIR')

    # Web server. Only this machine can reach it unless WEB_UI_HOST is set.
    web_ui_host: str = Field('127.0.0.1', alias='WEB_UI_HOST')
    web_ui_port: int = Field(8000, alias='WEB_UI_PORT')
    # When set, every /api request must carry "Authorization: Bearer <token>"
    # (or ?token=<token> for links such as PDFs and downloads).
    web_ui_token: str = Field('', alias='WEB_UI_TOKEN')
    # Extra origins allowed to call the API from a browser (comma-separated).
    # The UI itself is same-origin and needs none.
    cors_origins_raw: str = Field('', alias='WEB_UI_CORS_ORIGINS')
    max_upload_mb: int = Field(200, alias='WEB_UI_MAX_UPLOAD_MB')

    # Ingestion by URL refuses private / loopback addresses unless enabled.
    ingest_allow_private_urls: bool = Field(False, alias='INGEST_ALLOW_PRIVATE_URLS')

    @field_validator('data_dir')
    @classmethod
    def _absolute(cls, value: Path) -> Path:
        return value if value.is_absolute() else ROOT_DIR / value

    @property
    def cors_origins(self) -> List[str]:
        return [origin.strip() for origin in self.cors_origins_raw.split(',') if origin.strip()]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


def library_dir() -> Path:
    """Folder of the library's PDFs (``LIBRARY_DIR``, default ``bib/articles``).
    Read from the environment each time so tests can point it elsewhere."""
    value = Path(os.getenv('LIBRARY_DIR') or 'bib/articles').expanduser()
    return value if value.is_absolute() else ROOT_DIR / value
