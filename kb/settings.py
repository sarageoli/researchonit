"""Settings panel: the main settings, editable from the UI.

Values are saved in ``DATA_DIR/settings.json`` and override ``.env``; a
variable set in the real environment wins over both (it is shown, locked).
API keys are not editable here and their values are never returned: the
panel only says which providers have one.

``live`` settings are read at each use and apply at once; the others are
read at start-up and apply after a restart (the response says which).
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any, Dict, List

_lock = threading.Lock()

# name -> label, group, type (path | text | int | bool | choice | model), live, help
FIELDS: Dict[str, Dict[str, Any]] = {
    'PAPERS_DIR': dict(label='Paper repository', group='Folders', type='path', live=True,
                       help='Your paper collection: one folder per paper with its PDF and summaries. Any folder, '
                            'any name; it can be its own Git repository or a synced cloud folder. Empty = off.'),
    'LIBRARY_DIR': dict(label='Inbox folder', group='Folders', type='path', live=True,
                        help='Where added and downloaded PDFs are stored before processing (relative to the project '
                             'or absolute).'),
    'PAPERS_EXPORT_SUMMARIES': dict(label='Write summaries to the repository', group='Folders', type='bool',
                                    live=True, help='After each summary, write it as Markdown into the paper\'s '
                                                    'repository folder. Notes you edited are never overwritten.'),
    'MODEL_LLM': dict(label='Chat model', group='Models', type='model', live=False, use='chat',
                      help='Default model for questions, as provider:model.'),
    'SUMMARIZATION_MODEL_NAME': dict(label='Summary model', group='Models', type='model', live=False, use='summary',
                                     help='Default model for summaries, as provider:model.'),
    'FACETS_MODEL': dict(label='Inventory model', group='Models', type='model', live=False, use='summary',
                         help='Model that extracts the inventory (empty = the summary model).'),
    'DEFAULT_SUMMARY_KIND': dict(label='Default summary', group='Summaries', type='choice', live=False,
                                 help='Summary kind proposed when adding papers.'),
    'SUMMARY_HISTORY_KEEP': dict(label='Earlier versions kept', group='Summaries', type='int', live=True,
                                 min=0, max=100, help='Regenerated summaries keep this many earlier versions per '
                                                      'kind (0 = none).'),
    'RAG_TOP_K': dict(label='Passages per answer', group='Search', type='int', live=False, min=1, max=50,
                      help='How many passages are retrieved for each question.'),
    'KB_PROFILE': dict(label='Inventory profile', group='Inventory', type='choice', live=False,
                       help='The categories the inventory extracts for your field (edit or create profiles in '
                            'Settings > Inventory profiles). After switching, extract the inventory again '
                            '(Library > select all > Re-extract inventory).'),
}
TRUE = {'1', 'true', 'yes', 'on'}


class SettingsError(ValueError):
    pass


def _choices(name: str) -> List[str]:
    if name == 'DEFAULT_SUMMARY_KIND':
        from scripts.summarization import available_summary_kinds

        return available_summary_kinds()
    if name == 'KB_PROFILE':
        from kb import profiles

        names = profiles.available()
        current_value = current(name)
        return names if current_value in names else [*names, current_value]  # e.g. a path set in .env
    return []


def _choice_labels(name: str) -> Dict[str, str]:
    if name == 'KB_PROFILE':
        from kb import profiles

        return {p['name']: f"{p['label']} ({p['name']})" for p in profiles.describe_all()}
    return {}


def _default(name: str) -> str:
    defaults = {'LIBRARY_DIR': 'bib/articles', 'PAPERS_EXPORT_SUMMARIES': 'true', 'SUMMARY_HISTORY_KEEP': '10',
                'DEFAULT_SUMMARY_KIND': 'structured_full', 'RAG_TOP_K': '8', 'KB_PROFILE': 'agent-security'}
    return defaults.get(name, '')


def current(name: str) -> str:
    if name == 'PAPERS_DIR':  # SHARED_BIB_DIR is the older name of the same setting
        from kb.config import papers_dir_setting

        return papers_dir_setting()
    value = os.getenv(name)
    return _default(name) if value is None else value


def _providers() -> List[Dict[str, Any]]:
    from scripts.providers import PROVIDERS, missing_setting

    return [{'name': name, 'local': p.local, 'configured': missing_setting(name) is None,
             'needs': missing_setting(name) or ''} for name, p in PROVIDERS.items()]


def describe() -> Dict[str, Any]:
    from kb.config import PROCESS_ENV, load_ui_settings, settings_file

    saved = load_ui_settings()
    fields = []
    for name, spec in FIELDS.items():
        locked = name in PROCESS_ENV
        fields.append({'name': name, **spec, 'value': current(name), 'saved': name in saved,
                       'locked': locked, 'choices': _choices(name), 'choice_labels': _choice_labels(name)})
    return {'fields': fields, 'providers': _providers(), 'file': str(settings_file()),
            'restart_needed': sorted(n for n in pending_restart())}


_STARTUP: Dict[str, Any] = {}


def snapshot_startup() -> None:
    """Called by kb.config once .env and the saved panel values are applied."""
    _STARTUP.update({name: os.getenv(name) for name in FIELDS})


def pending_restart() -> List[str]:
    """Saved start-up settings that differ from what this process started with."""
    return [n for n, spec in FIELDS.items() if not spec['live'] and os.getenv(n) != _STARTUP.get(n)]


def _validate(name: str, raw: Any) -> str:
    spec = FIELDS[name]
    value = '' if raw is None else str(raw).strip()
    if any(ord(c) < 32 for c in value):
        raise SettingsError(f'{spec["label"]}: control characters are not allowed.')
    kind = spec['type']
    if kind == 'bool':
        return 'true' if value.lower() in TRUE else 'false'
    if kind == 'int':
        try:
            number = int(value)
        except ValueError:
            raise SettingsError(f'{spec["label"]}: a whole number is needed.') from None
        if not spec.get('min', number) <= number <= spec.get('max', number):
            raise SettingsError(f'{spec["label"]}: between {spec["min"]} and {spec["max"]}.')
        return str(number)
    if kind == 'choice':
        if value not in _choices(name):
            raise SettingsError(f'{spec["label"]}: one of {", ".join(_choices(name))}.')
        return value
    if kind == 'path':
        if not value:
            if name == 'LIBRARY_DIR':
                raise SettingsError('Inbox folder: a folder is needed.')
            return ''
        from kb.config import ROOT_DIR

        path = Path(value).expanduser()
        path = path if path.is_absolute() else ROOT_DIR / path
        if not path.is_dir():
            raise SettingsError(f'{spec["label"]}: {value} is not an existing folder.')
        return value.replace('\\', '/')
    if kind == 'model':
        if not value:
            if name == 'FACETS_MODEL':
                return ''
            raise SettingsError(f'{spec["label"]}: a model is needed.')
        from scripts.providers import PROVIDERS

        provider, _, model = value.partition(':')
        if provider not in PROVIDERS or not model:
            raise SettingsError(f'{spec["label"]}: write it as provider:model, provider one of '
                                f'{", ".join(PROVIDERS)}.')
        return value
    return value


def update(values: Dict[str, Any]) -> Dict[str, Any]:
    """Validate everything first, then save atomically and apply."""
    from kb.config import PROCESS_ENV, load_ui_settings, settings_file
    from scripts.fileio import atomic_write_text

    unknown = sorted(set(values) - set(FIELDS))
    if unknown:
        raise SettingsError(f'Not editable here: {", ".join(unknown)}.')
    locked = sorted(n for n in values if n in PROCESS_ENV)
    if locked:
        raise SettingsError(f'Set in the environment, so it cannot be changed here: {", ".join(locked)}.')
    clean = {name: _validate(name, raw) for name, raw in values.items()}
    path = settings_file()
    if not path.name:
        raise SettingsError('The Settings panel is disabled (KB_SETTINGS_FILE is empty).')
    with _lock:
        saved = {**load_ui_settings(), **clean}
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_text(path, json.dumps(saved, ensure_ascii=False, indent=2), newline='\n')
        for name, value in clean.items():
            os.environ[name] = value
    return describe()


def reset(name: str) -> Dict[str, Any]:
    """Forget the panel's value: .env (or the built-in default) applies again
    after a restart; live settings fall back now when .env has no value."""
    from kb.config import ENV_FILE, load_ui_settings, settings_file
    from scripts.fileio import atomic_write_text

    if name not in FIELDS:
        raise SettingsError(f'Not editable here: {name}.')
    with _lock:
        saved = load_ui_settings()
        if name in saved:
            saved.pop(name)
            atomic_write_text(settings_file(), json.dumps(saved, ensure_ascii=False, indent=2), newline='\n')
            from dotenv import dotenv_values

            env_value = dotenv_values(ENV_FILE).get(name) if ENV_FILE.is_file() else None
            if env_value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = env_value
    return describe()
