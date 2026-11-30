"""Inventory profiles: the categories (facets) the corpus inventory extracts,
their roles, the extraction guidance and the grouping rules, per research
domain. Built-in profiles are ``profiles/<name>.yaml``; your own live in
``DATA_DIR/profiles/<name>.yaml`` (not versioned; a personal profile with the
same name as a built-in one takes its place). KB_PROFILE selects one by name
or path (default ``agent-security``). See profiles/agent-security.yaml for the
format.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import yaml

import kb.config  # noqa: F401  (loads .env)
from kb.config import ROOT_DIR

PROFILES_DIR = ROOT_DIR / 'profiles'
DEFAULT_PROFILE = 'agent-security'
NAME_RE = re.compile(r'^[a-z0-9][a-z0-9_-]{0,47}$')     # profile names (file stems)
FACET_ID_RE = re.compile(r'^[a-z][a-z0-9_]{0,39}$')    # category ids: schema fields and URL parameters
MAX_PROFILE_CHARS = 30000


class ProfileError(ValueError):
    """A profile that cannot be used (unreadable YAML, missing or invalid fields)."""


def user_profiles_dir() -> Path:
    """Your own profiles: ``DATA_DIR/profiles`` (git-ignored with DATA_DIR)."""
    from kb.config import get_settings

    data = Path(get_settings().data_dir).expanduser()
    return (data if data.is_absolute() else ROOT_DIR / data) / 'profiles'


def active_name() -> str:
    return os.getenv('KB_PROFILE', DEFAULT_PROFILE).strip() or DEFAULT_PROFILE


@dataclass(frozen=True)
class Facet:
    id: str
    label: str
    description: str
    roles: Tuple[str, ...]                  # strongest first
    role_notes: Dict[str, str]
    question_words: str = ''
    scan: bool = False
    kind: bool = False
    guidance: str = ''
    exclude_names: Tuple[str, ...] = ()     # casefolded exact names
    exclude_patterns: Tuple[str, ...] = ()  # regexes (case-insensitive)
    exclude_model_names: bool = False

    def excludes(self, name: str) -> bool:
        text = ' '.join(name.split())
        if text.casefold() in self.exclude_names:
            return True
        return any(re.search(pattern, text, re.I) for pattern in self.exclude_patterns)


@dataclass(frozen=True)
class Profile:
    name: str
    label: str
    domain: str
    facets: Tuple[Facet, ...]
    role_questions: Dict[str, Dict[str, str]] = field(default_factory=dict)
    path: Optional[Path] = None
    example_questions: Tuple[Tuple[str, str], ...] = ()     # (label, question) shown in the web UI
    example_name: str = ''                                  # a typical item, shown as a hint in the web UI

    @property
    def ids(self) -> Tuple[str, ...]:
        return tuple(f.id for f in self.facets)

    @property
    def kind_ids(self) -> Tuple[str, ...]:
        return tuple(f.id for f in self.facets if f.kind)

    @property
    def labels(self) -> Dict[str, str]:
        return {f.id: f.label for f in self.facets}

    @property
    def roles(self) -> Dict[str, Tuple[str, ...]]:
        return {f.id: f.roles for f in self.facets}

    def facet(self, facet_id: str) -> Facet:
        return next(f for f in self.facets if f.id == facet_id)

    def categories_text(self, conjunction: str = 'or') -> str:
        """'benchmarks, attacks, defenses, metrics or baselines' (the category ids)."""
        ids = list(self.ids)
        return ids[0] if len(ids) == 1 else f"{', '.join(ids[:-1])} {conjunction} {ids[-1]}"

    def roles_text(self) -> str:
        """'benchmarks: introduced | evaluation | ...; attacks: ...' for tool descriptions."""
        return '; '.join(f"{f.id}: {' | '.join(f.roles)}" for f in self.facets)

    def to_dict(self) -> Dict[str, object]:
        """What the web UI needs: labels, categories, roles, example questions."""
        return {'name': self.name, 'label': self.label, 'domain': self.domain,
                'facets': [{'id': f.id, 'label': f.label, 'description': f.description, 'roles': list(f.roles),
                            'kind': f.kind, 'scan': f.scan} for f in self.facets],
                'example_questions': [{'label': label, 'question': q} for label, q in self.example_questions],
                'example_name': self.example_name}

    def guidance(self) -> str:
        """Extraction instructions sent with every paper."""
        lines = [f'Build an exhaustive inventory of this paper for {self.domain}.', '',
                 'For each category list EVERY distinct item the paper mentions (one entry per item, no duplicates):']
        for facet in self.facets:
            roles = '; '.join(f'"{role}" {note}'.strip() for role, note in facet.role_notes.items())
            line = f'- {facet.id}: {facet.description} Roles: {roles}.'
            if facet.guidance:
                line += f' {facet.guidance.strip()}'
            lines.append(line)
        lines += ['', 'Rules',
                  '- Use names exactly as written by the authors; keep acronyms with their expansion when the paper '
                  'gives both, e.g. "Attack Success Rate (ASR)".',
                  '- "evidence" must be copied VERBATIM from the paper text or tables (at most 25 words), and must '
                  'mention the item.',
                  '- Include only what the paper states; do not infer or add outside knowledge. Leave a category empty '
                  'if nothing applies.',
                  '- Items from the reference list alone do not count.', '']
        return '\n'.join(lines)


def _facet(raw: object, where: str) -> Facet:
    if not isinstance(raw, dict) or not raw.get('id'):
        raise ProfileError(f'{where}: every category needs an "id".')
    fid = str(raw['id'])
    if not FACET_ID_RE.match(fid):
        raise ProfileError(f'{where}: category id {fid!r} must be lowercase letters, digits or "_", starting '
                           'with a letter (e.g. "datasets").')
    roles = raw.get('roles') or {}
    if isinstance(roles, list):
        roles = {role: '' for role in roles}
    if not isinstance(roles, dict):
        raise ProfileError(f'{where}: the roles of {fid!r} must be a list or a mapping role -> note.')
    excludes = [str(x) for x in raw.get('exclude') or []]
    patterns = [x[1:-1] for x in excludes if x.startswith('/') and x.endswith('/') and len(x) > 2]
    for pattern in [str(raw.get('question_words') or ''), *patterns]:
        try:
            re.compile(pattern)
        except re.error as exc:
            raise ProfileError(f'{where}: {fid!r} has an invalid regular expression {pattern!r}: {exc}') from None
    return Facet(
        id=fid, label=str(raw.get('label') or fid.replace('_', ' ').title()),
        description=str(raw.get('description') or ''),
        roles=tuple(str(r) for r in roles), role_notes={str(k): str(v or '') for k, v in roles.items()},
        question_words=str(raw.get('question_words') or ''), scan=bool(raw.get('scan')), kind=bool(raw.get('kind')),
        guidance=str(raw.get('guidance') or ''),
        exclude_names=tuple(x.casefold() for x in excludes if not (x.startswith('/') and x.endswith('/'))),
        exclude_patterns=tuple(patterns),
        exclude_model_names=bool(raw.get('exclude_model_names')),
    )


def _examples(raw: object, where: str) -> Tuple[Tuple[str, str], ...]:
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise ProfileError(f'{where}: example_questions is a list.')
    out = []
    for item in raw:
        if isinstance(item, dict) and item.get('question'):
            out.append((str(item.get('label') or 'Ask'), str(item['question'])))
        elif isinstance(item, str) and item.strip():
            out.append(('Ask', item.strip()))
        else:
            raise ProfileError(f'{where}: each example question is a text or a mapping with label and question.')
    return tuple(out)


def parse_profile(text: str, where: str = 'profile', path: Optional[Path] = None) -> Profile:
    """A profile from its YAML text, checked; raises ProfileError with a
    message a user can act on."""
    if len(text) > MAX_PROFILE_CHARS:
        raise ProfileError(f'{where}: a profile is at most {MAX_PROFILE_CHARS} characters.')
    try:
        raw = yaml.safe_load(text) or {}
    except yaml.YAMLError as exc:
        raise ProfileError(f'{where}: not valid YAML: {exc}') from None
    if not isinstance(raw, dict):
        raise ProfileError(f'{where}: a profile is a YAML mapping (name, label, domain, facets, ...).')
    facets_raw = raw.get('facets') or []
    if not isinstance(facets_raw, list):
        raise ProfileError(f'{where}: facets is a list of categories.')
    facets = tuple(_facet(f, where) for f in facets_raw)
    if not facets:
        raise ProfileError(f'{where}: a profile needs at least one facet.')
    ids = [f.id for f in facets]
    if len(set(ids)) != len(ids):
        raise ProfileError(f'{where}: category ids must be unique.')
    for facet in facets:
        if not facet.roles:
            raise ProfileError(f'{where}: facet {facet.id!r} has no roles.')
    role_questions = raw.get('role_questions') or {}
    if not isinstance(role_questions, dict):
        raise ProfileError(f'{where}: role_questions is a mapping.')
    by_id = {f.id: f for f in facets}
    for intent, mapping in role_questions.items():
        if not isinstance(mapping, dict):
            raise ProfileError(f'{where}: role_questions.{intent} is a mapping category -> role.')
        for fid, role in mapping.items():
            if fid not in by_id or role not in by_id[fid].roles:
                raise ProfileError(f'{where}: role_questions.{intent} names "{fid}: {role}", which is not a '
                                   'category with that role.')
    name = path.stem if path else str(raw.get('name') or 'profile')  # the file name is the profile's name
    return Profile(name=name, label=str(raw.get('label') or name),
                   domain=str(raw.get('domain') or 'a literature review'), facets=facets,
                   role_questions=role_questions, path=path,
                   example_questions=_examples(raw.get('example_questions'), where),
                   example_name=str(raw.get('example_name') or ''))


def profile_path(name: str) -> Path:
    """Where the profile ``name`` is read from: your own first, then the built-in one."""
    for folder in (user_profiles_dir(), PROFILES_DIR):
        path = folder / f'{name}.yaml'
        if path.is_file():
            return path
    return PROFILES_DIR / f'{name}.yaml'


def load_profile(name_or_path: str | Path) -> Profile:
    path = Path(name_or_path)
    if not path.suffix:
        path = profile_path(str(name_or_path))
    return parse_profile(path.read_text(encoding='utf-8'), str(path), path)


@lru_cache(maxsize=1)
def active_profile() -> Profile:
    """The profile named by KB_PROFILE (default agent-security)."""
    return load_profile(active_name())


def available() -> List[str]:
    """Names of the built-in and your own profiles."""
    names = {p.stem for p in PROFILES_DIR.glob('*.yaml')}
    folder = user_profiles_dir()
    if folder.is_dir():
        names |= {p.stem for p in folder.glob('*.yaml')}
    return sorted(names)


def describe_all() -> List[Dict[str, object]]:
    """Every profile: where it comes from, whether it is in use, whether it loads."""
    active = active_name()
    out = []
    for name in available():
        path = profile_path(name)
        own = path.parent != PROFILES_DIR
        entry: Dict[str, object] = {'name': name, 'builtin': not own,
                                    'overrides_builtin': own and (PROFILES_DIR / f'{name}.yaml').is_file(),
                                    'active': name == active}
        try:
            profile = load_profile(path)
            entry.update(label=profile.label, categories=[f.label for f in profile.facets], error='')
        except (OSError, ProfileError) as exc:
            entry.update(label=name, categories=[], error=str(exc))
        out.append(entry)
    return out


def _check_name(name: str) -> None:
    if not NAME_RE.match(name or ''):
        raise ProfileError('A profile name is lowercase letters, digits, "-" or "_" (at most 48), e.g. "chemistry".')


def read_text(name: str) -> str:
    _check_name(name)
    path = profile_path(name)
    if not path.is_file():
        raise ProfileError(f'No profile named {name!r}.')
    return path.read_text(encoding='utf-8')


def save(name: str, text: str) -> Profile:
    """Check a profile and save it as your own (``DATA_DIR/profiles``).
    Built-in files are never written: saving under a built-in name creates
    your own copy, which then takes its place."""
    from scripts.fileio import atomic_write_text

    _check_name(name)
    if any(ord(c) < 32 and c not in '\n\r\t' for c in text):
        raise ProfileError('Control characters are not allowed.')
    text = text.replace('\r\n', '\n')
    folder = user_profiles_dir()
    profile = parse_profile(text, f'{name}.yaml', folder / f'{name}.yaml')
    folder.mkdir(parents=True, exist_ok=True)
    atomic_write_text(folder / f'{name}.yaml', text, newline='\n')
    return profile


def delete(name: str) -> None:
    """Remove one of your own profiles (built-in ones cannot be deleted; your
    copy of a built-in one can, and the built-in one applies again)."""
    _check_name(name)
    path = user_profiles_dir() / f'{name}.yaml'
    if not path.is_file():
        raise ProfileError('Only your own profiles can be deleted.')
    if name == active_name() and not (PROFILES_DIR / f'{name}.yaml').is_file():
        raise ProfileError('This profile is in use: choose another one in Settings first.')
    path.unlink()
