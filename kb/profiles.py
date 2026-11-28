"""Inventory profiles: the categories (facets) the corpus inventory extracts,
their roles, the extraction guidance and the grouping rules, per research
domain. ``profiles/<name>.yaml``; KB_PROFILE selects one (default
``agent-security``). See profiles/agent-security.yaml for the format.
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

    @property
    def ids(self) -> Tuple[str, ...]:
        return tuple(f.id for f in self.facets)

    @property
    def labels(self) -> Dict[str, str]:
        return {f.id: f.label for f in self.facets}

    @property
    def roles(self) -> Dict[str, Tuple[str, ...]]:
        return {f.id: f.roles for f in self.facets}

    def facet(self, facet_id: str) -> Facet:
        return next(f for f in self.facets if f.id == facet_id)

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


def _facet(raw: dict) -> Facet:
    roles = raw.get('roles') or {}
    if isinstance(roles, list):
        roles = {role: '' for role in roles}
    excludes = [str(x) for x in raw.get('exclude') or []]
    return Facet(
        id=raw['id'], label=raw.get('label') or raw['id'].title(), description=raw.get('description', ''),
        roles=tuple(roles), role_notes={k: str(v or '') for k, v in roles.items()},
        question_words=raw.get('question_words', ''), scan=bool(raw.get('scan')), kind=bool(raw.get('kind')),
        guidance=raw.get('guidance', ''),
        exclude_names=tuple(x.casefold() for x in excludes if not (x.startswith('/') and x.endswith('/'))),
        exclude_patterns=tuple(x[1:-1] for x in excludes if x.startswith('/') and x.endswith('/') and len(x) > 2),
        exclude_model_names=bool(raw.get('exclude_model_names')),
    )


def load_profile(name_or_path: str | Path) -> Profile:
    path = Path(name_or_path)
    if not path.suffix:
        path = PROFILES_DIR / f'{name_or_path}.yaml'
    raw = yaml.safe_load(path.read_text(encoding='utf-8')) or {}
    facets = tuple(_facet(f) for f in raw.get('facets') or [])
    if not facets:
        raise ValueError(f'{path}: a profile needs at least one facet.')
    for facet in facets:
        if not facet.roles:
            raise ValueError(f'{path}: facet {facet.id!r} has no roles.')
    return Profile(name=raw.get('name') or path.stem, label=raw.get('label') or path.stem,
                   domain=raw.get('domain') or 'a literature review', facets=facets,
                   role_questions=raw.get('role_questions') or {}, path=path)


@lru_cache(maxsize=1)
def active_profile() -> Profile:
    """The profile named by KB_PROFILE (default agent-security)."""
    return load_profile(os.getenv('KB_PROFILE', DEFAULT_PROFILE).strip() or DEFAULT_PROFILE)


def available() -> List[str]:
    return sorted(p.stem for p in PROFILES_DIR.glob('*.yaml'))
