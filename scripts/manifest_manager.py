"""
Manifest Manager

Handles the document processing manifest with per-stage tracking (parse, embed, summarize).
Supports checking stage completion, updating stage status, and tracking different summary kinds.

The manifest is stored in the SQLite catalog (``DATA_DIR/catalog.db``, table
``sources``; see kb/catalog.py), one row per source, so several processes can
update different papers at the same time. The legacy JSON file
(``static/json/manifest.json``) is imported once, the first time an empty
catalog is opened. A ``.json`` path still works: its catalog is the ``.db``
file next to it.

Entry structure:
{
  "source": "...",
  "source_type": "file/url",
  "title": "...",
  "stages": {
    "parse": {
      "status": "not_started|in_progress|completed|error",
      "timestamp": "2026-08-17T...",
      "output_path": "path/to/document.json",
      "content_hash": "...",
      "error": null
    },
    "embed": {
      "status": "not_started|in_progress|completed|error",
      "timestamp": "2026-08-17T...",
      "content_hash": "...",
      "chunks_count": 42,
      "collection": "scientific_chunks",
      "error": null
    },
    "summarize": [
      {
        "kind": "structured_full",
        "status": "not_started|in_progress|completed|error",
        "timestamp": "2026-08-17T...",
        "collection": "document_summaries",
        "error": null
      }
    ]
  }
}
"""

from __future__ import annotations

import json
import fnmatch
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from kb.catalog import default_path as default_catalog_path, get_catalog
from kb.paths import here

LEGACY_MANIFEST = Path(__file__).resolve().parents[1] / 'static' / 'json' / 'manifest.json'


class ManifestEntry:
    """Represents a single entry in the processing manifest."""

    def __init__(self, entry_dict: Dict[str, Any]):
        self.data = entry_dict
        self._ensure_stages()

    def _ensure_stages(self) -> None:
        """Ensure the 'stages' structure exists."""
        if 'stages' not in self.data:
            self.data['stages'] = {
                'parse': {
                    'status': 'not_started',
                    'timestamp': None,
                    'output_path': None,
                    'content_hash': None,
                    'error': None,
                },
                'embed': {
                    'status': 'not_started',
                    'timestamp': None,
                    'content_hash': None,
                    'chunks_count': 0,
                    'collection': 'scientific_chunks',
                    'error': None,
                },
                'summarize': [],
            }

    @property
    def source(self) -> str:
        # A path recorded by another copy of the project maps to this one.
        return here(self.data.get('source', ''))

    @property
    def title(self) -> str:
        return self.data.get('title', 'Untitled')

    @property
    def source_type(self) -> str:
        return self.data.get('source_type', 'file')

    def get_parse_status(self) -> str:
        """Get the current parse stage status."""
        return self.data.get('stages', {}).get('parse', {}).get('status', 'not_started')

    def is_parse_completed(self) -> bool:
        """Check if parsing is completed."""
        return self.get_parse_status() == 'completed'

    def is_parse_error(self) -> bool:
        """Check if parsing failed."""
        return self.get_parse_status() == 'error'

    def get_parse_content_hash(self) -> Optional[str]:
        """Get the content hash from the parse stage."""
        return self.data.get('stages', {}).get('parse', {}).get('content_hash')

    def get_parse_output_path(self) -> Optional[str]:
        """Get the output path from the parse stage (in this checkout)."""
        output = self.data.get('stages', {}).get('parse', {}).get('output_path')
        return here(output) if output else output

    def mark_parse_in_progress(self) -> None:
        """Mark parsing as in progress."""
        self.data['stages']['parse']['status'] = 'in_progress'
        self.data['stages']['parse']['error'] = None

    def mark_parse_completed(
        self, output_path: str, content_hash: str, error: Optional[str] = None
    ) -> None:
        """Mark parsing as completed."""
        self.data['stages']['parse']['status'] = 'completed' if error is None else 'error'
        self.data['stages']['parse']['timestamp'] = datetime.now(timezone.utc).isoformat()
        self.data['stages']['parse']['output_path'] = output_path
        self.data['stages']['parse']['content_hash'] = content_hash
        self.data['stages']['parse']['error'] = error

    def get_embed_status(self) -> str:
        """Get the current embed stage status."""
        return self.data.get('stages', {}).get('embed', {}).get('status', 'not_started')

    def is_embed_completed(self) -> bool:
        """Check if embedding is completed."""
        return self.get_embed_status() == 'completed'

    def is_embed_error(self) -> bool:
        """Check if embedding failed."""
        return self.get_embed_status() == 'error'

    def get_embed_content_hash(self) -> Optional[str]:
        """Get the content hash from the embed stage."""
        return self.data.get('stages', {}).get('embed', {}).get('content_hash')

    def mark_embed_in_progress(self) -> None:
        """Mark embedding as in progress."""
        self.data['stages']['embed']['status'] = 'in_progress'
        self.data['stages']['embed']['error'] = None

    def mark_embed_completed(
        self,
        content_hash: str,
        chunks_count: int = 0,
        collection: str = 'scientific_chunks',
        error: Optional[str] = None,
    ) -> None:
        """Mark embedding as completed."""
        self.data['stages']['embed']['status'] = 'completed' if error is None else 'error'
        self.data['stages']['embed']['timestamp'] = datetime.now(timezone.utc).isoformat()
        self.data['stages']['embed']['content_hash'] = content_hash
        self.data['stages']['embed']['chunks_count'] = chunks_count
        self.data['stages']['embed']['collection'] = collection
        self.data['stages']['embed']['error'] = error

    def get_summary_status(self, kind: str) -> Optional[str]:
        """Get the status of a specific summary kind."""
        for summary in self.data.get('stages', {}).get('summarize', []):
            if summary.get('kind') == kind:
                return summary.get('status')
        return None

    def is_summary_completed(self, kind: str) -> bool:
        """Check if summarization of a specific kind is completed."""
        return self.get_summary_status(kind) == 'completed'

    def has_summary_of_kind(self, kind: str) -> bool:
        """Check if a summary of a specific kind exists."""
        for summary in self.data.get('stages', {}).get('summarize', []):
            if summary.get('kind') == kind:
                return True
        return False

    def get_all_summaries(self) -> List[Dict[str, Any]]:
        """Get all summaries."""
        return self.data.get('stages', {}).get('summarize', [])

    def mark_summary_in_progress(self, kind: str) -> None:
        """Mark summarization as in progress."""
        summaries = self.data['stages']['summarize']
        for summary in summaries:
            if summary.get('kind') == kind:
                summary['status'] = 'in_progress'
                summary['error'] = None
                return
        # Create new summary entry if not found
        summaries.append({
            'kind': kind,
            'status': 'in_progress',
            'timestamp': None,
            'collection': 'document_summaries',
            'error': None,
        })

    def mark_summary_completed(
        self,
        kind: str,
        collection: str = 'document_summaries',
        error: Optional[str] = None,
    ) -> None:
        """Mark summarization as completed."""
        summaries = self.data['stages']['summarize']
        for summary in summaries:
            if summary.get('kind') == kind:
                summary['status'] = 'completed' if error is None else 'error'
                summary['timestamp'] = datetime.now(timezone.utc).isoformat()
                summary['collection'] = collection
                summary['error'] = error
                return
        # Create new summary entry if not found
        summaries.append({
            'kind': kind,
            'status': 'completed' if error is None else 'error',
            'timestamp': datetime.now(timezone.utc).isoformat(),
            'collection': collection,
            'error': error,
        })

    def to_dict(self) -> Dict[str, Any]:
        """Return the underlying dictionary."""
        return self.data


class ManifestManager:
    """Manages the processing manifest with per-stage tracking."""

    def __getitem__(self, index: int) -> Dict[str, Any]:
        return self.entries[index].to_dict()

    def __len__(self) -> int:
        return len(self.entries)

    def __iter__(self):
        return iter(self.entries)

    def __init__(self, manifest_path: Path | str | None = None):
        path = Path(manifest_path or default_catalog_path()).expanduser().resolve()
        self.manifest_path = path
        self.db_path = path if path.suffix == '.db' else path.with_suffix('.db')
        self.catalog = get_catalog(self.db_path)
        self.entries: List[ManifestEntry] = []
        self._saved: Dict[str, str] = {}
        self._import_legacy(path if path.suffix == '.json' else
                            LEGACY_MANIFEST if self.db_path == default_catalog_path().resolve() else None)
        self.load()

    def _import_legacy(self, json_path: Optional[Path]) -> None:
        """Copy a JSON manifest into an empty catalog, once."""
        if json_path is None or not json_path.is_file() or self.catalog.get_meta('manifest_imported'):
            return
        if not self.catalog.load_sources():
            data = json.loads(json_path.read_text(encoding='utf-8'))
            entries = data.get('entries', []) if isinstance(data, dict) else data
            self.catalog.save_sources(enumerate(ManifestEntry(e).to_dict() for e in entries))
        self.catalog.set_meta('manifest_imported', str(json_path))

    @staticmethod
    def _serialize(entry: 'ManifestEntry') -> str:
        return json.dumps(entry.to_dict(), sort_keys=True, ensure_ascii=False)

    def load(self) -> None:
        """Load the manifest from the catalog."""
        self.entries = [ManifestEntry(entry) for entry in self.catalog.load_sources()]
        self._saved = {entry.source: self._serialize(entry) for entry in self.entries}

    def save(self) -> None:
        """Write the entries that changed since loading or the last save (one
        transaction), so concurrent processes never overwrite each other's papers."""
        changed = []
        for seq, entry in enumerate(self.entries):
            serialized = self._serialize(entry)
            if self._saved.get(entry.source) != serialized:
                changed.append((seq, entry, serialized))
        if changed:
            self.catalog.save_sources((seq, entry.to_dict()) for seq, entry, _ in changed)
            for _, entry, serialized in changed:
                self._saved[entry.source] = serialized

    def add_entry(
        self, source: str, source_type: str, title: str
    ) -> ManifestEntry:
        """Add a new entry to the manifest."""
        entry_dict = {
            'source': source,
            'source_type': source_type,
            'title': title,
        }
        entry = ManifestEntry(entry_dict)
        self.entries.append(entry)
        return entry

    def get_entry(self, source: str) -> Optional[ManifestEntry]:
        """Get an entry by source."""
        for entry in self.entries:
            if entry.source == source:
                return entry
        return None

    def get_entries_by_parse_status(
        self, status: str
    ) -> List[ManifestEntry]:
        """Get entries by parse stage status."""
        return [e for e in self.entries if e.get_parse_status() == status]

    def get_entries_by_embed_status(
        self, status: str
    ) -> List[ManifestEntry]:
        """Get entries by embed stage status."""
        return [e for e in self.entries if e.get_embed_status() == status]

    def get_pending_parse(self) -> List[ManifestEntry]:
        """Get entries pending parsing."""
        return self.get_entries_by_parse_status('not_started')

    def get_pending_embed(self) -> List[ManifestEntry]:
        """Get entries pending embedding (after parse)."""
        pending = []
        for entry in self.entries:
            if entry.is_parse_completed() and not entry.is_embed_completed():
                pending.append(entry)
        return pending

    def get_pending_summarize(self, kind: str, force: bool = False) -> List[ManifestEntry]:
        """Get entries pending summarization of a specific kind (after embed).

        When force is True, include entries whose summary stage has already been
        completed for this or another kind so the caller can intentionally rerun
        the summarization stage.
        """
        pending = []
        for entry in self.entries:
            if not entry.is_embed_completed():
                continue
            if force or not entry.is_summary_completed(kind):
                pending.append(entry)
        return pending

    def select_entries(self, selectors: Optional[List[str]] = None) -> List[ManifestEntry]:
        """Return entries selected by title, source, filename, or safe title.

        Selectors are case-insensitive and may contain ``*``/``?`` wildcards.
        An empty selector list means all manifest entries.
        """
        if not selectors:
            return list(self.entries)

        normalized = [str(selector).strip().casefold() for selector in selectors if str(selector).strip()]
        selected: List[ManifestEntry] = []
        for entry in self.entries:
            source = entry.source
            candidates = {
                entry.title.casefold(),
                source.casefold(),
                Path(source).name.casefold(),
                Path(source).stem.casefold(),
            }
            if any(
                any(fnmatch.fnmatch(candidate, selector) for candidate in candidates)
                for selector in normalized
            ):
                selected.append(entry)
        return selected

    def get_entries_needing_work(
        self,
        parse: bool,
        embed: bool,
        summarize: bool,
        summary_kind: str = 'structured_full',
        force_summary: bool = False,
    ) -> List[ManifestEntry]:
        """Get entries that need work in the requested stages."""
        needed = []
        for entry in self.entries:
            needs_work = False

            if parse and not entry.is_parse_completed():
                needs_work = True
            elif embed and entry.is_parse_completed() and not entry.is_embed_completed():
                needs_work = True
            elif summarize and entry.is_embed_completed() and (force_summary or not entry.is_summary_completed(summary_kind)):
                needs_work = True

            if needs_work:
                needed.append(entry)

        return needed


def migrate_legacy_manifest(
    legacy_state_path: Path | str, new_manifest_path: Path | str
) -> ManifestManager:
    """
    Migrate from the old processed_entries.json format to the new manifest structure.
    Preserves existing entries.
    """
    legacy_state_path = Path(legacy_state_path)
    new_manifest_path = Path(new_manifest_path)

    manager = ManifestManager(new_manifest_path)

    if legacy_state_path.exists():
        with open(legacy_state_path, 'r', encoding='utf-8') as f:
            legacy_entries = json.load(f)

        for legacy_entry in legacy_entries:
            source = legacy_entry.get('source')
            # Skip if already migrated
            if manager.get_entry(source):
                continue

            # Create new entry
            entry = manager.add_entry(
                source=source,
                source_type='file',  # Default, may be overridden
                title=Path(source).stem if isinstance(source, str) else 'Document',
            )

            # Mark as parsed (from legacy data)
            output_path = legacy_entry.get('output', '')
            status = legacy_entry.get('status', 'unknown')

            if status == 'success':
                entry.mark_parse_completed(
                    output_path=output_path,
                    content_hash='legacy_' + source[:20],  # Placeholder
                )
            elif status == 'error':
                entry.mark_parse_completed(
                    output_path=output_path,
                    content_hash='',
                    error='Legacy error',
                )

        manager.save()

    return manager
