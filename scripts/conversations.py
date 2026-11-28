"""Saved chat conversations (the sidebar's "Recent" list), with a cap.

    logs/conversations/index.json     one entry per chat (title, mode, scope, model, ...)
    logs/conversations/<id>.json      the chat's messages

Only the index is read at startup; messages are read when a chat is opened.
Resources stay bounded: at most ``CHAT_MAX_CONVERSATIONS`` chats (the least
recently used are pruned), ``max_messages`` messages per chat, and stored
source excerpts are truncated. The prompt cost of a long chat does not grow:
``rag._history_messages`` only sends the last few turns.
"""

from __future__ import annotations

import json
import os
import re
import threading
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional

from .chat_context_manager import Message
from .fileio import atomic_write_text

MAX_CONVERSATIONS = int(os.getenv('CHAT_MAX_CONVERSATIONS', 30))
MAX_MESSAGES = 50
SOURCE_TEXT_CHARS = 1500
TITLE_CHARS = 60
META_FIELDS = ('title', 'mode', 'scope', 'model')
_ID = re.compile(r'^[a-f0-9]{12}$')


_last_stamp = datetime.min
_stamp_lock = threading.Lock()


def _now() -> str:
    """Strictly increasing timestamps: chats created back to back (the
    Windows clock can repeat a microsecond) must still sort, and get pruned,
    in creation order."""
    global _last_stamp
    with _stamp_lock:
        stamp = max(datetime.now(), _last_stamp + timedelta(microseconds=1))
        _last_stamp = stamp
        return stamp.isoformat(timespec='microseconds')


def _atomic_write(path: Path, data: Any) -> None:
    atomic_write_text(path, json.dumps(data, ensure_ascii=False, indent=1))


def _trim_sources(sources: Optional[List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    trimmed = []
    for source in sources or []:
        source = dict(source)
        text = source.get('text') or ''
        if len(text) > SOURCE_TEXT_CHARS:
            source['text'] = text[:SOURCE_TEXT_CHARS].rstrip() + ' …'
        trimmed.append(source)
    return trimmed


def make_title(question: str) -> str:
    title = ' '.join(question.split())
    return title if len(title) <= TITLE_CHARS else title[:TITLE_CHARS - 1].rstrip() + '…'


class ConversationStore:
    def __init__(self, directory: Path | str, max_conversations: int = MAX_CONVERSATIONS,
                 max_messages: int = MAX_MESSAGES):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.max_conversations = max(1, max_conversations)
        self.max_messages = max_messages
        self._lock = threading.RLock()
        self._index: Dict[str, Dict[str, Any]] = self._load_index()

    # -- index ----------------------------------------------------------

    def _index_path(self) -> Path:
        return self.dir / 'index.json'

    def _load_index(self) -> Dict[str, Dict[str, Any]]:
        try:
            entries = json.loads(self._index_path().read_text(encoding='utf-8'))
        except (OSError, ValueError):
            return {}
        return {e['id']: e for e in entries if _ID.match(str(e.get('id', ''))) and (self.dir / f"{e['id']}.json").is_file()}

    def _save_index(self) -> None:
        _atomic_write(self._index_path(), self.list())

    def _path(self, conversation_id: str) -> Path:
        if not _ID.match(str(conversation_id)):
            raise KeyError(conversation_id)
        return self.dir / f'{conversation_id}.json'

    # -- queries --------------------------------------------------------

    def list(self) -> List[Dict[str, Any]]:
        """Chats, most recently updated first."""
        with self._lock:
            return sorted((dict(e) for e in self._index.values()), key=lambda e: e['updated_at'], reverse=True)

    def exists(self, conversation_id: str) -> bool:
        return conversation_id in self._index

    def latest_id(self) -> Optional[str]:
        chats = self.list()
        return chats[0]['id'] if chats else None

    def get(self, conversation_id: str) -> Dict[str, Any]:
        """Index entry plus ``messages`` (raises KeyError if unknown)."""
        with self._lock:
            if conversation_id not in self._index:
                raise KeyError(conversation_id)
            data = json.loads(self._path(conversation_id).read_text(encoding='utf-8'))
            return {**self._index[conversation_id], 'messages': data.get('messages', [])}

    def history(self, conversation_id: str) -> List[Dict[str, str]]:
        """Messages for the prompt (role + content)."""
        try:
            return [{'role': m['role'], 'content': m['content']} for m in self.get(conversation_id)['messages']]
        except KeyError:
            return []

    # -- changes --------------------------------------------------------

    def create(self, **meta: Any) -> Dict[str, Any]:
        with self._lock:
            conversation_id = uuid.uuid4().hex[:12]
            now = _now()
            entry = {'id': conversation_id, 'title': meta.get('title') or 'New conversation', 'created_at': now,
                     'updated_at': now, 'mode': meta.get('mode') or 'chain', 'scope': meta.get('scope'),
                     'model': meta.get('model'), 'message_count': 0}
            _atomic_write(self._path(conversation_id), {'messages': []})
            self._index[conversation_id] = entry
            self._prune(keep=conversation_id)
            self._save_index()
            return dict(entry)

    def append(self, conversation_id: str, question: str, answer: str,
               sources: Optional[List[Dict[str, Any]]] = None, **meta: Any) -> Dict[str, Any]:
        """Add one question/answer turn; the first question becomes the title."""
        with self._lock:
            chat = self.get(conversation_id)
            messages = chat.pop('messages')
            messages.append(Message('user', question).to_dict())
            messages.append(Message('assistant', answer, sources=_trim_sources(sources)).to_dict())
            messages = messages[-self.max_messages:]
            _atomic_write(self._path(conversation_id), {'messages': messages})
            entry = self._index[conversation_id]
            if entry['message_count'] == 0 and entry['title'] == 'New conversation':
                entry['title'] = make_title(question)
            entry.update({k: v for k, v in meta.items() if k in META_FIELDS[1:]})
            entry.update(updated_at=_now(), message_count=len(messages))
            self._save_index()
            return dict(entry)

    def update_meta(self, conversation_id: str, **meta: Any) -> Dict[str, Any]:
        with self._lock:
            if conversation_id not in self._index:
                raise KeyError(conversation_id)
            entry = self._index[conversation_id]
            for key in META_FIELDS:
                if key in meta:
                    value = meta[key]
                    entry[key] = make_title(value) if key == 'title' and value else value
            self._save_index()
            return dict(entry)

    def delete(self, conversation_id: str) -> None:
        with self._lock:
            if self._index.pop(conversation_id, None) is None:
                raise KeyError(conversation_id)
            self._path(conversation_id).unlink(missing_ok=True)
            self._save_index()

    def _prune(self, keep: Optional[str] = None) -> None:
        """Drop the least recently updated chats beyond the cap (never ``keep``)."""
        others = [c for c in self.list() if c['id'] != keep]
        for entry in others[self.max_conversations - (1 if keep else 0):]:
            self._index.pop(entry['id'], None)
            self._path(entry['id']).unlink(missing_ok=True)

    # -- migration --------------------------------------------------------

    def import_legacy(self, history_file: Path | str) -> Optional[str]:
        """Import the old single history (logs/chat_history.json) once, as
        one chat. The old file is left in place."""
        marker = self.dir / '.legacy_imported'
        history_file = Path(history_file)
        if marker.exists() or not history_file.is_file():
            return None
        try:
            messages = json.loads(history_file.read_text(encoding='utf-8')).get('messages', [])
        except (OSError, ValueError):
            messages = []
        marker.write_text(_now(), encoding='utf-8')
        pairs = [(q, a) for q, a in zip(messages, messages[1:]) if q.get('role') == 'user' and a.get('role') == 'assistant']
        if not pairs:
            return None
        chat = self.create()
        for question, answer in pairs:
            self.append(chat['id'], question['content'], answer['content'], answer.get('sources'))
        with self._lock:
            stamp = messages[-1].get('timestamp') or _now()
            self._index[chat['id']]['updated_at'] = str(stamp)
            self._save_index()
        return chat['id']
