"""
Chat context management for multi-turn conversations.

Maintains conversation history, tracks retrieved sources, and manages
context windows for RAG applications.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional
import json
from pathlib import Path


@dataclass
class Message:
    """A single message in the conversation history."""

    role: str  # "user", "assistant", "system"
    content: str
    timestamp: datetime = field(default_factory=datetime.now)
    sources: list[dict[str, Any]] = field(default_factory=list)  # Retrieved documents

    def to_dict(self) -> dict[str, Any]:
        """Convert message to dictionary for JSON serialization."""
        return {
            "role": self.role,
            "content": self.content,
            "timestamp": self.timestamp.isoformat(),
            "sources": self.sources,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Message:
        """Create message from dictionary."""
        return cls(
            role=data["role"],
            content=data["content"],
            timestamp=datetime.fromisoformat(data.get("timestamp", datetime.now().isoformat())),
            sources=data.get("sources", []),
        )


@dataclass
class ConversationContext:
    """
    Manages conversation history and context for RAG pipelines.

    Maintains:
    - Message history
    - Retrieved sources and their metadata
    - Context window constraints
    - Session metadata
    """

    max_messages: int = 50  # Maximum messages to keep
    max_context_length: int = 8000  # Maximum tokens in context
    messages: list[Message] = field(default_factory=list)
    session_id: str = field(default_factory=lambda: datetime.now().isoformat())
    created_at: datetime = field(default_factory=datetime.now)

    def add_message(
        self,
        role: str,
        content: str,
        sources: Optional[list[dict[str, Any]]] = None,
    ) -> None:
        """
        Add a message to the conversation history.

        Parameters
        ----------
        role : str
            "user", "assistant", or "system"
        content : str
            Message content
        sources : list[dict] | None
            Retrieved source documents and metadata
        """
        message = Message(
            role=role,
            content=content,
            sources=sources or [],
        )
        self.messages.append(message)

        # Keep only recent messages if exceeding max
        if len(self.messages) > self.max_messages:
            self.messages = self.messages[-self.max_messages :]

    def get_conversation_history(self, include_sources: bool = False) -> str:
        """
        Get formatted conversation history as a string.

        Parameters
        ----------
        include_sources : bool
            Whether to include source attribution

        Returns
        -------
        str
            Formatted conversation history
        """
        lines = []
        for msg in self.messages:
            lines.append(f"{msg.role.upper()}: {msg.content}")
            if include_sources and msg.sources:
                sources_str = "\n".join(
                    f"  - {src.get('document', 'Unknown')}: {src.get('section', 'Unknown')}"
                    for src in msg.sources
                )
                lines.append(f"  [Sources]\n{sources_str}")

        return "\n".join(lines)

    def get_system_context(self) -> str:
        """
        Get system prompt with conversation context for the LLM.

        Returns
        -------
        str
            System prompt including relevant conversation history
        """
        system_prompt = "You are a scientific assistant helping researchers."

        if len(self.messages) > 1:
            # Include recent conversation history in system prompt
            recent_messages = self.messages[-6:]  # Last 6 messages
            history = "\n".join(
                f"{msg.role.upper()}: {msg.content[:200]}..."
                if len(msg.content) > 200
                else f"{msg.role.upper()}: {msg.content}"
                for msg in recent_messages
            )
            system_prompt += f"\n\nRecent conversation:\n{history}"

        return system_prompt

    def get_last_user_query(self) -> Optional[str]:
        """Get the last user message."""
        for msg in reversed(self.messages):
            if msg.role == "user":
                return msg.content
        return None

    def get_last_sources(self) -> list[dict[str, Any]]:
        """Get sources from the most recent assistant response."""
        for msg in reversed(self.messages):
            if msg.role == "assistant" and msg.sources:
                return msg.sources
        return []

    def clear(self) -> None:
        """Clear conversation history."""
        self.messages = []

    def to_dict(self) -> dict[str, Any]:
        """Convert context to dictionary for JSON serialization."""
        return {
            "session_id": self.session_id,
            "created_at": self.created_at.isoformat(),
            "max_messages": self.max_messages,
            "max_context_length": self.max_context_length,
            "messages": [msg.to_dict() for msg in self.messages],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ConversationContext:
        """Create context from dictionary."""
        context = cls(
            max_messages=data.get("max_messages", 50),
            max_context_length=data.get("max_context_length", 8000),
            session_id=data.get("session_id", datetime.now().isoformat()),
            created_at=datetime.fromisoformat(
                data.get("created_at", datetime.now().isoformat())
            ),
        )
        context.messages = [
            Message.from_dict(msg) for msg in data.get("messages", [])
        ]
        return context

    def save_to_file(self, filepath: Path | str) -> None:
        """
        Save conversation to JSON file.

        Parameters
        ----------
        filepath : Path | str
            Path to save conversation
        """
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        filepath.write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load_from_file(cls, filepath: Path | str) -> ConversationContext:
        """
        Load conversation from JSON file.

        Parameters
        ----------
        filepath : Path | str
            Path to load conversation from

        Returns
        -------
        ConversationContext
            Loaded conversation context
        """
        filepath = Path(filepath)
        if not filepath.exists():
            return cls()
        data = json.loads(filepath.read_text())
        return cls.from_dict(data)


class ContextManager:
    """
    High-level context manager for RAG conversations.

    Provides:
    - Context windowing
    - Source tracking
    - History persistence
    - Multi-turn RAG support
    """

    def __init__(
        self,
        max_messages: int = 50,
        max_context_length: int = 8000,
        history_file: Optional[Path | str] = None,
    ):
        """
        Initialize context manager.

        Parameters
        ----------
        max_messages : int
            Maximum messages to keep in history
        max_context_length : int
            Maximum tokens for context window
        history_file : Path | str | None
            Optional file to persist conversation
        """
        self.context = ConversationContext(
            max_messages=max_messages,
            max_context_length=max_context_length,
        )
        self.history_file = Path(history_file) if history_file else None

    def add_user_query(self, query: str) -> None:
        """Add user query to context."""
        self.context.add_message("user", query)
        self._persist()

    def add_assistant_response(
        self,
        response: str,
        sources: Optional[list[dict[str, Any]]] = None,
    ) -> None:
        """Add assistant response with sources."""
        self.context.add_message("assistant", response, sources=sources)
        self._persist()

    def get_messages_for_prompt(self) -> list[dict[str, str]]:
        """
        Get messages formatted for LangChain.

        Returns
        -------
        list[dict]
            Messages in LangChain format
        """
        return [
            {"role": msg.role, "content": msg.content} for msg in self.context.messages
        ]

    def get_formatted_history(self) -> str:
        """Get formatted conversation history."""
        return self.context.get_conversation_history(include_sources=True)

    def get_context_for_prompt(self) -> str:
        """Get context string for system prompt."""
        return self.context.get_system_context()

    def get_last_query(self) -> Optional[str]:
        """Get the last user query."""
        return self.context.get_last_user_query()

    def get_last_sources(self) -> list[dict[str, Any]]:
        """Get sources from last retrieval."""
        return self.context.get_last_sources()

    def clear(self) -> None:
        """Clear conversation history."""
        self.context.clear()
        self._persist()

    def _persist(self) -> None:
        """Persist conversation to file if configured."""
        if self.history_file:
            self.context.save_to_file(self.history_file)

    def load(self) -> None:
        """Load conversation from file if it exists."""
        if self.history_file and self.history_file.exists():
            self.context = ConversationContext.load_from_file(self.history_file)

    def save(self) -> None:
        """Save conversation to file."""
        self._persist()
