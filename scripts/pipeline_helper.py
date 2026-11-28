"""Reusable pipeline settings and command helpers."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping, Optional


@dataclass(frozen=True)
class PipelineSettings:
    """All runtime settings accepted by the ingestion pipeline."""

    output_dir: Optional[str] = None
    chroma_dir: Optional[str] = None
    collection_name: str = "scientific_chunks"
    embedding_batch_size: int = 4
    embedding_model: str = "bge-m3"
    ollama_url: Optional[str] = None
    log_dir: Optional[str] = None
    embed: bool = True
    summarize: bool = False
    summarize_only: bool = False
    summary_model: str = "gemma4:e2b"
    summary_base_url: str = "https://openrouter.ai/api/v1"
    summary_chunk_size: int = 8000
    summary_chunk_overlap: int = 200
    summary_kind: str = "structured_full"
    summary_architecture: str = "map_reduce"
    summary_collection_name: str = "document_summaries"
    summary_num_ctx: int = 4096
    summary_timeout: Optional[float] = None
    force_summary: bool = False
    force_embed: bool = False
    store_summary: bool = True
    unload_between_stages: bool = True
    export_markdown: bool = False
    markdown_path: Optional[str] = None
    quiet: bool = False
    verbose_embedding: bool = False
    article_selectors: Optional[list[str]] = None


def settings_from_namespace(args: Any) -> PipelineSettings:
    """Build settings from an argparse namespace, tolerating missing fields."""
    values = asdict(PipelineSettings())
    for name in values:
        if hasattr(args, name):
            values[name] = getattr(args, name)
    aliases = {
        "collection_name": "collection",
        "summary_collection_name": "summary_collection",
        "store_summary": "no_store_summary",
        "unload_between_stages": "no_unload_between_stages",
        "export_markdown": "export_md",
        "markdown_path": "export_md",
    }
    for target, source in aliases.items():
        if not hasattr(args, source):
            continue
        value = getattr(args, source)
        if target == "store_summary":
            values[target] = not value
        elif target == "unload_between_stages":
            values[target] = not value
        elif target == "export_markdown":
            values[target] = value is not None
        elif target == "markdown_path":
            values[target] = value or None
        else:
            values[target] = value
    if hasattr(args, "skip_embedding"):
        values["embed"] = not args.skip_embedding
    if hasattr(args, "summary_timeout"):
        values["summary_timeout"] = args.summary_timeout or None
    return PipelineSettings(**values)


def settings_as_dict(settings: PipelineSettings) -> dict[str, Any]:
    """Return settings in a form suitable for logging or JSON serialization."""
    return asdict(settings)


def settings_from_mapping(values: Mapping[str, Any]) -> PipelineSettings:
    """Build settings from a partial mapping, applying documented defaults."""
    allowed = set(asdict(PipelineSettings()))
    return PipelineSettings(**{key: value for key, value in values.items() if key in allowed})
