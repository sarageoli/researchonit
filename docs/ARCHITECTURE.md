# Architecture

An overview diagram is in the [README](../README.md#how-it-works). This page describes the modules, the files each stage writes and how retrieval works.

## Application (`kb/`)

| Module | Role |
|---|---|
| `catalog.py` | SQLite catalog `DATA_DIR/catalog.db` (WAL; shared by server and CLI): pipeline stages per source (the former manifest), paper status (active / trashed), jobs, events. Schema versions via `PRAGMA user_version` |
| `profiles.py` | Inventory profiles (`profiles/*.yaml`, `KB_PROFILE`): categories, roles, extraction guidance, question words, exclusions |
| `config.py` | Loads `.env` once; `Settings` (data dir, web host/port/token, CORS, upload limit, private-URL policy) |
| `cli.py` | The `kb` command: `serve`, and `ingest` / `ask` / `facets` / `reindex` / `query` / `db` … forwarding to the scripts below |
| `api/app.py` | FastAPI factory: error format, optional token, CORS, static files |
| `scheduler.py`, `stages.py`, `resources.py` | Ingestion jobs in the server process: one thread per active job running its stages in order; each stage takes slots in resource pools (parse, write, llm:<provider>, gpu, download) sized from CPU/RAM/GPU; jobs persisted in the catalog and resumed after a restart; quota pauses; batch work when the queue drains |
| `dbtools.py` | `kb db`: status, consistency check and safe repairs, backup / restore (SQLite online backup, Chroma copy), import from another checkout (re-pathed, records copied without re-embedding), export (BibTeX / CSV / JSON), vacuum, inspect, collection admin |
| `library.py` | Paper removal: `removal_plan` (dry run), `trash` (status in the catalog + files to `DATA_DIR/trash/`, instant and reversible), `restore`, `purge` (all Chroma collections, keyword index, catalog rows, metadata override, files); inventory mentions pruned / rescanned |
| `pdfs.py` | One place that decides which PDF a paper opens (`resolve_pdf`: paper-repository original → recorded path mapped into this checkout → `LIBRARY_DIR` by name, with the reason when none exists) and the library sync scan (`scan_library`: every PDF in `LIBRARY_DIR` and `PAPERS_DIR` matched against the catalog by SHA-256 → new / modified / pending / processed / trashed / duplicate, plus catalog papers whose PDF is missing) |
| `api/services.py` | Shared state: conversation store, ingestion queue, chat models, paper lookup |
| `api/routers/` | `system` (page, health, OpenAI-compatible), `sync` (library sync scan and processing), `papers` (library, retrieval, reader, notes, PDF, summary versions), `chat` (answers, conversations, models), `ingest`, `inventory` |

## Pipeline modules (`scripts/`)

| Module | Role |
|---|---|
| `pdf_parser.py` | CLI entry (`main.py`): manifest, Docling conversion, per-document loop over parse → embed → summarize |
| `doc_structure.py` | Dependency-free paper structure: section breadcrumbs and roles, metadata (title/authors/year/arXiv/DOI), table/figure captions, PDF hash |
| `embedding_stage.py` | `load_document`, chunking, chunk/table records, Chroma storage, `process_document` orchestration |
| `summarization.py` | Summary schemas, prompt input (body + TABLES & FIGURES), OpenRouter client, map-reduce, Markdown rendering, summary storage |
| `vectorstore.py` | Cached Chroma client, cosine collections, Ollama embeddings (batch + cached query) |
| `retrieval.py` | `Retriever`: hybrid dense + BM25 search, paper search, summaries, `Source` citations |
| `keyword_index.py` | BM25 keyword index in SQLite FTS5 (`vector_db/keyword_index.sqlite3`): chunk text and metadata per collection, updated per paper by `store_in_chroma`, reconciled with Chroma by id; also the paper list |
| `rag.py` | `answer_question` (chain / agent), CLI |
| `reindex.py`, `eval_retrieval.py` | Rebuild collections from parsed output; retrieval benchmark |
| `manifest_manager.py`, `chat_context_manager.py` | Stage tracking, CLI chat history |
| `conversations.py` | Saved web-UI chats in `logs/conversations/` (index + one file per chat, capped at `CHAT_MAX_CONVERSATIONS`) |
| `facets.py` | Per-paper extraction of benchmarks, attacks, defenses, metrics and baselines with verbatim evidence (checked against the text), plus a no-LLM mention scan for passing citations → `processed/facets.json` |
| `eval_inventory.py` | Inventory quality without an LLM: near duplicates, cross-category names, model names among baselines, spot checks (`tests/inventory_eval.json`) |
| `inventory.py` | Aggregates all `facets.json` into the corpus inventory (name grouping, `static/json/facet_aliases.json`), routes "list all X" questions, CSV/Markdown export |
| `model_catalog.py` | Curated models per task (answer, explore, summary, vision): UI model menu, `--list-models`, CLI aliases |

## Output layout

```
output/folder/<doc_id>/
  extracted/article.md          Docling Markdown export
  extracted/chunks.json         one entry per Docling section: title, text, pages, table/figure ids
  extracted/tables/tableN.md    table Markdown (first line = caption)
  extracted/figures/figureN.png
  processed/document.json       doc_id, content_hash (sha256 of the PDF), metadata, chunks (path, role, text_ref), tables, figures
  processed/embedding_status.json   collection, model, chunk params, content_hash, structure signature
  processed/summary_status.json     {"kinds": {kind: status}}
  processed/summaries/<kind>.json   full summary result (structured JSON + text)
  processed/summaries/history/<kind>--<generated_at>.json   earlier versions, kept on regeneration (SUMMARY_HISTORY_KEEP)
  processed/<doc_id>_<kind>.md      optional Markdown export
```

`doc_id` is the PDF filename stem. It is the stable key across folders, Chroma ids and the manifest.

## Ingestion

1. **Parse** (`pdf_parser.parse_document`). Docling runs with OCR off by default (born-digital PDFs) and optional figure rendering. Each `section_header` starts a new chunk. Captions are resolved with `item.caption_text(doc)`, and if Docling did not link a caption it is recovered from the "Figure N:" line next to the `<!-- image -->` placeholder in `article.md`. Base64 image data is not stored in JSON.
2. **Structure** (`doc_structure`). Breadcrumbs are rebuilt from section numbering (`2 > 2.1 > 2.1.3`, IEEE `II. > A.`, appendix `A > A.1`). Each section gets a role: `front_matter | abstract | body | appendix | references | checklist | acknowledgements`. Everything after *References* is appendix, and everything from a *Paper Checklist* heading on is checklist.
3. **Embed** (`embedding_stage`). Roles `references`, `checklist` and `acknowledgements` are skipped. Each section is split into about 1200-character pieces with 150 characters of overlap, and embedded as `Paper: <title>\nSection: <breadcrumb>\n\n<text>`. Every captioned table becomes its own record (`type=table`). Before upserting, a document's old records are deleted so re-chunking never leaves stale ids. Records are skipped when the same `content_hash` is already in the collection.
4. **Summarize** (`summarization`).
   - `full_context` (OpenRouter) sends one prompt with the paper body (no references or checklist) plus a TABLES & FIGURES block (ids, captions, compact table Markdown) and asks for JSON matching the Pydantic schema. The answer is validated with one repair attempt, and artifact ids are checked against the paper.
   - The OpenRouter client paces requests, retries 429/5xx with backoff (honouring `Retry-After`), uses fallback models, drops JSON mode if a model rejects it, and raises `DailyQuotaExceeded` to stop the batch.
   - `map_reduce` (local Ollama) produces section notes, collapses them, then makes one structured combine call. It is sized for a 4 GB GPU and unloads models between stages.

### `structured_full` schema

`bibliographic` (title, authors, venue, year, arXiv, DOI, code/data URLs), `paper_type`, `tldr`, `research_problem`, `motivation_gap`, `research_questions`, `threat_model`, `method_overview`, `key_components[{name, description}]`, `contributions`, `experimental_setup{datasets_benchmarks, models_evaluated, baselines, metrics, implementation_details}`, `key_results[{finding, value, metric, setting, evidence}]`, `key_tables[{table_id, caption, takeaway}]`, `key_figures[{figure_id, caption, what_it_shows}]`, `ablations_analysis`, `comparison_to_prior_work`, `limitations_stated`, `critical_assessment{strengths, weaknesses, missing_aspects}`, `future_work`, `keywords`.

### Metadata resolution

The heuristics in `doc_structure.extract_paper_metadata` are overridden by `document.json` metadata, then by the bibliographic fields of a stored `structured_full`/`technical` summary, and finally by `static/json/paper_metadata.json` (manual overrides). The result is stamped on every chunk (`paper_title`, `year`, `authors`) and used for citations.

## Chroma records

Chunk collection (`DEFAULT_COLLECTION`, cosine). The id is `<doc_id>::<chunk-id>[::partN]` or `<doc_id>::table-N`. Metadata fields: `doc_id, paper_title, year, authors, section, section_title, section_role, type (chunk|table), parent_chunk_id, chunk_part, chunk_parts_total, pages (JSON), has_tables, has_figures, content_hash, pdf_path, article_path`.

Summary collection (`DEFAULT_SUMMARY_COLLECTION`, cosine). The id is `<doc_id>::summary::<kind>`, and the metadata includes `kind, tldr, key_table_ids, key_figure_ids, structured_json, summarization_model, generated_at`.

## Retrieval and RAG

**Principle: answers are grounded in the full article text.** Generated summaries are never used as evidence; they exist only for browsing (UI paper panel, CLI `/summary`).

- `Retriever.search` runs dense top-40 (Chroma, with `where` filters on `doc_id`, `section_role`, `type` and `year`) and BM25 top-40. BM25 runs over the same records in an SQLite FTS5 index next to the Chroma store (`scripts/keyword_index.py`). `store_in_chroma` writes each paper's chunks to both, and each new `Retriever` reconciles the index with Chroma by record id, so only missing or removed records are touched (`python -m scripts.keyword_index --sync | --rebuild`). Text is indexed pre-tokenized, so names like `gpt-4o`, `swe-bench` or `0.45` stay single terms; any query term may match. Papers in the trash (catalog status) are excluded from both lists. The two lists are fused with Reciprocal Rank Fusion (k=60). Adjacent parts of one section are merged (overlap removed), results are capped at 3 per paper, the top k is kept, and each fragment is expanded to its whole section (up to `RAG_SECTION_CHARS`, 6,000 by default).
- `paper_sections(doc_id)` rebuilds the whole article from `document.json` + `chunks.json`: every body/abstract/appendix section in full plus its tables, in reading order (references, checklists and acknowledgements left out).
- `full_text_context(query, doc_ids, budget)` sends those papers **in full** when they fit (`RAG_FULL_TEXT_CHARS`, 160k characters ≈ 40k tokens by default). Otherwise it keeps the abstract and then the most relevant **whole** sections and tables (ranked by hybrid retrieval within the papers), re-sorted into reading order. Sections are never truncated.
- `search_papers` ranks papers from article text only (RRF of each paper's three best passages); its gist is the abstract. `get_summary` returns a stored summary for browsing.
- In `rag.answer_question`:
  - **chain** turns a follow-up question into a standalone retrieval query (it prepends the previous question when the new one is short or uses pronouns). Questions scoped to papers (`--paper`, `/filter paper=…`, "Ask about this paper" in the UI) get `full_text_context`; corpus-wide questions get hybrid search with whole-section expansion. Context goes out as numbered blocks `[n] Title (Year) — Section — p. X` with the prompt `static/prompts/rag_stream.txt`, and the answer is streamed.
  - **agent** uses LangChain `create_agent` with the tools `search_papers`, `read_paper` (outline + abstract, or full sections on request), `search_chunks` and `list_papers`. A `SourceRegistry` keeps `[n]` numbering stable across tool calls.
  - Both pipelines return a `RagAnswer` with `cited` sources (only the numbers actually used in the text) and `invalid_citations`.

## Manifest

The manifest lives in the catalog (`DATA_DIR/catalog.db`, table `sources`): one row per source holding `stages.parse`, `stages.embed` (content hash, collection, chunk count) and `stages.summarize[]` (one entry per kind). `ManifestManager` keeps its API; `save()` writes only the entries that changed, so concurrent processes never overwrite each other's papers. An older `static/json/manifest.json`, if present, is imported once into an empty catalog. `pdf_parser` uses it to pick pending work, and `--article` bypasses it for targeted re-runs.

## PDFs and the shared bibliography

A paper can have its PDF in up to three places: the paper repository (`PAPERS_DIR`, formerly `SHARED_BIB_DIR`: one folder per paper, any folder, e.g. its own Git repository or a synced cloud folder), the library folder (`LIBRARY_DIR`, default `bib/articles`) and the path recorded at parse time. `kb.pdfs.resolve_pdf` is the only code that chooses between them, so the reader's PDF button, `/api/papers/{id}/info` and the article view agree. The repository original wins, so links work for everyone who has the repository; a moved checkout is handled by `kb.paths.here`; a missing file returns 404 with the reason.

Duplicates are avoided by content, not by name: uploads and downloads reuse a library PDF with the same SHA-256 (`ingest_jobs.store_pdf`), PDFs chosen from the shared bibliography in Library sync are processed **in place** (`Scheduler.submit_file`, no copy), and the sync scan marks byte-identical files as duplicates. `kb db check` reports remaining duplicate PDFs. When a PDF changed (same name, different hash), processing it re-points the catalog entry to the chosen file (`pdfs.repath_source`) and re-parses it.

## UI layout

`static/js/layout.js` owns the window layout: the collapsible sidebar (button bottom-left, `Ctrl+\`), draggable splitters for the sidebar, the reader's article/summary split and the details drawer (double-click resets, arrow keys on a focused splitter), and the image lightbox (click any image in a rendered view; wheel / buttons / `+` `-` `0` to zoom, drag to pan, `Esc` closes). Sizes and the collapsed state are kept in `localStorage` (`kb-layout`).

## Paper repository export

After a summary job, `kb.stages` calls `shared_bib.export_summaries` when a repository is set and `PAPERS_EXPORT_SUMMARIES` is on: the folder is found or created (the PDF copied in if it has none) and each new summary is written as `<paper>_<kind>.md`. The mtime of every file it writes is recorded in `<paper>/.kb-export.json`; a later export replaces a note only if its mtime still matches, so anything edited by hand (in the app or elsewhere) is kept. Export errors are logged in the job and never fail it.

## Settings and summary prompts

`kb/settings.py` lists the settings the UI may change (`FIELDS`: type, live or start-up, help). `kb.config` loads `.env`, then `DATA_DIR/settings.json` over it, but never over a variable that was in the real environment at start-up (`PROCESS_ENV`). Live settings (folders, history size, export) are read at each use; the others are module constants read at import, so the panel reports them as *after restart*. API keys are not in `FIELDS`: they cannot be written or read through the API.

`scripts/summary_prompts.py` stores the user's versions of each kind's guidance in `DATA_DIR/prompts/summary_prompts.json` (versions, the active one, a changelog). `summarization.kind_guidance` returns the active text and falls back to the built-in `SUMMARY_KIND_GUIDANCE` on any error. Only the guidance is replaceable: the system prompt, `CODE_RULE`, and the JSON schema with its validation and repair step are added around it in code, so a prompt edit changes content and style but not the output structure. Every summary result carries `prompt_version`.

## Job history

Jobs are saved in the catalog (`jobs` table) whenever they change; the scheduler keeps only the latest 200 in memory. `/api/jobs/history` pages through the catalog (`Catalog.query_jobs`: status filter, a search on name / source / doc id, `LIMIT`/`OFFSET`) and swaps in the live state of jobs still in memory, so the Jobs page stays fast however long the history grows.

## Project layout

| Path | What it is |
|---|---|
| `kb/` | Application: CLI (`kb ...`), FastAPI app and routers (`kb/api`), job scheduler and stages, catalog (SQLite), settings, PDF resolution |
| `scripts/` | Pipeline library: Docling parsing, chunking and embeddings, retrieval, RAG, summaries and their prompts, inventory, providers and model catalog. Each module also runs as `python -m scripts.<name>` |
| `static/` | Web UI (plain HTML / CSS / JS, no build step), prompt templates, facet aliases |
| `profiles/` | Inventory profiles (`KB_PROFILE`) |
| `tests/` | pytest suite (`uv run pytest`): no network or models needed |
| `docs/` | Guide, configuration, architecture, API, models, troubleshooting |
| `bib/articles/`, `output/`, `vector_db/`, `data/`, `logs/` | Your PDFs, parse outputs, index, catalog and logs: created locally, never versioned |
