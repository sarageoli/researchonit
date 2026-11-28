# ResearchOnIt

**A knowledge base for your scientific papers.**

Turn a folder of scientific PDFs into a searchable, citable knowledge base: Docling parsing, hybrid retrieval (dense + BM25), per-paper summaries, a corpus-wide inventory of benchmarks / attacks / defenses / metrics, and a RAG assistant with `[n]` citations, in a local web UI and a CLI. Built for literature reviews; it runs on your machine, with cloud or fully local models.

**Features**

- **Ingestion** of links and PDFs as parallel jobs (parse → embed → summarize → inventory), sized to the machine, resumable after a restart, with a searchable, paged job history.
- **Library sync:** *Check for updates* finds new, changed and unfinished PDFs by content hash (renamed copies are not new papers) and processes the ones you pick.
- **Paper repository:** your collection as plain folders (`<paper>/<paper>.pdf`, `<paper>_<kind>.md`, `img/`), any folder with any name, ideally its own Git repository. Generated summaries are written there and your edits are never overwritten.
- **Reader:** article and summary side by side, Markdown editor with live preview, zoomable figures, resizable panes, regeneration with any model and a version history.
- **Models:** Gemini, OpenRouter, OpenAI, Anthropic, Mistral, Groq, DeepSeek, any OpenAI-compatible service, Ollama or a local server, chosen per task. Rate limits, quotas and fallbacks are handled.
- **Settings panel** for folders, default models and summary options, and **editable summary prompts**, versioned with a changelog; the output schema stays fixed, so an edit cannot break the result.

```
PDF ──Docling──▶ article.md / chunks.json / tables / figures
     ──Gemini embeddings (or local bge-m3)──▶ Chroma: scientific_chunks_v2   (section-aware chunks + tables)
     ──Gemini / OpenRouter LLM──▶ Chroma: document_summaries_v2              (structured per-paper summaries)
                                      │
             hybrid retrieval (dense + BM25 keyword search, RRF) ──▶ RAG answers with [n] citations
```

How it works internally is described in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), the REST endpoints in [docs/API.md](docs/API.md), the model choices in [docs/MODELS.md](docs/MODELS.md). Security notes: [SECURITY.md](SECURITY.md).

## Quick start

```bash
git clone <this repository> && cd <folder>
uv sync                       # Python >= 3.12 (https://docs.astral.sh/uv/)
cp .env.example .env          # set one API key, e.g. GEMINI_API_KEY (free tier) or OPENAI_API_KEY
ollama pull bge-m3            # local embeddings (or EMBED_PROVIDER=gemini / openai in .env)
uv run kb serve               # -> http://127.0.0.1:8000
```

Then **Add papers** (links or dropped PDFs), or put PDFs in `bib/articles/` (or set a paper repository in **Settings**) and use **Library → Check for updates**. Nothing personal is versioned: PDFs, outputs, the index, `data/` and `.env` are git-ignored.

### With Docker

```bash
cp .env.example .env              # set one API key, e.g. GEMINI_API_KEY
docker compose up -d --build      # first build: several minutes (Docling, CPU PyTorch)
# -> http://127.0.0.1:8000
```

- **Embeddings:** by default the container uses the Ollama on your computer (`ollama pull bge-m3`, reached as `host.docker.internal`). To run Ollama in a container too: `OLLAMA_URL=http://ollama:11434 docker compose --profile ollama up -d`, then `docker compose exec ollama ollama pull bge-m3`. Or skip Ollama with `EMBED_PROVIDER=gemini` (or `openai`) in `.env`.
- **Your files:** drop PDFs in `./bib/articles` (the inbox). The paper repository is `./papers`, or any folder of yours with `PAPERS_HOST_DIR=/path/to/my-papers` in `.env`. The catalog, parsed papers, index, logs and the Docling model cache are Docker volumes (`docker volume ls`): they survive restarts and rebuilds; `docker compose down -v` deletes them.
- **Settings:** the folders are fixed by `compose.yaml` (shown locked in Settings); everything else works as without Docker. The CLI runs in the container: `docker compose exec app kb --help`.
- Only this computer can open the UI (`127.0.0.1`). Set `WEB_UI_TOKEN` before publishing the port more widely.

## Setup details

Embeddings run locally with `bge-m3` through Ollama: no quotas, about 25–30 minutes for a full re-index, and only 0.66 GB of VRAM with the bounded 2,048-token context. Summaries and answers use the Gemini API (`gemini-3.8-flash`), falling back to Flash-Lite and then OpenRouter's Nemotron 3 Super. To embed through the API instead, set `EMBED_PROVIDER=gemini` (`gemini-embedding-2`), which is slower on the free tier. Per-task model choices and their rationale are in [docs/MODELS.md](docs/MODELS.md). Model ids can be prefixed with their provider (`gemini:…`, `openrouter:…`, `openai:…`, `ollama:…`, `local:…`), and the fallback lists may mix providers. The model can also be chosen per task: in the web UI from the menu next to Answer / Explore, and on the CLI with aliases (`--model flash-lite`, `--summary-model nemotron`). `--list-models` shows the options. A collection remembers its embedding model, so switching `EMBED_PROVIDER` requires a re-index into a fresh collection.

### Local models and OpenAI

Every task (answers, Explore, summaries, the inventory, figure descriptions, embeddings) can run on:

- **Ollama**: every chat model you have pulled appears in the web UI menus and in `--list-models`, with the capabilities Ollama reports (tool calling for Explore, vision for figures). Nothing to configure if Ollama runs on `localhost:11434` (`OLLAMA_BASE_URL` otherwise).
- **Any OpenAI-compatible local server** (LM Studio, llama.cpp `llama-server`, vLLM): set `LOCAL_LLM_BASE_URL` (e.g. `http://localhost:1234/v1`) and `LOCAL_LLM_CONTEXT` to the context the server was started with; its models appear as `local:<id>`.
- **OpenAI**: set `OPENAI_API_KEY`; its chat models appear as `openai:<id>`. `OPENAI_BASE_URL` points it at another OpenAI-compatible cloud service.
- **Anthropic, Mistral, Groq, DeepSeek**: set `ANTHROPIC_API_KEY` (etc.); their models appear as `anthropic:<id>`, `mistral:<id>`, …. Any other OpenAI-compatible service works without code changes: `CUSTOM_PROVIDERS=together`, `TOGETHER_BASE_URL`, `TOGETHER_API_KEY`. See [docs/MODELS.md](docs/MODELS.md).

Prompts are sized to the model's context window: Ollama gets `num_ctx` per request (the model's own window, capped by `OLLAMA_NUM_CTX`, default 8,192 for a 4 GB GPU; raise it if you have more memory). A paper that does not fit is summarized section by section (`map_reduce`, chosen automatically) and its inventory is extracted in parts; answers get the most relevant whole sections. Thinking is off for Ollama models unless `OLLAMA_THINK=true`.

Fully local `.env`:

```bash
RAG_LLM_BACKEND=ollama
MODEL_LLM=ollama:qwen3:8b
RAG_FALLBACK_MODELS=
SUMMARIZATION_MODEL_NAME=ollama:qwen3:8b
SUMMARY_FALLBACK_MODELS=
FACETS_MODEL=ollama:qwen3:8b
SUMMARY_VISION_MODEL=ollama:gemma4:e2b
EMBED_PROVIDER=ollama               # bge-m3
```

Small models are much weaker at the structured inventory than Gemini Flash (they pick up reference-list titles and invent items; the evidence check flags most of these as unverified), so prefer a remote model for `FACETS_MODEL` if you can. To embed with OpenAI or a local server instead of Ollama, set `EMBED_PROVIDER=openai` (`OPENAI_EMBED_MODEL`, default `text-embedding-3-small`) or `EMBED_PROVIDER=local` (`LOCAL_EMBED_BASE_URL`, `LOCAL_EMBED_MODEL`), and re-index into a new collection.

## 1. Ingest papers

Put PDFs in `bib/articles/` (or point `--source-type bib` at a Zotero export), then:

```bash
uv run main.py                                  # parse + embed every new PDF
uv run main.py --summarize                      # … and write a structured_full summary
uv run main.py --article "A-mem" --summarize-only --force-summary --export-md
uv run main.py --summarize --describe-figures   # also describe key figures with SUMMARY_VISION_MODEL
uv run main.py --ocr                            # scanned PDFs only (OCR is off by default)
```

- Each stage is tracked in the catalog (`DATA_DIR/catalog.db`, SQLite; an existing `static/json/manifest.json` is imported once), so re-runs only do missing work, and the web server and CLI runs can update it at the same time. Use `--article <name|glob>` to target papers, `--force-summary` to regenerate a summary, and `--summary-kind` for `structured_full | technical | narrative | brief | bullet_points | layman`.
- Summaries are saved as `output/folder/<paper>/processed/summaries/<kind>.json`. Every kind states code availability (repository link, release statement, or that none is mentioned), based on links and statements found in the paper; `uv run python -m scripts.code_availability --check` lists summaries that lack it and, without `--check`, fills them in. With `--export-md` they are also rendered to Markdown (key results table, the actual key tables, and figure images).
- If the free OpenRouter daily quota runs out, the run stops cleanly. Re-run the same command later to resume.

### Adding papers from the web UI

Sidebar → **Add papers**: paste one or more links (a direct PDF, an arXiv / OpenReview / ACL Anthology page, or any paper page that exposes `citation_pdf_url`), or drop PDF files anywhere on the app. Choose the stages (embed, summary kinds and model, inventory, figures, OCR). The PDF is saved to `bib/articles/` and the same pipeline as `main.py --article <name>` runs on it, with live progress and log. The paper appears in the Library when it is done; a PDF that is already in the library is reused, not duplicated.

### Many papers at once (job scheduler)

Added papers become jobs of a scheduler inside the web server (`kb/scheduler.py`). Papers run **in parallel**, but every stage first takes a slot in the pool it needs, sized for this machine (`uv run kb jobs resources` shows the numbers):

| Pool | Used by | Default size |
|---|---|---|
| `parse` | Docling | cores / 4 and free RAM / 3 GB, at most 4 (`INGEST_PARSE_WORKERS`) |
| `write` | embedding + index writes | 1 |
| `llm:<provider>` | summaries, inventory | 3 for remote APIs, 1 for local servers (`INGEST_REMOTE_LLM_WORKERS`, `INGEST_LOCAL_LLM_WORKERS`) |
| `gpu` | everything on the local GPU through Ollama (embeddings, local models) | 1, or 2 with ≥ 12 GB VRAM (`INGEST_GPU_WORKERS`) |
| `download` | fetching URLs | 4 |

A waiting job says why ("waiting for a free parse slot", "less than 1500 MB free", "gemini daily quota exhausted; retrying at 14:05"). A daily quota pauses that provider's pool (`QUOTA_PAUSE_MINUTES`, default 60) instead of failing the batch; **Resume** (`POST /api/jobs/resume`) retries at once. Jobs are saved in the catalog, so after a restart unfinished jobs resume from their first unfinished stage. The inventory mention scan runs once when the queue drains. Cancelling stops a job at the next stage boundary (a parse already running finishes first). Failed jobs can be retried from the failed stage.

Redo stages on papers already in the library, many at once:

```bash
uv run kb jobs run "memory*" --action summarize --summary-kind brief    # summaries for matching papers
uv run kb jobs run all --action facets --facets-model flash-lite        # re-extract the whole inventory
uv run kb jobs add paper1.pdf https://arxiv.org/abs/2401.00001          # add papers
uv run kb jobs list
```

When the web server is running, these commands hand the jobs to it (one process writes the index); otherwise they run the scheduler themselves. The same is available as `POST /api/jobs` (see docs/API.md).

### Removing papers

Removal has two steps, so a mistake costs nothing:

1. **Trash** (reader → trash icon, or `kb papers rm <id|glob>`): the paper disappears at once from search, the paper list, the inventory and Explore. Its output folder (and its PDF, if it is in `bib/articles`) moves to `DATA_DIR/trash/`. **Undo** in the toast, the **Trash** page or `kb papers restore <id>` brings it back as it was, with nothing re-embedded. Adding the same PDF again also restores it.
2. **Delete permanently** (Trash page, `kb papers purge <id>`, `--older-than 30` for old ones, or `rm --purge`): its records are removed from every Chroma collection and the keyword index, along with its catalog entries, its `paper_metadata.json` entry and the trash folder.

The confirmation (and `kb papers show <id>` / `rm --dry-run`) lists everything the paper owns: search records per collection, files and sizes, the PDF, the inventory names only it contributed (their passing mentions in other papers are dropped too), queued jobs (cancelled), and conversations citing it (they keep their text; opening the citation says the paper was removed). **Your notes in the paper repository (`PAPERS_DIR`) are never deleted.** PDFs outside `bib/articles` (for example a Zotero storage folder) are never moved or deleted.

### Database maintenance (`kb db`)

| Command | What it does |
|---|---|
| `kb db status` | Papers by stage, collections (records, keyword records, embedding model), disk usage, last backup |
| `kb db check [--fix]` | Consistency of catalog, Chroma, keyword index and files: records of papers that exist nowhere else, parsed papers without search records, duplicate PDFs, keyword index out of step, stage flags whose output is missing, missing PDFs, inventories older than their paper, trash inconsistencies, unreadable collections. `--fix` applies only safe repairs (delete orphan records, reconcile the keyword index, reset stale stage flags so the next run redoes them) |
| `kb db backup [--with-output]` | Zip of catalog, Chroma, keyword index, `paper_metadata.json` / `facet_aliases.json` and saved chats in `DATA_DIR/backups/` (the running server holds its jobs while copying) |
| `kb db restore <zip>` | Puts a backup back; the current stores are kept in `DATA_DIR/backups/pre-restore-…/` |
| `kb db import-legacy --from <checkout> [--update] [--dry-run]` | Copies papers from another checkout of this project (parsed output, PDFs, manifest entries, metadata, chats and their vector records, re-pathed, without re-embedding). The other checkout is only read |
| `kb db export --format bibtex\|csv\|json` | The library with metadata and stages (also `GET /api/papers/export`) |
| `kb db inspect <doc_id>`, `kb db query "<text>"` | A paper's records per collection; retrieval without an LLM |
| `kb db collections`, `drop <name>`, `rename <old> <new>` | Collection admin (the active collection is protected) |
| `kb db reindex [--fts-only\|--fts-rebuild]`, `migrate`, `vacuum` | Rebuild from parsed papers or only the keyword index; schema versions; compact the SQLite files |

Commands that change stores refuse to run while the web server is running.

### Rebuilding the index (no Docling)

After changing chunking or metadata logic, rebuild from the existing parsed output:

```bash
uv run python -m scripts.reindex                 # all papers -> scientific_chunks_v2 + document_summaries_v2
uv run python -m scripts.reindex --article A-mem
uv run python -m scripts.eval_retrieval          # hit@k / MRR on tests/retrieval_eval.json (start from retrieval_eval.example.json)
```

The re-index never writes into the legacy `scientific_chunks` / `document_summaries` collections unless you pass `--allow-in-place`.

### How the inventory groups names

The inventory combines what each paper lists (no LLM), so it can be checked and corrected:

- **One entry per thing.** Case, spaces, hyphens, generic suffixes ("AgentDojo benchmark"), a final plural and a parenthetical acronym are ignored, so "Llama Guard", "LlamaGuard" and "LLAMAGUARD" are one entry, and names sharing an acronym are merged. Versions join their family when the family is an entry ("LlamaGuard3", "Llama-Guard-3-8B" are listed as aliases of "LlamaGuard").
- **One category per thing.** An item is a benchmark, an attack, a defense or a metric, wherever most papers listed it; the Inventory page notes "also listed as". Baselines are a role, so a defense can also be a baseline.
- **Known misfits are set aside** by the profile (evaluated LLMs such as GPT-4o among baselines; training methods and memory systems among defenses); the page says how many.
- **Each paper shows all its roles** (introduced, evaluation, …; the strongest first) and **how its evidence was checked**: the quote is in the paper and names the item; the quote is in the paper; a passing mention found by the name scan; or not found (unverified).
- **Corrections** go in `static/json/facet_aliases.json`: variant → name per category, and `_category` to move a name (e.g. `"DAN": "attacks"`). `uv run kb facets --suggest-aliases` lists entries that look like duplicates into `facet_aliases.suggested.json` for you to review; nothing is applied automatically.
- **Profiles** (`profiles/*.yaml`, `KB_PROFILE`): `agent-security` (default) and `ml-general` (datasets, tasks, methods, metrics, baselines). A profile sets the categories, roles, extraction instructions, question words and exclusions; after switching, extract again with `kb jobs run all --action facets`.
- `uv run python -m scripts.eval_inventory` reports near duplicates, names in several categories, model names among baselines and the spot checks in `tests/inventory_eval.json` (your own facts; start from `tests/inventory_eval.example.json`).

## 2. Ask questions

```bash
uv run scripts/rag.py                                     # interactive chat
uv run scripts/rag.py --query "How do defenses against memory poisoning compare?" --export
uv run scripts/rag.py --pipeline agent                    # multi-step: find papers, read their sections, gather evidence
uv run scripts/rag.py --paper A-mem --query "What does Table 1 show?"
uv run scripts/query_vector_db.py "LoCoMo F1" -k 8        # inspect retrieval only
uv run scripts/query_vector_db.py "guardrails" --papers   # rank papers for a topic
```

The web UI has a **Guide** (top bar) that explains every feature below with examples.

**Complete lists ("list all benchmarks").** Normal answers read the top-ranked passages (`RAG_TOP_K`, at most 3 per paper), so they are never exhaustive. For benchmarks/datasets, attacks, defenses, metrics and baselines there is a **corpus inventory**: it is built by `uv run python -m scripts.facets` (one call per paper; resumable and incremental) and **kept up to date automatically**: `pdf_parser.py` / `embedding_stage.py` extract the facets of every new or changed paper (with or without `--skip-embedding`) and run one incremental mention scan per batch. Turn this off with `--no-facets` or `INGEST_FACETS=false`. Every item keeps a verbatim quote that is checked against the article. A scan (no LLM, a few seconds; also `--scan-only`) searches every article for the distinctive names found anywhere in the corpus (AgentDojo, GSM8K, CaMeL…) and adds passing mentions the model skipped, as role `mentioned`, skipping reference-list entries. Questions such as "list all the benchmarks", "which defenses are available?" or "which of the papers present a new benchmark?" (role words such as new/introduce/propose or evaluate/use filter by role) are then answered from the complete inventory, citing every paper, and marked **Complete inventory** in the UI. The **Inventory** page (sidebar) shows the full tables with evidence and exports CSV/Markdown; `/inventory benchmarks` does the same in the CLI. Other "list all…" questions use one passage from each of up to 30 papers and say the list may be incomplete. Variant names can be merged in `static/json/facet_aliases.json`.

Answers are grounded in the **full article text**, never in generated summaries. A question scoped to a paper (`--paper`, `/filter paper=…`, or **Ask about this paper** in the UI) sends the whole article to the model; corpus-wide questions retrieve the most relevant passages and expand each to its whole section. Answers cite passages inline as `[n]`, and the CLI prints a References list (title, year, section, pages). Interactive commands:

| Command | |
|---|---|
| `/papers`, `/find <topic>` | list the corpus / rank papers for a topic |
| `/summary <paper> [kind]` | show a generated summary (browsing only) |
| `/sources` | full text of the excerpts behind the last answer |
| `/filter paper=<name> year_min=2024 role=body` | restrict retrieval (`/filter clear`) |
| `/k <n>`, `/pipeline chain\|agent` | tune retrieval / switch pipeline |
| `/export` | save the answer, references and excerpts to `output/answers/` |
| `/clear`, `/exit` | |

**chain** (the default) makes one retrieval and one LLM call, which suits the free-tier rate limits. **agent** makes several tool calls and is better for questions like "which papers…" or "compare X across the corpus".

## 3. Web UI

```bash
uv run kb serve                   # → http://127.0.0.1:8000  (API reference at /docs)
```

The server only listens on this machine. To open it from another device set `WEB_UI_HOST=0.0.0.0` and a `WEB_UI_TOKEN`, then visit `http://<host>:8000/?token=<token>` once. Every script is also available as a `kb` subcommand (`kb ingest`, `kb ask`, `kb facets`, `kb reindex`, `kb query`, `kb db`); they take the same flags as the scripts.

## 4. The Library and Jobs pages

The app opens on the **Library**: every paper as a table you can search (title, authors), filter (year range, summary kind, your notes, and **Uses…** for papers whose inventory lists a benchmark, attack, defense, metric or baseline, e.g. "AgentDojo"), sort (title, year, authors) and page through. Select papers (or all that match a filter) to:

- **Ask about these**: a new conversation scoped to exactly those papers (answers read their full text);
- **Summarize** (choose the kind), **Re-extract inventory**, **Re-parse**: queued as jobs, in parallel within the machine's limits;
- **Export** as BibTeX, CSV or JSON;
- **Remove** (to the Trash).

**Check for updates** (Library header) compares the PDF folders with what is processed: every PDF in `LIBRARY_DIR` (default `bib/articles`) and in the paper repository (`PAPERS_DIR`) is matched against the catalog **by content hash**, so a renamed copy is not a new paper. The panel groups them as *New*, *Changed* (same name, different content), *Unfinished*, *In the trash*, *Up to date* and *Duplicate*, and lists papers whose PDF is missing. Tick the ones to process and choose **Parse + summary**, **Parse only** or **Summary only**, with the summary kind and model; they become jobs. PDFs from the paper repository are processed where they are, without copying them.

**Jobs** (sidebar) shows the running jobs live, with each resource pool's slots (filled dots are busy), why a job is waiting, logs, Cancel / Retry, and **Resume paused calls** after a quota pause. The history is kept in the catalog and shown a page at a time, grouped by day: filter **Active / Finished / All** and by status (done, failed, cancelled), and search by paper, file or link. **Add papers** shows only the latest jobs it started, with a link to the full history.

## 5. Paper repository

The paper repository is your collection on disk, outside this project: one folder per paper with the original PDF, the summaries as Markdown and their images.

```
my-papers/                      <- any folder, any name (PAPERS_DIR)
  AgentBound/
    AgentBound.pdf
    AgentBound_structured_full.md
    AgentBound_narrative.md
    img/figure3.png
```

- Set it in **Settings → Paper repository** (or `PAPERS_DIR` in `.env`). It can be its own Git repository you publish separately, or a synced cloud folder you share.
- Its PDFs are the originals: the reader opens them, *Check for updates* scans them, and they are processed where they are (no copy).
- After every summary job, the summary is written there as `<paper>_<kind>.md` (`PAPERS_EXPORT_SUMMARIES`, on by default). A note you edited (in the app, Obsidian or anywhere) is never replaced: a regenerated summary only updates files the app wrote and nobody changed since (recorded in `.kb-export.json`).
- Existing folders are found even when their name differs from the paper id (e.g. `agentBound/AgentBound.pdf`). `SHARED_BIB_DIR`, the older name of the setting, still works.

## 6. Settings and summary prompts

**Settings** (sidebar) edits the main settings: paper repository and inbox folders, chat / summary / inventory models, default summary kind, earlier versions kept, passages per answer. Values are validated, saved in `DATA_DIR/settings.json` (which overrides `.env`) and marked *applies now* or *after restart*. A variable set in the real environment wins and is shown locked. API keys are only read from `.env`: the panel shows which providers are ready, never a key.

**Settings → Summary prompts** lets you adapt what each summary kind covers and how it is written:

- you edit the kind's *guidance*; the system prompt (the paper is data, not instructions), the code-availability rule and the output structure (the JSON schema of structured kinds, Markdown for narrative) are fixed, shown read-only and always sent, and the answer is still validated against the schema;
- every save is a **new version** with a changelog note; **Use** switches to any earlier version or back to the built-in prompt, and nothing is deleted;
- the changelog lists every change, and each generated summary records the `prompt_version` it was made with;
- edits are checked (length, control characters) and stored atomically in `DATA_DIR/prompts/summary_prompts.json`; an unreadable file falls back to the built-in prompts instead of breaking summaries.

## 7. Read papers and annotate summaries

Click a paper in the web UI library to open the **reader**: the full article (figures, tables, a table of contents and a link to the PDF) on the left, and its summary in a Markdown editor on the right. **Article / Split / Summary** switches the layout; drag the divider to resize the panes.

**Layout:** the sidebar collapses with the button at its bottom edge (or `Ctrl+\`); the sidebar, the reader panes, the Markdown | preview split of the summary editor (Live mode) and the details drawer are resizable by dragging their edges (double-click resets). Click any image in an article, summary or preview to open it in a zoomable viewer (wheel, `+` / `-` / `0`, drag to pan, `Esc`). Layout choices are remembered in the browser.

- **Where notes are saved:** in the paper repository (section 5), as `<paper>/<paper>_<kind>.md`. The first save of a new paper creates its folder and copies the PDF.
- **What you edit:** your existing note if there is one, otherwise the generated summary as a starting point. The syntax is Obsidian-compatible: `==highlight==`, `![alt|400](img/image.png)`.
- **Files:** the reader's **Files** button shows where the paper's files are (the PDF says whether it is the shared original or the library copy, or why it is missing) and has a **Regenerate** form: pick the summary kind and the model and it runs as a job; the reader reloads the summary when it is done. The previous generated version is kept in `summaries/history/` and listed below the form, where **Load** puts it in the editor (save to keep it as your note). Your saved note is never overwritten by a regeneration. The equivalent CLI commands are listed too.
- **PDF:** opens the original from the paper repository when it has one, otherwise the library copy.
- **Editing:** a toolbar, `Ctrl+B / I / H`, `Ctrl+S` to save, and **Edit / Live / Preview** modes. Live shows the Markdown and the rendered summary side by side, kept aligned at headings (stacked when the pane is narrow).
- **Library status:** each paper shows **edited** (your note is in the paper repository) or **draft** (only the generated summary), and the **All / Edited / To review** filter shows what is left to review. Paste or drop an image and it's stored as `img/image-N.png`. Select text in the article and click **Quote in summary** to insert it with its section.
- **Safety:**
  - if the file changed elsewhere (e.g. in Obsidian) since you opened it, saving asks which version to keep instead of overwriting;
  - no backup copies are written next to your notes (use Git or your cloud folder's version history);
  - unsaved text survives as a local draft.
- **Answers are unaffected:** chat answers still use the article text only, never these notes.

## Configuration

All settings come from `.env` (see `.env.example`); the main ones can also be changed in **Settings** (section 6). The most important:

| Variable | Default | Purpose |
|---|---|---|
| `GEMINI_API_KEY`, `OPENROUTER_API_KEY` | – | API keys for the remote providers |
| `EMBED_PROVIDER` | `ollama` | `ollama` (`MODEL_EMBEDDER_NAME=bge-m3`) or `gemini` (`GEMINI_EMBED_MODEL`, `EMBED_DIMENSIONS`) |
| `OLLAMA_EMBED_NUM_CTX`, `OLLAMA_EMBED_KEEP_ALIVE`, `DEFAULT_BATCH_SIZE` | `2048`, `2m`, `8` | Memory bounds for local embeddings. Also set `OLLAMA_NUM_PARALLEL=1` and `OLLAMA_MAX_LOADED_MODELS=1` in the Ollama server's environment |
| `RAG_LLM_BACKEND` / `MODEL_LLM` | `gemini` / `gemini:gemini-3.8-flash` | Default answering model (`ollama` + `qwen3:8b` works offline); the UI menu can switch per conversation |
| `CHAT_MAX_CONVERSATIONS` | `30` | Saved web-UI chats kept in `logs/conversations/`; the least recently used are deleted beyond this |
| `RAG_FALLBACK_MODELS`, `SUMMARY_FALLBACK_MODELS` | `gemini:gemini-3.5-flash-lite,openrouter:nvidia/nemotron-3-super-120b-a12b:free` | Comma-separated fallbacks (any provider), used when a model is rate-limited or out of quota |
| `LIBRARY_DIR` | `bib/articles` | Where added and downloaded PDFs are stored (relative to the project or absolute) |
| `PAPERS_DIR` | – | Paper repository (one folder per paper): its PDFs are the originals the reader opens; summaries and edited notes are saved there (use forward slashes or single quotes in `.env`). Formerly `SHARED_BIB_DIR` |
| `PAPERS_EXPORT_SUMMARIES` | `true` | Write each generated summary into the paper repository (notes you edited are kept) |
| `ANTHROPIC_API_KEY`, `MISTRAL_API_KEY`, `GROQ_API_KEY`, `DEEPSEEK_API_KEY`, `CUSTOM_PROVIDERS` | – | More cloud providers (`anthropic:<model>`, …); see docs/MODELS.md |
| `SUMMARY_HISTORY_KEEP` | `10` | Earlier generated summaries kept per kind when one is regenerated |
| `GEMINI_EMBED_TPM`, `GEMINI_EMBED_RPM` | `30000`, `100` | Embedding pacer budget. Set these to your AI Studio limits; the pacer also lowers its budget itself on 429s |
| `RAG_REASONING_EFFORT`, `SUMMARY_REASONING_EFFORT` | `low`, `medium` | Thinking budget per task |
| `SUMMARY_VISION_MODEL` | `gemini:gemini-3.5-flash-lite` | Figure descriptions (`--describe-figures`) |
| `SUMMARIZATION_MODEL_NAME` | `gemini:gemini-3.8-flash` | Summary model |
| `DEFAULT_SUMMARY_ARCHITECTURE` | `full_context` | `full_context` (remote) or `map_reduce` (local Ollama, 4 GB GPU friendly) |
| `DEFAULT_COLLECTION` / `DEFAULT_SUMMARY_COLLECTION` | `scientific_chunks_v2` / `document_summaries_v2` | Chroma collections |
| `EMBED_CHUNK_SIZE` / `EMBED_CHUNK_OVERLAP` / `DEFAULT_BATCH_SIZE` | `1200` / `150` / `16` | Chunking and embedding batch size |
| `RAG_TOP_K`, `RAG_CONTEXT_CHARS`, `RAG_SECTION_CHARS` | `8`, `40000`, `6000` | Passages per corpus-wide answer, their context budget, max size of a section a fragment is expanded to |
| `RAG_FULL_TEXT_CHARS`, `RAG_MAX_TOKENS` | `160000`, `8192` | Full-article budget for paper-scoped questions; answer budget (Gemini counts thinking tokens in it) |
| `SUMMARY_MAX_INPUT_CHARS`, `SUMMARY_MIN_INTERVAL_SECONDS` | `180000`, `4` | Summary input budget and request pacing |

Paper titles, authors and years are extracted heuristically and then improved from structured summaries. To fix any of them by hand, use `static/json/paper_metadata.json`:

```json
{ "A-mem": { "title": "A-MEM: Agentic Memory for LLM Agents", "year": 2025, "venue": "NeurIPS" } }
```

## Troubleshooting

| Symptom | Fix |
|---|---|
| Every question or embedding batch takes ~2 s more than it should (Windows) | Use `http://127.0.0.1:11434` rather than `localhost` for Ollama: Python tries IPv6 first. The app already rewrites `localhost` to `127.0.0.1` |
| A CLI run says papers you already have are new, or paths point to another folder | The project was copied or moved: `uv run kb db check --fix` rewrites stored paths to this folder and merges duplicate entries |
| Summaries or answers hang, or say they used a fallback model | The selected model is overloaded (HTTP 503) or not answering. It is left after one retry / 25 s and skipped for 10 minutes (`MODEL_COOLDOWN_SECONDS`); the job log and `logs/ingestion.log` show `model_fallback` / `model_skipped` |
| `Connection refused :11434` | Run `ollama serve`: embeddings are needed for ingestion **and** every query |
| Machine runs low on memory | Run long jobs in your own terminal, close heavy apps, and keep the Ollama limits above. Never kill a re-index mid-write; stop it right after a `[n/93] … records` line |
| `GEMINI_API_KEY is not set` | Add your Google AI Studio key to `.env` |
| `was embedded with … but EMBED_PROVIDER/model is now …` | The collection belongs to another embedding model: switch `.env` back or re-index into a new collection |
| Chroma `InternalError … hnsw segment writer` | The index was corrupted by a killed process. Drop the collection (`uv run kb db drop <name>`) and re-index it |
| Keyword search misses a paper you just added outside the app | Run `uv run python -m scripts.keyword_index --sync` (or `--rebuild`); the web server also reconciles it after each ingestion |
| `Collection ... does not exist` | Run `uv run python -m scripts.reindex` or check `DEFAULT_COLLECTION` |
| `… daily quota exhausted` | All configured models are out of quota. Wait for the reset, or add fallbacks / billing |
| Summary marked "schema validation failed" | The model returned invalid JSON twice. The raw text is kept, so re-run with `--force-summary` or another model |
| Wrong title or year in citations | Add an entry to `static/json/paper_metadata.json` and re-run the re-index |

Tests: `uv run pytest`.

## Project layout

| Path | What it is |
|---|---|
| `kb/` | Application: CLI (`kb ...`), FastAPI app and routers (`kb/api`), job scheduler and stages, catalog (SQLite), settings, PDF resolution |
| `scripts/` | Pipeline library: Docling parsing, chunking and embeddings, retrieval, RAG, summaries and their prompts, inventory, providers and model catalog. Each module also runs as `python -m scripts.<name>` |
| `static/` | Web UI (plain HTML / CSS / JS, no build step), prompt templates, facet aliases |
| `tests/` | pytest suite (`uv run pytest`): no network or models needed |
| `docs/` | Architecture, API, models |
| `bib/articles/`, `output/`, `vector_db/`, `data/`, `logs/` | Your PDFs, parse outputs, index, catalog and logs: created locally, never versioned |

## License

MIT, see [LICENSE](LICENSE).
