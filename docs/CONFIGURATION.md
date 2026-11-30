# Installation and configuration

- [Install with uv](#install-with-uv)
- [Install with Docker](#install-with-docker)
- [Models and providers](#models-and-providers)
- [Fully local setup](#fully-local-setup)
- [Web server access](#web-server-access)
- [Environment variables](#environment-variables)

Model choices per task and their rationale are in [MODELS.md](MODELS.md).

## Install with uv

```bash
git clone https://github.com/sarageoli/researchonit.git && cd researchonit
uv sync                       # Python >= 3.12 (https://docs.astral.sh/uv/)
cp .env.example .env          # set one API key, e.g. GEMINI_API_KEY (free tier) or OPENAI_API_KEY
ollama pull bge-m3            # local embeddings (or EMBED_PROVIDER=gemini / openai in .env)
uv run kb serve               # -> http://127.0.0.1:8000  (API reference at /docs)
```

Nothing personal is versioned: PDFs, outputs, the index, `data/` and `.env` are git-ignored.

## Install with Docker

```bash
cp .env.example .env              # set one API key, e.g. GEMINI_API_KEY
docker compose up -d --build      # first build: several minutes (Docling, CPU PyTorch)
# -> http://127.0.0.1:8000
```

- **Embeddings:** by default the container uses the Ollama on your computer (`ollama pull bge-m3`, reached as `host.docker.internal`). To run Ollama in a container too: `OLLAMA_URL=http://ollama:11434 docker compose --profile ollama up -d`, then `docker compose exec ollama ollama pull bge-m3`. Or skip Ollama with `EMBED_PROVIDER=gemini` (or `openai`) in `.env`.
- **Your files:** drop PDFs in `./bib/articles` (the inbox). The paper repository is `./papers`, or any folder of yours with `PAPERS_HOST_DIR=/path/to/my-papers` in `.env`. The catalog, parsed papers, index, logs and the Docling model cache are Docker volumes (`docker volume ls`): they survive restarts and rebuilds; `docker compose down -v` deletes them.
- **Settings:** the folders are fixed by `compose.yaml` (shown locked in Settings); everything else works as without Docker. The CLI runs in the container: `docker compose exec app kb --help`.
- Only this computer can open the UI (`127.0.0.1`). Set `WEB_UI_TOKEN` before publishing the port more widely.

## Models and providers

By default, embeddings run locally with `bge-m3` through Ollama: no quotas, about 25–30 minutes for a full re-index, and only 0.66 GB of VRAM with the bounded 2,048-token context. Summaries and answers use the Gemini API (`gemini-3.8-flash`), falling back to Flash-Lite and then OpenRouter's Nemotron 3 Super. To embed through the API instead, set `EMBED_PROVIDER=gemini` (`gemini-embedding-2`), which is slower on the free tier.

Model ids can be prefixed with their provider (`gemini:…`, `openrouter:…`, `openai:…`, `ollama:…`, `local:…`), and the fallback lists may mix providers. The model can also be chosen per task: in the web UI from the menu next to Answer / Explore, and on the CLI with aliases (`--model flash-lite`, `--summary-model nemotron`). `--list-models` shows the options. A collection remembers its embedding model, so switching `EMBED_PROVIDER` requires a re-index into a fresh collection.

Every task (answers, Explore, summaries, the inventory, figure descriptions, embeddings) can run on:

- **Ollama**: every chat model you have pulled appears in the web UI menus and in `--list-models`, with the capabilities Ollama reports (tool calling for Explore, vision for figures). Nothing to configure if Ollama runs on `localhost:11434` (`OLLAMA_BASE_URL` otherwise).
- **Any OpenAI-compatible local server** (LM Studio, llama.cpp `llama-server`, vLLM): set `LOCAL_LLM_BASE_URL` (e.g. `http://localhost:1234/v1`) and `LOCAL_LLM_CONTEXT` to the context the server was started with; its models appear as `local:<id>`.
- **OpenAI**: set `OPENAI_API_KEY`; its chat models appear as `openai:<id>`. `OPENAI_BASE_URL` points it at another OpenAI-compatible cloud service.
- **Anthropic, Mistral, Groq, DeepSeek**: set `ANTHROPIC_API_KEY` (etc.); their models appear as `anthropic:<id>`, `mistral:<id>`, …. Any other OpenAI-compatible service works without code changes: `CUSTOM_PROVIDERS=together`, `TOGETHER_BASE_URL`, `TOGETHER_API_KEY`. See [MODELS.md](MODELS.md).

Prompts are sized to the model's context window: Ollama gets `num_ctx` per request (the model's own window, capped by `OLLAMA_NUM_CTX`, default 8,192 for a 4 GB GPU; raise it if you have more memory). A paper that does not fit is summarized section by section (`map_reduce`, chosen automatically) and its inventory is extracted in parts; answers get the most relevant whole sections. Thinking is off for Ollama models unless `OLLAMA_THINK=true`.

## Fully local setup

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

## Web server access

The server only listens on this machine. To open it from another device set `WEB_UI_HOST=0.0.0.0` and a `WEB_UI_TOKEN`, then visit `http://<host>:8000/?token=<token>` once. See [API.md](API.md#access-and-security) and [SECURITY.md](../SECURITY.md).

## Environment variables

All settings come from `.env` (see `.env.example`); the main ones can also be changed in **Settings** in the web UI (see [GUIDE.md](GUIDE.md#settings-and-summary-prompts)). The most important:

| Variable | Default | Purpose |
|---|---|---|
| `GEMINI_API_KEY`, `OPENROUTER_API_KEY` | – | API keys for the remote providers |
| `ANTHROPIC_API_KEY`, `MISTRAL_API_KEY`, `GROQ_API_KEY`, `DEEPSEEK_API_KEY`, `CUSTOM_PROVIDERS` | – | More cloud providers (`anthropic:<model>`, …); see [MODELS.md](MODELS.md) |
| `EMBED_PROVIDER` | `ollama` | `ollama` (`MODEL_EMBEDDER_NAME=bge-m3`) or `gemini` (`GEMINI_EMBED_MODEL`, `EMBED_DIMENSIONS`) |
| `OLLAMA_EMBED_NUM_CTX`, `OLLAMA_EMBED_KEEP_ALIVE`, `DEFAULT_BATCH_SIZE` | `2048`, `2m`, `8` | Memory bounds for local embeddings. Also set `OLLAMA_NUM_PARALLEL=1` and `OLLAMA_MAX_LOADED_MODELS=1` in the Ollama server's environment |
| `RAG_LLM_BACKEND` / `MODEL_LLM` | `gemini` / `gemini:gemini-3.8-flash` | Default answering model (`ollama` + `qwen3:8b` works offline); the UI menu can switch per conversation |
| `RAG_FALLBACK_MODELS`, `SUMMARY_FALLBACK_MODELS` | `gemini:gemini-3.5-flash-lite,openrouter:nvidia/nemotron-3-super-120b-a12b:free` | Comma-separated fallbacks (any provider), used when a model is rate-limited or out of quota |
| `SUMMARIZATION_MODEL_NAME` | `gemini:gemini-3.8-flash` | Summary model |
| `SUMMARY_VISION_MODEL` | `gemini:gemini-3.5-flash-lite` | Figure descriptions (`--describe-figures`) |
| `DEFAULT_SUMMARY_ARCHITECTURE` | `full_context` | `full_context` (remote) or `map_reduce` (local Ollama, 4 GB GPU friendly) |
| `RAG_REASONING_EFFORT`, `SUMMARY_REASONING_EFFORT` | `low`, `medium` | Thinking budget per task |
| `LIBRARY_DIR` | `bib/articles` | Where added and downloaded PDFs are stored (relative to the project or absolute) |
| `PAPERS_DIR` | – | Paper repository (one folder per paper): its PDFs are the originals the reader opens; summaries and edited notes are saved there (use forward slashes or single quotes in `.env`). Formerly `SHARED_BIB_DIR` |
| `PAPERS_EXPORT_SUMMARIES` | `true` | Write each generated summary into the paper repository (notes you edited are kept) |
| `SUMMARY_HISTORY_KEEP` | `10` | Earlier generated summaries kept per kind when one is regenerated |
| `CHAT_MAX_CONVERSATIONS` | `30` | Saved web-UI chats kept in `logs/conversations/`; the least recently used are deleted beyond this |
| `GEMINI_EMBED_TPM`, `GEMINI_EMBED_RPM` | `30000`, `100` | Embedding pacer budget. Set these to your AI Studio limits; the pacer also lowers its budget itself on 429s |
| `DEFAULT_COLLECTION` / `DEFAULT_SUMMARY_COLLECTION` | see `.env.example` | Chroma collections for chunks and summaries |
| `EMBED_CHUNK_SIZE` / `EMBED_CHUNK_OVERLAP` / `DEFAULT_BATCH_SIZE` | `1200` / `150` / `16` | Chunking and embedding batch size |
| `RAG_TOP_K`, `RAG_CONTEXT_CHARS`, `RAG_SECTION_CHARS` | `8`, `40000`, `6000` | Passages per corpus-wide answer, their context budget, max size of a section a fragment is expanded to |
| `RAG_FULL_TEXT_CHARS`, `RAG_MAX_TOKENS` | `160000`, `8192` | Full-article budget for paper-scoped questions; answer budget (Gemini counts thinking tokens in it) |
| `SUMMARY_MAX_INPUT_CHARS`, `SUMMARY_MIN_INTERVAL_SECONDS` | `180000`, `4` | Summary input budget and request pacing |
| `INGEST_PARSE_WORKERS`, `INGEST_REMOTE_LLM_WORKERS`, `INGEST_LOCAL_LLM_WORKERS`, `INGEST_GPU_WORKERS` | sized to the machine | Job scheduler pools (see [GUIDE.md](GUIDE.md#jobs-and-the-scheduler)) |
| `KB_PROFILE` | `agent-security` | Inventory profile: a name from `profiles/` or `DATA_DIR/profiles/`, or a path to a YAML file (also in **Settings**; see [GUIDE.md](GUIDE.md#adapt-the-inventory-to-your-field)) |
