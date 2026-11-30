# Troubleshooting

| Symptom | Fix |
|---|---|
| Every question or embedding batch takes ~2 s more than it should (Windows) | Use `http://127.0.0.1:11434` rather than `localhost` for Ollama: Python tries IPv6 first. The app already rewrites `localhost` to `127.0.0.1` |
| A CLI run says papers you already have are new, or paths point to another folder | The project was copied or moved: `uv run kb db check --fix` rewrites stored paths to this folder and merges duplicate entries |
| Summaries or answers hang, or say they used a fallback model | The selected model is overloaded (HTTP 503) or not answering. It is left after one retry / 25 s and skipped for 10 minutes (`MODEL_COOLDOWN_SECONDS`); the job log and `logs/ingestion.log` show `model_fallback` / `model_skipped` |
| `Connection refused :11434` | Run `ollama serve`: embeddings are needed for ingestion **and** every query |
| Machine runs low on memory | Run long jobs in your own terminal, close heavy apps, and keep the Ollama limits in [CONFIGURATION.md](CONFIGURATION.md#environment-variables). Never kill a re-index mid-write; stop it right after a `[n/N] … records` line |
| `GEMINI_API_KEY is not set` | Add your Google AI Studio key to `.env` |
| `was embedded with … but EMBED_PROVIDER/model is now …` | The collection belongs to another embedding model: switch `.env` back or re-index into a new collection |
| Chroma `InternalError … hnsw segment writer` | The index was corrupted by a killed process. Drop the collection (`uv run kb db drop <name>`) and re-index it |
| Keyword search misses a paper you just added outside the app | Run `uv run python -m scripts.keyword_index --sync` (or `--rebuild`); the web server also reconciles it after each ingestion |
| `Collection ... does not exist` | Run `uv run python -m scripts.reindex` or check `DEFAULT_COLLECTION` |
| `… daily quota exhausted` | All configured models are out of quota. Wait for the reset, or add fallbacks / billing |
| Summary marked "schema validation failed" | The model returned invalid JSON twice. The raw text is kept, so re-run with `--force-summary` or another model |
| Wrong title or year in citations | Add an entry to `static/json/paper_metadata.json` and re-run the re-index ([GUIDE.md](GUIDE.md#fixing-paper-metadata)) |

`uv run kb db check` reports most inconsistencies between the catalog, the index and the files; `--fix` applies the safe repairs.
