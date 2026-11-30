# REST API (`kb/api/`, port 8000)

Served by FastAPI (`uv run kb serve`). The interactive reference with request schemas is at `/docs` (OpenAPI at `/openapi.json`). Errors are returned as `{"error": "..."}` with the HTTP status; invalid request bodies give 400.

All chat endpoints go through `rag.answer_question`, so the returned `sources` are exactly the excerpts the model cited.

| Method | Path | Body / query | Returns |
|---|---|---|---|
| GET | `/` | – | chat UI (`static/chatbot.html`) |
| GET | `/health`, `/api/status` | – | model, backend, collections |
| POST | `/api/chat` | `query`, `pipeline` (`chain`\|`agent`), `model`, `conversation_id`, `scope`, `include_history`, `k`, `paper` or `papers`, `filters`, `dense_only`, `collection` | `answer`, `sources` (cited), `retrieved`, `invalid_citations`, `model`, `fallback`, `conversation`. Without `conversation_id` the most recent chat continues |
| POST | `/api/chat/stream` | same as `/api/chat`; without `conversation_id` a new chat is created | NDJSON: `start` (`conversation_id`), `token`… (chain), `response` (`model`, `model_ref`, `fallback`, `route` = `retrieval`\|`broad`\|`inventory`, `facet`, `conversation`), `done` \| `error`. Unknown or unsuitable `model` → 400 |
| GET | `/api/models` | `?task=answer\|explore` | catalog options (`ref`, `label`, `available`, `reason`, `default`, `free`, `preview`, `note`) |
| GET | `/api/profile` | – | the inventory profile in use: `name`, `label`, `domain`, `facets` (`id`, `label`, `description`, `roles`, `kind`, `scan`), `example_questions`, `example_name` |
| GET | `/api/inventory` | `?facet=<category id of the profile>&q=&verified=1` (no facet: the first category) | complete inventory entries (`name`, `aliases`, `count`, `papers` with `role`, `evidence`, `section`, `verified`), `counts` per facet, `coverage` |
| GET | `/api/inventory/export` | `?facet=&q=&format=csv\|md` | file download (CSV opens in Excel) |
| GET | `/api/ingest/options` | – | choices for adding papers: `summary_kinds`, `summary_models`, `summary_architectures`, `facets_default` and the defaults |
| POST | `/api/ingest` | JSON `urls` (PDF, arXiv, OpenReview, ACL or a page with `citation_pdf_url`), `name` (single URL), `options`; or multipart `files` (PDFs) + `options` (JSON string) | `202 {jobs}`. The PDF is saved to `bib/articles` and becomes a scheduler job (stages download, parse, embed, summarize, facets). `options`: `embed`, `summary_kinds` (list; needs `embed`), `summary_model`, `summary_architecture`, `facets`, `facets_model`, `figures`, `describe_figures`, `ocr`, `force_summary` |
| GET | `/api/ingest/jobs` | – | jobs, newest first (`status` = `queued`\|`waiting`\|`running`\|`done`\|`error`\|`cancelled`, `stage`, `stages`, `done_stages`, `waiting` (why), `doc_id`, `duplicate`, `error`, `last_line`) |
| GET, DELETE | `/api/ingest/jobs/<id>` | – | one job with its `log`; DELETE cancels a queued, waiting or running job (a running stage finishes first) |
| GET | `/api/jobs` | `?status=&limit=` | jobs (any origin), `counts` per status, `pools` (size, active, waiting, pause) and the detected `resources` |
| POST | `/api/jobs` | `doc_ids`, `options` with `actions` (`parse`\|`embed`\|`summarize`\|`facets`) and e.g. `summary_kinds`, `summary_model`, `facets_model` | `202 {jobs}`: one job per paper already in the library, redoing those stages (a re-parse is re-embedded) |
| GET | `/api/jobs/events` | – | server-sent events: `jobs` (list + pools) on every change |
| GET, DELETE | `/api/jobs/<id>` | – | one job with its `log` / cancel |
| POST | `/api/jobs/<id>/retry` | – | queue a failed or cancelled job again from its first unfinished stage |
| GET | `/api/jobs/history` | `group` (`active`\|`finished`\|`all`), `status`, `q` (paper, file or link), `offset`, `limit` (max 200) | a page of the whole job history, newest first: `jobs`, `total`, `groups` (count per group); finished jobs come from the catalog |
| GET, PUT | `/api/settings` | PUT: `values` {name: value} | editable settings (`fields`: value, `live` or after restart, `locked` when set in the environment), `providers` (configured or not, never the key), `restart_needed`; PUT validates all values first and saves them to `DATA_DIR/settings.json` |
| DELETE | `/api/settings/<name>` | – | forget the panel's value (back to `.env`) |
| GET | `/api/settings/prompts` | – | summary kinds with the prompt version in use, and the latest `changelog` entries |
| GET, PUT | `/api/settings/prompts/<kind>` | PUT: `text`, `note` | the guidance in use, the built-in one, all `versions`, the fixed parts (`locked`: system prompt, rules, output fields); PUT saves a new version and makes it active |
| POST | `/api/settings/prompts/<kind>/restore` | `version` (0 = built-in), `note` | use an earlier version again |
| GET | `/api/settings/prompts/changelog` | `?kind=&limit=` | every prompt change, newest first |
| GET | `/api/settings/profiles` | – | built-in and personal inventory profiles (`builtin`, `overrides_builtin`, `active`, `categories`, `error` if it does not load), the profile in use, your profiles folder |
| GET, PUT | `/api/settings/profiles/<name>` | PUT: `text` (YAML) | a profile's YAML; PUT validates it and saves it as your own in `DATA_DIR/profiles` (built-in files are never written; your copy of a built-in one takes its place) |
| POST | `/api/settings/profiles/check` | `text` | validate a profile without saving it (the parsed categories, or the error) |
| DELETE | `/api/settings/profiles/<name>` | – | delete one of your profiles (not a built-in one, not the one in use) |
| POST | `/api/jobs/resume` | `?pool=llm:gemini` | lift quota pauses now |
| GET, POST | `/api/conversations` | POST: `mode`, `scope`, `model` | saved chats, newest first, and `max_conversations` |
| GET, PATCH, DELETE | `/api/conversations/<id>` | PATCH: `title`, `mode`, `scope`, `model` | one chat with its `messages` |
| POST | `/api/retrieve` | `query`, `k`, `paper(s)`, `filters`, `dense_only` | `sources` without generation |
| GET | `/api/papers` | `?q=topic&k=10`, or library filters `match`, `year_min`, `year_max`, `summary_kind`, `notes` (`edited`\|`generated`\|`none`), `inventory` (papers listing an inventory item whose name contains it), `sort` (`title`\|`year`\|`authors`), `order`, `offset`, `limit` | papers with `notes` and `summary_kinds`, `total` after filtering, `library_size`, `notes_counts`, all `summary_kinds`; or papers ranked for `q` |
| GET | `/api/library/sync` | – | every PDF in `LIBRARY_DIR` and the paper repository (`PAPERS_DIR`): `items` (`path`, `name`, `location` = `library`\|`shared`, `status` = `new`\|`modified`\|`pending`\|`processed`\|`trashed`\|`duplicate`, `doc_id`, `summaries`, `duplicate_of`, `detail`), `counts`, `missing` (papers whose PDF is gone), the two folders |
| POST | `/api/library/sync` | `paths` (from the scan), `stages` (`parse`\|`summarize`\|`both`), `summary_kinds`, `summary_model` | `202 {jobs, skipped}`: new / trashed PDFs are processed in place, changed ones re-parsed, processed ones re-summarized; paths not in the scan, duplicates and summary-only on unparsed PDFs are skipped with a reason |
| GET | `/api/papers/<doc_id>/pdf` | – | the PDF: the paper-repository original if there is one, else the library copy (`X-PDF-Origin` header); 404 with the reason when missing |
| GET | `/api/papers/<doc_id>/summaries/<kind>/versions/<version>` | – | an earlier generated summary as Markdown (`/info` lists them in `summary_versions`) |
| GET | `/api/papers/<doc_id>/removal-plan` | – | what removing the paper touches: `records` per collection, `keyword_records`, `article_dir` + size, `pdf_path` (`pdf_moved`), `manifest_sources`, `mention_names`, `active_jobs`, `conversations`, `notes` (kept) |
| DELETE | `/api/papers/<doc_id>` | `?purge=true&keep_pdf=true` | moves the paper to the trash (`purge`: deletes it permanently); 409 if a job is processing it |
| POST | `/api/papers/batch-delete` | `doc_ids`, `purge`, `keep_pdf` | per paper results and `errors` |
| POST | `/api/papers/<doc_id>/restore` | – | brings a trashed paper back |
| GET | `/api/trash` | – | trashed papers (`trashed_at`, `bytes`) |
| DELETE | `/api/trash/<doc_id>` | – | deletes a trashed paper permanently |
| POST | `/api/trash/purge` | `?older_than_days=` | empties the trash (or the papers trashed more than N days ago) |
| GET | `/api/papers/<paper>/summary` | `?kind=structured_full` | stored summary (`text`, `structured`, key table/figure ids) |
| GET | `/api/papers/<doc_id>/article` | – | full article Markdown (figures linked) + outline |
| GET | `/api/papers/<doc_id>/files/<path>` | – | files from the paper's output folder (figures) |
| GET | `/api/papers/<doc_id>/pdf` | – | the original PDF |
| GET | `/api/papers/<doc_id>/notes` | `?kind=narrative` | note from the shared bib, else the generated summary (`source`, `mtime`, `kinds`, `writable`) |
| PUT | `/api/papers/<doc_id>/notes` | `kind`, `content`, `base_mtime`, `force` | saves to the shared bib; `409 {mtime, content}` if the file changed since `base_mtime` |
| POST | `/api/papers/<doc_id>/notes/images` | multipart `image` | stores `img/image-N.<ext>` in the paper's shared folder |
| GET | `/api/papers/<doc_id>/shared/<path>` | – | files referenced by a note (e.g. `img/image-1.png`) |
| GET | `/api/collections` | – | Chroma collections and counts |
| POST | `/api/clear-cache` | – | clears the query-embedding cache |
| POST | `/api/v1/chat/completions` | OpenAI format | OpenAI-format answer (with a References block) |
| GET | `/api/v1/models` | – | OpenAI-format model list |

`filters` keys are `doc_ids`, `roles`, `exclude_roles`, `types`, `year_min` and `year_max`.

Each source has these fields: `n, doc_id, title, year, authors, section, pages, type, text, score, pdf_path, citation`.

```bash
curl -X POST localhost:8000/api/chat -H "Content-Type: application/json" \
  -d '{"query": "How is memory poisoning evaluated?", "pipeline": "chain", "k": 8}'
curl "localhost:8000/api/papers?q=guardrails&k=5"
curl "localhost:8000/api/papers/A-mem/summary"
```

Reader endpoints answer **410** `{"error", "removed": true}` for a paper in the trash.

## Access and security

- The server listens on `127.0.0.1` only. To reach it from other machines set `WEB_UI_HOST=0.0.0.0` **and** `WEB_UI_TOKEN`.
- With `WEB_UI_TOKEN` set, every request (except `/static/`) needs `Authorization: Bearer <token>`. In a browser, open `/?token=<token>` once; the token is then kept in an HttpOnly cookie.
- Browsers on other origins are refused unless they are listed in `WEB_UI_CORS_ORIGINS` (comma-separated).
- Adding papers by URL refuses local and private addresses (also after redirects) unless `INGEST_ALLOW_PRIVATE_URLS=true`.
