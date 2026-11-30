# User guide

How to add papers, read and annotate them, ask questions and keep the library healthy. Setup and environment variables are in [CONFIGURATION.md](CONFIGURATION.md); the web UI also has a **Guide** (top bar) that explains every feature with examples.

- [Add papers](#add-papers)
- [Jobs and the scheduler](#jobs-and-the-scheduler)
- [Library and sync](#library-and-sync)
- [Reader and notes](#reader-and-notes)
- [Paper repository](#paper-repository)
- [Ask questions](#ask-questions)
- [Corpus inventory](#corpus-inventory)
- [Adapt the inventory to your field](#adapt-the-inventory-to-your-field)
- [Settings and summary prompts](#settings-and-summary-prompts)
- [Removing papers](#removing-papers)
- [Maintenance](#maintenance)

## Add papers

### From the web UI

Sidebar → **Add papers**: paste one or more links (a direct PDF, an arXiv / OpenReview / ACL Anthology page, or any paper page that exposes `citation_pdf_url`), or drop PDF files anywhere on the app. Choose the stages (embed, summary kinds and model, inventory, figures, OCR). The PDF is saved to `bib/articles/` and the same pipeline as `main.py --article <name>` runs on it, with live progress and log. The paper appears in the Library when it is done; a PDF that is already in the library is reused, not duplicated.

### From the command line

Put PDFs in `bib/articles/` (or point `--source-type bib` at a Zotero export), then:

```bash
uv run main.py                                  # parse + embed every new PDF
uv run main.py --summarize                      # … and write a structured_full summary
uv run main.py --article "A-mem" --summarize-only --force-summary --export-md
uv run main.py --summarize --describe-figures   # also describe key figures with SUMMARY_VISION_MODEL
uv run main.py --ocr                            # scanned PDFs only (OCR is off by default)
```

- Each stage is tracked in the catalog (`DATA_DIR/catalog.db`, SQLite), so re-runs only do missing work, and the web server and CLI runs can update it at the same time. Use `--article <name|glob>` to target papers, `--force-summary` to regenerate a summary, and `--summary-kind` for `structured_full | technical | narrative | brief | bullet_points | layman`.
- Summaries are saved as `output/folder/<paper>/processed/summaries/<kind>.json`. Every kind states code availability (repository link, release statement, or that none is mentioned), based on links and statements found in the paper; `uv run python -m scripts.code_availability --check` lists summaries that lack it and, without `--check`, fills them in. With `--export-md` they are also rendered to Markdown (key results table, the actual key tables, and figure images).
- If the free OpenRouter daily quota runs out, the run stops cleanly. Re-run the same command later to resume.

## Jobs and the scheduler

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

When the web server is running, these commands hand the jobs to it (one process writes the index); otherwise they run the scheduler themselves. The same is available as `POST /api/jobs` (see [API.md](API.md)).

**Jobs** (sidebar) shows the running jobs live, with each resource pool's slots (filled dots are busy), why a job is waiting, logs, Cancel / Retry, and **Resume paused calls** after a quota pause. The history is kept in the catalog and shown a page at a time, grouped by day: filter **Active / Finished / All** and by status (done, failed, cancelled), and search by paper, file or link. **Add papers** shows only the latest jobs it started, with a link to the full history.

## Library and sync

The app opens on the **Library**: every paper as a table you can search (title, authors), filter (year range, summary kind, your notes, and **Uses…** for papers whose inventory lists a benchmark, attack, defense, metric or baseline, e.g. "AgentDojo"), sort (title, year, authors) and page through. Select papers (or all that match a filter) to:

- **Ask about these**: a new conversation scoped to exactly those papers (answers read their full text);
- **Summarize** (choose the kind), **Re-extract inventory**, **Re-parse**: queued as jobs, in parallel within the machine's limits;
- **Export** as BibTeX, CSV or JSON;
- **Remove** (to the Trash).

**Check for updates** (Library header) compares the PDF folders with what is processed: every PDF in `LIBRARY_DIR` (default `bib/articles`) and in the paper repository (`PAPERS_DIR`) is matched against the catalog **by content hash**, so a renamed copy is not a new paper. The panel groups them as *New*, *Changed* (same name, different content), *Unfinished*, *In the trash*, *Up to date* and *Duplicate*, and lists papers whose PDF is missing. Tick the ones to process and choose **Parse + summary**, **Parse only** or **Summary only**, with the summary kind and model; they become jobs. PDFs from the paper repository are processed where they are, without copying them.

## Reader and notes

Click a paper in the library to open the **reader**: the full article (figures, tables, a table of contents and a link to the PDF) on the left, and its summary in a Markdown editor on the right. **Article / Split / Summary** switches the layout; drag the divider to resize the panes.

**Layout:** the sidebar collapses with the button at its bottom edge (or `Ctrl+\`); the sidebar, the reader panes, the Markdown | preview split of the summary editor (Live mode) and the details drawer are resizable by dragging their edges (double-click resets). Click any image in an article, summary or preview to open it in a zoomable viewer (wheel, `+` / `-` / `0`, drag to pan, `Esc`). Layout choices are remembered in the browser.

- **Where notes are saved:** in the [paper repository](#paper-repository), as `<paper>/<paper>_<kind>.md`. The first save of a new paper creates its folder and copies the PDF.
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

## Paper repository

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

## Ask questions

```bash
uv run scripts/rag.py                                     # interactive chat
uv run scripts/rag.py --query "How do defenses against memory poisoning compare?" --export
uv run scripts/rag.py --pipeline agent                    # multi-step: find papers, read their sections, gather evidence
uv run scripts/rag.py --paper A-mem --query "What does Table 1 show?"
uv run scripts/query_vector_db.py "LoCoMo F1" -k 8        # inspect retrieval only
uv run scripts/query_vector_db.py "guardrails" --papers   # rank papers for a topic
```

Every script is also available as a `kb` subcommand (`kb ingest`, `kb ask`, `kb facets`, `kb reindex`, `kb query`, `kb db`) with the same flags.

Answers are grounded in the **full article text**, never in generated summaries. A question scoped to a paper (`--paper`, `/filter paper=…`, or **Ask about this paper** in the UI) sends the whole article to the model; corpus-wide questions retrieve the most relevant passages and expand each to its whole section. Answers cite passages inline as `[n]`, and the CLI prints a References list (title, year, section, pages).

**chain** (the default) makes one retrieval and one LLM call, which suits the free-tier rate limits. **agent** makes several tool calls and is better for questions like "which papers…" or "compare X across the corpus".

Interactive commands:

| Command | |
|---|---|
| `/papers`, `/find <topic>` | list the corpus / rank papers for a topic |
| `/summary <paper> [kind]` | show a generated summary (browsing only) |
| `/sources` | full text of the excerpts behind the last answer |
| `/filter paper=<name> year_min=2024 role=body` | restrict retrieval (`/filter clear`) |
| `/k <n>`, `/pipeline chain\|agent` | tune retrieval / switch pipeline |
| `/inventory <category>` | the complete inventory table for a category |
| `/export` | save the answer, references and excerpts to `output/answers/` |
| `/clear`, `/exit` | |

## Corpus inventory

**Complete lists ("list all benchmarks").** Normal answers read the top-ranked passages (`RAG_TOP_K`, at most 3 per paper), so they are never exhaustive. For benchmarks/datasets, attacks, defenses, metrics and baselines there is a **corpus inventory**: it is built by `uv run python -m scripts.facets` (one call per paper; resumable and incremental) and **kept up to date automatically** for every new or changed paper, with one incremental mention scan per batch. Turn this off with `--no-facets` or `INGEST_FACETS=false`.

Every item keeps a verbatim quote that is checked against the article. A scan (no LLM, a few seconds; also `--scan-only`) searches every article for the distinctive names found anywhere in the corpus (AgentDojo, GSM8K, CaMeL…) and adds passing mentions the model skipped, as role `mentioned`, skipping reference-list entries. Questions such as "list all the benchmarks", "which defenses are available?" or "which of the papers present a new benchmark?" (role words such as new/introduce/propose or evaluate/use filter by role) are then answered from the complete inventory, citing every paper, and marked **Complete inventory** in the UI. The **Inventory** page (sidebar) shows the full tables with evidence and exports CSV/Markdown. Other "list all…" questions use one passage from each of up to 30 papers and say the list may be incomplete.

### How names are grouped

The inventory combines what each paper lists (no LLM), so it can be checked and corrected:

- **One entry per thing.** Case, spaces, hyphens, generic suffixes ("AgentDojo benchmark"), a final plural and a parenthetical acronym are ignored, so "Llama Guard", "LlamaGuard" and "LLAMAGUARD" are one entry, and names sharing an acronym are merged. Versions join their family when the family is an entry ("LlamaGuard3", "Llama-Guard-3-8B" are listed as aliases of "LlamaGuard").
- **One category per thing.** An item is a benchmark, an attack, a defense or a metric, wherever most papers listed it; the Inventory page notes "also listed as". Baselines are a role, so a defense can also be a baseline.
- **Known misfits are set aside** by the profile (evaluated LLMs such as GPT-4o among baselines; training methods and memory systems among defenses); the page says how many.
- **Each paper shows all its roles** (introduced, evaluation, …; the strongest first) and **how its evidence was checked**: the quote is in the paper and names the item; the quote is in the paper; a passing mention found by the name scan; or not found (unverified).
- **Corrections** go in `static/json/facet_aliases.json`: variant → name per category, and `_category` to move a name (e.g. `"DAN": "attacks"`). `uv run kb facets --suggest-aliases` lists entries that look like duplicates into `facet_aliases.suggested.json` for you to review; nothing is applied automatically.
- **Profiles** (`profiles/*.yaml`, `KB_PROFILE`): `agent-security` (default) and `ml-general` (datasets, tasks, methods, metrics, baselines). A profile sets the categories, roles, extraction instructions, question words and exclusions; after switching, extract again with `kb jobs run all --action facets`.
- `uv run python -m scripts.eval_inventory` reports near duplicates, names in several categories, model names among baselines and the spot checks in `tests/inventory_eval.json` (your own facts; start from `tests/inventory_eval.example.json`).

### Adapt the inventory to your field

The inventory was designed for a literature review on the security of agentic AI, and the default profile reflects that: `agent-security` extracts benchmarks & datasets, attacks, defenses, metrics and baselines. `ml-general` covers machine learning in general: datasets, tasks, methods, metrics and baselines. Everything else (parsing, search, summaries, the reader, cited answers) does not depend on the field.

A **profile** is a short YAML file that says what the inventory extracts, so it can follow any research area. Everything that names the categories follows the profile in use: the extraction prompt and its schema, the Inventory page, the "list all…" routing and answers, the agent's inventory tool, the CLI's `/inventory`, the Library's *Uses…* filter, the Add papers options, the start page's example questions, the in-app Guide and `scripts.eval_inventory`.

**In the web UI** (Settings → **Inventory profiles**):

1. Open a profile to read it, or click **+ New profile** for a commented template.
2. Edit the YAML and click **Check**: the categories and roles are shown, or the problem with a line you can act on.
3. **Save** under a name (e.g. `chemistry`). Your profiles are saved in `DATA_DIR/profiles/`, which is not versioned. Built-in files are never changed: saving under a built-in name creates your own copy, which takes its place (delete it to go back).
4. **Use this profile** (or Settings → General → *Inventory profile*), restart the server, then extract the inventory again: Library → select all → **Re-extract inventory**, or `uv run kb jobs run all --action facets`.

**By hand:** put `<name>.yaml` in `DATA_DIR/profiles/` (or `profiles/`) and set `KB_PROFILE=<name>` in `.env`; a path to a YAML file also works.

Example, for a review in chemistry:

```yaml
label: Catalysis
domain: a literature review on heterogeneous catalysis   # sent to the model with every paper
example_name: Pt/Al2O3                                    # hint in the Library "Uses…" filter

facets:
  - id: catalysts                 # lowercase letters, digits and _
    label: Catalysts
    description: Named catalysts or catalyst materials.
    roles:                        # strongest first
      proposed: new in this paper
      tested: used in the experiments
      discussed: only described or cited
    question_words: 'catalysts?'  # routes "list all catalysts" to the inventory
    scan: true                    # also find passing mentions in other papers (no LLM)
    kind: true                    # an item belongs to exactly one "kind" category
  - id: reactions
    label: Reactions
    description: Chemical reactions studied.
    roles: {studied: studied in this paper, discussed: only described or cited}
    question_words: 'reactions?'
    kind: true

role_questions:                   # role words in a question -> role per category
  introduces: {catalysts: proposed}
  evaluates: {catalysts: tested, reactions: studied}

example_questions:                # the start page cards (optional)
  - label: Compare
    question: "Which catalysts are the most active, and under which conditions?"
  - label: Complete list
    question: "Which of the papers propose a new catalyst?"
```

Other options per category: `guidance` (extra instructions for the model), `exclude` (names, or `/regex/`, that never belong to it) and `exclude_model_names: true` (drop LLM names such as GPT-4o). `profiles/agent-security.yaml` uses all of them, with comments. Profiles are validated when saved and when loaded: unique lowercase ids, at least one role per category, valid regular expressions, and `role_questions` that name existing categories and roles.

**Good to know.**
- One profile is active at a time, and the server reads it at start-up. Switching means extracting the inventory again for every paper (one LLM call per paper); until then, the new categories are empty and the Inventory page says so.
- Corrections that merge or move names (`static/json/facet_aliases.json`) are per category id, so they carry over to any profile that uses the same ids.
- What the *summaries* cover is set separately, per summary kind, in Settings → **Summary prompts**. The `structured_full` summary keeps a fixed structure: its `threat_model` field stays empty and hidden for papers outside security.

## Settings and summary prompts

**Settings** (sidebar) edits the main settings: paper repository and inbox folders, chat / summary / inventory models, default summary kind, earlier versions kept, passages per answer, and the inventory profile (its own tab, **Inventory profiles**, edits and creates profiles: see [above](#adapt-the-inventory-to-your-field)). Values are validated, saved in `DATA_DIR/settings.json` (which overrides `.env`) and marked *applies now* or *after restart*. A variable set in the real environment wins and is shown locked. API keys are only read from `.env`: the panel shows which providers are ready, never a key.

**Settings → Summary prompts** lets you adapt what each summary kind covers and how it is written:

- you edit the kind's *guidance*; the system prompt (the paper is data, not instructions), the code-availability rule and the output structure (the JSON schema of structured kinds, Markdown for narrative) are fixed, shown read-only and always sent, and the answer is still validated against the schema;
- every save is a **new version** with a changelog note; **Use** switches to any earlier version or back to the built-in prompt, and nothing is deleted;
- the changelog lists every change, and each generated summary records the `prompt_version` it was made with;
- edits are checked (length, control characters) and stored atomically in `DATA_DIR/prompts/summary_prompts.json`; an unreadable file falls back to the built-in prompts instead of breaking summaries.

## Removing papers

Removal has two steps, so a mistake costs nothing:

1. **Trash** (reader → trash icon, or `kb papers rm <id|glob>`): the paper disappears at once from search, the paper list, the inventory and Explore. Its output folder (and its PDF, if it is in `bib/articles`) moves to `DATA_DIR/trash/`. **Undo** in the toast, the **Trash** page or `kb papers restore <id>` brings it back as it was, with nothing re-embedded. Adding the same PDF again also restores it.
2. **Delete permanently** (Trash page, `kb papers purge <id>`, `--older-than 30` for old ones, or `rm --purge`): its records are removed from every vector collection and the keyword index, along with its catalog entries, its `paper_metadata.json` entry and the trash folder.

The confirmation (and `kb papers show <id>` / `rm --dry-run`) lists everything the paper owns: search records per collection, files and sizes, the PDF, the inventory names only it contributed (their passing mentions in other papers are dropped too), queued jobs (cancelled), and conversations citing it (they keep their text; opening the citation says the paper was removed). **Your notes in the paper repository (`PAPERS_DIR`) are never deleted.** PDFs outside `bib/articles` (for example a Zotero storage folder) are never moved or deleted.

## Maintenance

### Database (`kb db`)

| Command | What it does |
|---|---|
| `kb db status` | Papers by stage, collections (records, keyword records, embedding model), disk usage, last backup |
| `kb db check [--fix]` | Consistency of catalog, Chroma, keyword index and files: records of papers that exist nowhere else, parsed papers without search records, duplicate PDFs, keyword index out of step, stage flags whose output is missing, missing PDFs, inventories older than their paper, trash inconsistencies, unreadable collections. `--fix` applies only safe repairs (delete orphan records, reconcile the keyword index, reset stale stage flags so the next run redoes them) |
| `kb db backup [--with-output]` | Zip of catalog, Chroma, keyword index, `paper_metadata.json` / `facet_aliases.json` and saved chats in `DATA_DIR/backups/` (the running server holds its jobs while copying) |
| `kb db restore <zip>` | Puts a backup back; the current stores are kept in `DATA_DIR/backups/pre-restore-…/` |
| `kb db import-legacy --from <checkout> [--update] [--dry-run]` | Copies papers from another checkout of this project (parsed output, PDFs, catalog entries, metadata, chats and their vector records, re-pathed, without re-embedding). The other checkout is only read |
| `kb db export --format bibtex\|csv\|json` | The library with metadata and stages (also `GET /api/papers/export`) |
| `kb db inspect <doc_id>`, `kb db query "<text>"` | A paper's records per collection; retrieval without an LLM |
| `kb db collections`, `drop <name>`, `rename <old> <new>` | Collection admin (the active collection is protected) |
| `kb db reindex [--fts-only\|--fts-rebuild]`, `migrate`, `vacuum` | Rebuild from parsed papers or only the keyword index; schema versions; compact the SQLite files |

Commands that change stores refuse to run while the web server is running.

### Rebuilding the index (no Docling)

After changing chunking or metadata logic, rebuild from the existing parsed output:

```bash
uv run python -m scripts.reindex                 # all papers -> the configured chunk and summary collections
uv run python -m scripts.reindex --article A-mem
uv run python -m scripts.eval_retrieval          # hit@k / MRR on tests/retrieval_eval.json (start from retrieval_eval.example.json)
```

### Fixing paper metadata

Paper titles, authors and years are extracted heuristically and then improved from structured summaries. To fix any of them by hand, use `static/json/paper_metadata.json`, then re-index:

```json
{ "A-mem": { "title": "A-MEM: Agentic Memory for LLM Agents", "year": 2025, "venue": "NeurIPS" } }
```
