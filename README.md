<div align="center">

# ResearchOnIt

**Turn a folder of scientific PDFs into a knowledge base you can search, read, annotate and question, with every answer cited.**

![Python](https://img.shields.io/badge/python-3.12%2B-3776AB?logo=python&logoColor=white)
![License: MIT](https://img.shields.io/badge/license-MIT-green)
![Runs locally](https://img.shields.io/badge/runs-locally-informational)
![Docker](https://img.shields.io/badge/docker-ready-2496ED?logo=docker&logoColor=white)

[Quick start](#quick-start) · [How it works](#how-it-works) · [User guide](docs/GUIDE.md) · [Configuration](docs/CONFIGURATION.md) · [Architecture](docs/ARCHITECTURE.md)

</div>

---

Built for literature reviews. Drop in PDFs or paste arXiv links. ResearchOnIt parses each paper, indexes it for hybrid search and writes structured summaries. It also builds a corpus-wide inventory of benchmarks, attacks, defenses and metrics. You then ask questions and get answers grounded in the full text, with `[n]` citations to the exact section and page. It runs on your machine, with cloud or fully local models.

## Highlights

| | |
|---|---|
| **Cited answers** | RAG over the full article text (never over summaries), with hybrid retrieval (dense + BM25, fused with RRF). A one-shot *chain* pipeline, or an *agent* that searches and reads papers to answer "compare X across the corpus". |
| **Complete inventory, your categories** | "List all the benchmarks" is answered from a corpus-wide inventory, not from the top passages. Each item carries a verbatim quote that is checked against the paper. What it extracts is set by a profile you can write for your own field, right in Settings. |
| **Structured summaries** | Six summary kinds (`structured_full`, `technical`, `narrative`, …) validated against a schema. You can edit what each kind covers in Settings, and every change is versioned. |
| **Reader and notes** | The article and its summary side by side, in a Markdown editor (Obsidian-compatible) with live preview and zoomable figures. Your edits are never overwritten. |
| **Parallel ingestion** | Papers run as parallel jobs, sized to your CPU, RAM and GPU, and resume after a restart. When a provider's quota runs out, its jobs pause and continue later. |
| **Library sync** | *Check for updates* finds new, changed and unfinished PDFs by content hash, so a renamed copy is not a new paper. |
| **Any model** | Gemini, OpenRouter, OpenAI, Anthropic, Mistral, Groq, DeepSeek, any OpenAI-compatible service, Ollama or a local server. You choose the model per task, with automatic fallbacks. |
| **Your files stay yours** | Your collection is a plain folder (`<paper>/<paper>.pdf`, `<paper>_<kind>.md`), ideally its own Git repo. Nothing personal is versioned here. |

## How it works

```mermaid
flowchart LR
    subgraph IN["📄 Your papers"]
        direction TB
        PDF["PDF folder<br/>or paper repository"]
        URL["Links<br/>arXiv · OpenReview · ACL"]
    end

    subgraph JOBS["⚙️ Ingestion jobs · parallel, resumable"]
        direction TB
        PARSE["Parse<br/>Docling: sections, tables, figures"]
        EMBED["Embed<br/>section-aware chunks + tables"]
        SUM["Summarize<br/>schema-validated summaries"]
        INV["Inventory<br/>benchmarks · attacks · defenses · metrics"]
        PARSE --> EMBED --> SUM --> INV
    end

    subgraph KB["🗂️ Knowledge base"]
        direction TB
        VEC[("Vector index<br/>Chroma")]
        BM25[("Keyword index<br/>BM25")]
        CAT[("Catalog<br/>SQLite")]
        MD["Markdown notes<br/>in your paper repository"]
    end

    subgraph USE["💬 Use it"]
        direction TB
        RET["Hybrid retrieval<br/>dense + BM25 · RRF"]
        ANS["Answers with [n] citations"]
        RET --> ANS
    end

    PDF --> PARSE
    URL --> PARSE
    EMBED --> VEC & BM25
    SUM --> MD
    JOBS -. stages, jobs .-> CAT
    VEC & BM25 --> RET
    INV -. complete lists .-> ANS
    USE --- UI["Web UI · CLI · REST API"]
```

The stages, data layout and retrieval are described in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

> **Made for any field.** ResearchOnIt was born from a literature review in computer science, on the security of agentic AI, and that is its default setup. Parsing, search, summaries, the reader and cited answers work for papers from any field. The inventory is the domain-specific part, and it is set by a **profile**: the default `agent-security` profile extracts benchmarks, attacks, defenses, metrics and baselines, and `ml-general` covers machine learning in general. For your own field, create a profile in **Settings → Inventory profiles** with your categories (materials, catalysts, cohorts, theories…). The whole app follows it: extraction, the Inventory page, "list all…" answers, filters and example questions. You can also adapt each summary kind's prompt in **Settings → Summary prompts**. See [Adapt the inventory to your field](docs/GUIDE.md#adapt-the-inventory-to-your-field).

## Quick start

```bash
git clone https://github.com/sarageoli/researchonit.git && cd researchonit
uv sync                       # Python >= 3.12 (https://docs.astral.sh/uv/)
cp .env.example .env          # set one API key, e.g. GEMINI_API_KEY (free tier) or OPENAI_API_KEY
ollama pull bge-m3            # local embeddings (or EMBED_PROVIDER=gemini / openai in .env)
uv run kb serve               # -> http://127.0.0.1:8000
```

Or with Docker: `cp .env.example .env && docker compose up -d --build`. See [Install with Docker](docs/CONFIGURATION.md#install-with-docker).

Then open **Add papers** and paste links or drop PDFs. To add a whole folder, put the PDFs in `bib/articles/` (or set a paper repository in **Settings**) and click **Library → Check for updates**.

### From the command line

```bash
uv run main.py --summarize                                   # parse, embed and summarize every new PDF
uv run kb ask --query "How do defenses against memory poisoning compare?"
uv run kb ask --pipeline agent                               # multi-step research chat
uv run kb jobs run all --action facets                       # rebuild the inventory
uv run kb db check --fix                                     # consistency check and safe repairs
```

To run everything offline with Ollama models, see the [fully local setup](docs/CONFIGURATION.md#fully-local-setup).

## Documentation

| Document | What's in it |
|---|---|
| [User guide](docs/GUIDE.md) | Adding papers, jobs, library sync, reader and notes, asking questions, the inventory and custom profiles, settings, removing papers, maintenance |
| [Configuration](docs/CONFIGURATION.md) | Install (uv, Docker), providers and local models, environment variables |
| [Models](docs/MODELS.md) | Which model per task and why, free-tier limits |
| [Architecture](docs/ARCHITECTURE.md) | Modules, output layout, ingestion stages, retrieval and RAG, project layout |
| [REST API](docs/API.md) | Endpoints, including an OpenAI-compatible chat endpoint |
| [Troubleshooting](docs/TROUBLESHOOTING.md) | Common errors and fixes |
| [Security](SECURITY.md) | Network exposure, tokens, how to report issues |

Tests: `uv run pytest` (no network or models needed).

## License

MIT, see [LICENSE](LICENSE).
