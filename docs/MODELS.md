# Model selection (October 2026)

These choices come from published specs, limits and benchmarks, not from a local benchmark. Model ids change often, so check them in Google AI Studio and on openrouter.ai/models before long runs.

## Per task

| Task | Needs | Primary | Fallbacks | Why |
|---|---|---|---|---|
| Embeddings (chunks, summaries, queries) | stable vector space, no quota, fast re-index | local `bge-m3` (Ollama, 2,048-token context, 0.66 GB VRAM) | `gemini-embedding-2` (`EMBED_PROVIDER=gemini`) | OpenRouter has **no** embedding models. Gemini's free-tier token limit made a full re-index take 1–2 h, while local bge-m3 takes about 25–30 min, is multilingual, and keeps everything private. Gemini embedding-2 (8,192-token input, `task:`/`title:` prompt format) is supported as the alternative. |
| Paper summaries (`full_context`) | ~15–50k-token input, strict nested JSON, numeric faithfulness | `gemini:gemini-3.8-flash`, reasoning `medium` | `gemini:gemini-3.5-flash-lite` → `openrouter:nvidia/nemotron-3-super-120b-a12b:free` | 1M-token context, native structured output (`json_schema`), the strongest Flash model (82% on AA long-context reasoning). Nemotron 3 Super is the only strong free OpenRouter model that also supports structured outputs (262k context). |
| RAG answers (chain) | faithful use of ~8 excerpts, citations, low latency, many calls/day | `gemini:gemini-3.8-flash`, reasoning `low` | `gemini:gemini-3.5-flash-lite` → Nemotron 3 Super | Grounded answering needs instruction following more than deep thinking, so `low` keeps latency down. Flash-Lite has the most headroom when quota is short. |
| RAG agent (tool calls) | reliable function calling over several steps | same as chain (`MODEL_LLM`) | – | Gemini 3.8 Flash is positioned for agentic workflows and supports function calling. `with_fallbacks` is not used for agents. |
| Figure descriptions (`--describe-figures`) | image input, short output | `gemini:gemini-3.5-flash-lite` | – | Multimodal, and the simple task doesn't warrant spending 3.8 Flash quota. |
| Offline / no quota | runs on a 4 GB GPU | `ollama:qwen3:8b`, `bge-m3` | `ollama:phi4-mini`, any `local:` model | `RAG_LLM_BACKEND=ollama`, `EMBED_PROVIDER=ollama`. Summaries switch to `map_reduce` by themselves when a paper exceeds the window (`OLLAMA_NUM_CTX`, default 8,192) |

## Choosing a model (catalog)

`scripts/model_catalog.py` is the single source of truth for which models are offered for each task. The web UI's model menu, `--list-models` and the CLI aliases all come from it. Model ids were checked on 7 Oct 2026 against the Gemini model list (3.8 Flash is the newest stable Flash; 3.1 Pro is in preview) and OpenRouter's live `/api/v1/models` catalog.

| Alias | Model | Answer | Explore (tools) | Summary (JSON schema) | Vision | When to pick it |
|---|---|:-:|:-:|:-:|:-:|---|
| `flash` | `gemini:gemini-3.8-flash` | **default** | **default** | **default** | ✓ | Best all-round choice: 1M context (whole papers fit), native structured output and function calling |
| `flash-lite` | `gemini:gemini-3.5-flash-lite` | ✓ | ✓ | ✓ | **default** | Most free-tier headroom; use it when 3.8 Flash is rate-limited, or for quick lookups |
| `pro` | `gemini:gemini-3.1-pro-preview` | ✓ | ✓ | ✓ | – | Hard comparative or methodological questions across several papers; preview quota is tight |
| `nemotron` | `openrouter:nvidia/nemotron-3-super-120b-a12b:free` | ✓ | ✓ | ✓ | – | A non-Google second opinion; the strongest free model with tools and structured output (262k context, 50 req/day) |
| `nemotron-ultra` | `openrouter:nvidia/nemotron-3-ultra-550b-a55b:free` | ✓ | – | – | – | Strong reasoning, but no `response_format`, so it is not offered for summaries or the agent |

- **Web UI:** the menu next to **Answer / Explore** lists the models for that mode. Entries without an API key, or no longer listed by OpenRouter, are disabled with the reason. The choice is saved with the conversation. Each answer shows which model replied, and marks a **fallback** when `RAG_FALLBACK_MODELS` had to take over.
- **CLI:** `uv run scripts/rag.py --list-models`, `--model pro`; `pdf_parser.py` / `embedding_stage.py --list-models`, `--summary-model nemotron`. Refs outside the catalog still work, with a warning, except `ollama:`, `local:` and `openai:` refs, which pass through silently.
- **Discovered models:** local and OpenAI models are not curated but discovered (`model_catalog.discover`, cached for a minute): Ollama's chat models with their reported capabilities (`tools` → Explore, `vision` → figures) and context length (capped by `OLLAMA_NUM_CTX`), the models of `LOCAL_LLM_BASE_URL` (context `LOCAL_LLM_CONTEXT`, tool calling only with `LOCAL_LLM_TOOLS=true`) and, with `OPENAI_API_KEY`, OpenAI's chat models (`OPENAI_CONTEXT`, default 128k). They appear in the UI menus and in `--list-models`.
- **Defaults** still come from `.env` (`MODEL_LLM`, `SUMMARIZATION_MODEL_NAME`, `SUMMARY_VISION_MODEL`). A `MODEL_LLM` outside the catalog (e.g. a local Ollama model) appears in the UI menu as the default.

## Free OpenRouter models considered

| Model | Context | Tools | Structured output | Verdict |
|---|---|---|---|---|
| `nvidia/nemotron-3-super-120b-a12b:free` | 262k | ✓ | ✓ | **Fallback** for summaries and RAG |
| `nvidia/nemotron-3-ultra-550b-a55b:free` | 1M | ✓ | ✗ | Strong reasoning but no `response_format`, so JSON relies on prompting (it was the model behind the old narrative summaries) |
| `google/gemma-4-31b-it:free`, `gemma-4-26b-a4b-it:free` | 262k | ✓ | JSON mode only | Weaker than Gemini Flash; no reason to prefer it over the Gemini API |
| `thinkingmachines/inkling:free`, `dots-studio/dots-3-note-preview:free`, `apodex/apodex-1.1-mini:free` | 262k–1M | ✓ | mixed | Recent and little benchmarked; not chosen without evidence |
| `nvidia/nemotron-3.5-lightning:free`, `liquid/lfm-2.5-2.6b:free`, `poolside/*`, `cohere/north-mini-code:free` | – | – | – | Small or code-oriented models, not suited to scientific summarization |

## Closed-source and other cloud providers

Every provider is an entry in `scripts/providers.PROVIDERS`; the answering, summary and inventory code only sees `provider:model` refs, so adding a provider needs no change to application logic.

| Provider | Ref prefix | Settings | Notes |
|---|---|---|---|
| OpenAI | `openai:` | `OPENAI_API_KEY`, `OPENAI_BASE_URL`, `OPENAI_CONTEXT` | Chat models listed live from `/models` |
| Anthropic | `anthropic:` | `ANTHROPIC_API_KEY`, `ANTHROPIC_CONTEXT` | Through Anthropic's OpenAI-compatible endpoint; `response_format` may be ignored there, so summaries rely on the JSON prompt plus the repair attempt |
| Mistral | `mistral:` | `MISTRAL_API_KEY` | |
| Groq | `groq:` | `GROQ_API_KEY` | Fast, low per-minute limits |
| DeepSeek | `deepseek:` | `DEEPSEEK_API_KEY` | |
| Any OpenAI-compatible service | `<name>:` | `CUSTOM_PROVIDERS=<name>`, `<NAME>_BASE_URL`, `<NAME>_API_KEY`, `<NAME>_CONTEXT` | e.g. Together, Fireworks, Azure OpenAI gateways |

Configured providers have their models listed in the web UI menus and `--list-models` (discovered from `GET /models`, refreshed every minute in the background). Each provider gets its own `llm:<provider>` pool in the job scheduler, the same retry / `Retry-After` / fallback handling and the same timeouts (`RAG_REQUEST_TIMEOUT`, `SUMMARY_REQUEST_TIMEOUT`). Keys are read only from the environment / `.env` and are never logged or returned by the API.

Models per operation: `MODEL_LLM` (answers), `SUMMARIZATION_MODEL_NAME` (summaries), `FACETS_MODEL` (inventory extraction), `SUMMARY_VISION_MODEL` (figures), each with its own fallback list; in the UI, per request (chat menu, Add papers, Library sync, reader → Files → Regenerate).

## Limits that matter

- **Checked 27 Nov 2026**: `nvidia/nemotron-3-super-120b-a12b:free` is still listed on OpenRouter at price 0 and rate-limited; its free endpoint **logs prompts and outputs** to improve the provider's models, so do not send confidential documents through it. The Gemini free tier still exists with per-project limits (requests/minute, tokens/minute, requests/day, reset at midnight Pacific; preview models are stricter); the exact per-model numbers are only on the AI Studio rate-limit page, so they are not repeated here. The app checks at runtime whether OpenRouter still lists each curated free model and disables the ones it no longer lists.
- **OpenRouter `:free`**: 20 requests/minute; 50 requests/day, or 1,000/day after buying ≥ $10 of credits. That is not enough for 93 summaries plus RAG use on its own, which is why it is only a fallback.
- **Gemini free tier**: per-model limits are shown in AI Studio (Rate limits page). Free-tier content may be used by Google to improve its products. That's acceptable for published papers, but use a billed key for private documents. A Google AI Pro / One subscription does not raise API limits.
- **GitHub Models** (the API behind the Copilot model catalog) was retired on 30 July 2026 and is not an option.

Sources: [Gemini models](https://ai.google.dev/gemini-api/docs/models), [Gemini pricing / free tier](https://ai.google.dev/gemini-api/docs/pricing), [Gemini embeddings](https://ai.google.dev/gemini-api/docs/embeddings), [Gemini OpenAI compatibility](https://ai.google.dev/gemini-api/docs/openai), [OpenRouter limits](https://openrouter.ai/docs/api/reference/limits), OpenRouter `/api/v1/models` catalog (6 Oct 2026), [Gemini 3.8 Flash vs Nemotron 3 Super (LLM Stats)](https://llm-stats.com/models/compare/gemini-3.8-flash-vs-nemotron-3-super-120b-a12b), [GitHub Models retirement notice](https://docs.github.com/en/github-models/use-github-models/prototyping-with-ai-models).
