# Security

## Reporting a vulnerability

Please do not open a public issue. Use GitHub's private vulnerability reporting ("Report a vulnerability" in the Security tab of the repository), with the steps to reproduce and the version or commit.

## How the app is meant to run

- **Local by default.** The server listens on `127.0.0.1` only. To reach it from other devices, set `WEB_UI_HOST` **and** `WEB_UI_TOKEN`: every `/api` request then needs the token. Put it behind HTTPS (a reverse proxy) when it leaves your network.
- **API keys** are read from `.env` or the environment only. They are never returned by the API: the Settings panel shows only whether a provider is configured. `.env` is git-ignored; only `.env.example`, without values, is versioned.
- **Paper text is untrusted.** Summaries and answers are generated from PDFs you add: the system prompts tell the model to treat the paper as data and ignore instructions in it, structured summaries are validated against a schema, and rendered Markdown is sanitised in the browser. Edited summary prompts cannot remove these parts.
- **Ingestion by URL** refuses private and loopback addresses unless `INGEST_ALLOW_PRIVATE_URLS=true`; uploads are limited by `WEB_UI_MAX_UPLOAD_MB`.
- **File access** for notes and images is confined to the paper's folder in the paper repository (paths that escape it are refused).
- **Free model tiers** may log prompts (for example some OpenRouter `:free` endpoints): do not send confidential papers to them. See `docs/MODELS.md`.
