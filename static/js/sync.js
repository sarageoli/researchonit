/* Library sync (Library → "Check for updates"): every PDF in the library
   folder and the paper repository, compared with the catalog by content
   hash (GET /api/library/sync). Pick PDFs and queue parsing, summaries or
   both (POST /api/library/sync); progress shows on the Jobs page. */
(() => {
  const KB = window.KB;
  if (!KB) return;
  const { API, esc, toast } = KB;
  const STATUS = {
    new: ["New", "Not in the library yet"],
    modified: ["Changed", "Same name, different content than what was parsed"],
    pending: ["Unfinished", "Parsing or embedding did not finish"],
    trashed: ["In the trash", "Processing it again restores it"],
    processed: ["Up to date", "Parsed and embedded"],
    duplicate: ["Duplicate", "Same content as another PDF (the repository copy is listed first): skipped"],
    unavailable: ["Unavailable", "Cannot be read, e.g. a cloud-only file: download it first"],
  };
  // Changed PDFs are often just annotated copies: shown open, but not ticked.
  const PRESELECT = new Set(["new", "pending"]);
  const SKIP = new Set(["duplicate", "unavailable"]);
  const sync = { data: null, options: null, selected: new Set() };

  async function json(url, init) {
    const res = await fetch(url, init);
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.error || res.statusText);
    return data;
  }

  async function open() {
    KB.openDrawer("Library sync", `<div class="status-line"><span class="dots"><i></i><i></i><i></i></span>Scanning the PDF folders…</div>`);
    try {
      const [data, options] = await Promise.all([json(`${API}/api/library/sync`),
        sync.options ? sync.options : json(`${API}/api/ingest/options`)]);
      sync.data = data;
      sync.options = options;
      sync.selected = new Set(data.items.filter((i) => PRESELECT.has(i.status)).map((i) => i.path));
      render();
    } catch (err) {
      document.getElementById("drawer-body").innerHTML = `<p class="hint">Could not scan the library: ${esc(err.message)}</p>`;
    }
  }

  function row(item) {
    const selectable = !SKIP.has(item.status);
    const extra = [item.location === "shared" ? "repository" : "inbox", item.summaries.length ? `summaries: ${item.summaries.join(", ")}` : "",
      item.detail].filter(Boolean).join(" · ");
    return `<label class="sync-row${selectable ? "" : " muted"}">
      <input type="checkbox" data-sync-path="${esc(item.path)}" ${sync.selected.has(item.path) ? "checked" : ""} ${selectable ? "" : "disabled"} />
      <span class="sync-name" title="${esc(item.path)}">${esc(item.name)}</span>
      <span class="sync-note">${esc(extra)}</span></label>`;
  }

  function render() {
    const { data, options } = sync;
    const groups = Object.keys(STATUS).map((status) => {
      const items = data.items.filter((i) => i.status === status);
      if (!items.length) return "";
      const [label, hint] = STATUS[status];
      const open = PRESELECT.has(status) || ["modified", "trashed", "unavailable"].includes(status) ? "open" : "";
      return `<details class="sync-group" ${open}>
        <summary><b>${esc(label)}</b> <span class="count">${items.length}</span>
          <span class="sync-hint">${esc(hint)}</span>
          ${!SKIP.has(status) ? `<button type="button" class="mini" data-sync-all="${status}">Select all</button>` : ""}</summary>
        ${items.map(row).join("")}</details>`;
    }).join("");
    const missing = data.missing.length ? `<details class="sync-group" open><summary><b>PDF missing</b>
        <span class="count">${data.missing.length}</span><span class="sync-hint">In the library, but its PDF is not at the recorded path nor in the folders</span></summary>
        ${data.missing.map((m) => `<div class="sync-row muted"><span class="sync-name">${esc(m.doc_id)}</span>
          <span class="sync-note" title="${esc(m.source)}">${esc(m.source)}</span></div>`).join("")}</details>` : "";
    const kinds = (options.summary_kinds || []).map((k) =>
      `<option value="${esc(k)}" ${k === options.default_summary_kind ? "selected" : ""}>${esc(k.replace(/_/g, " "))}</option>`).join("");
    const models = `<option value="">Default (${esc(options.default_summary_model)})</option>` + (options.summary_models || [])
      .map((m) => `<option value="${esc(m.ref)}" ${m.available ? "" : "disabled"}>${esc(m.label)}${m.available ? "" : ` (${esc(m.reason)})`}</option>`).join("");
    const where = [`Inbox: <code>${esc(data.library_dir)}</code>`,
      data.shared_bib_dir ? `Paper repository: <code>${esc(data.shared_bib_dir)}</code>` : "Paper repository: not configured (Settings → Paper repository)"].join("<br>");
    document.getElementById("drawer-body").innerHTML = `<div class="sync">
      <p class="file-note">${where}</p>
      ${data.items.length ? groups : `<p class="hint">No PDFs found in these folders.</p>`}
      ${missing}
      <div class="sync-form">
        <label>Run <select id="sync-stages">
          <option value="both">Parse + summary</option><option value="parse">Parse only</option><option value="summarize">Summary only (parsed papers)</option></select></label>
        <label>Summary <select id="sync-kind">${kinds}</select></label>
        <label>Model <select id="sync-model">${models}</select></label>
        <div class="sync-actions"><button class="mini" id="sync-rescan">Scan again</button>
          <span class="spacer"></span>
          <button class="ink-btn small" id="sync-run">Process <span id="sync-count">${sync.selected.size}</span> selected</button></div>
      </div></div>`;
    toggleSummaryFields();
  }

  function toggleSummaryFields() {
    const stages = document.getElementById("sync-stages");
    if (!stages) return;
    const off = stages.value === "parse";
    ["sync-kind", "sync-model"].forEach((id) => { document.getElementById(id).disabled = off; });
  }

  async function run() {
    const button = document.getElementById("sync-run");
    if (!sync.selected.size) return toast("Select at least one PDF");
    button.disabled = true;
    const stages = document.getElementById("sync-stages").value;
    try {
      const data = await json(`${API}/api/library/sync`, {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ paths: [...sync.selected], stages,
          summary_kinds: stages === "parse" ? [] : [document.getElementById("sync-kind").value],
          summary_model: stages === "parse" ? "" : document.getElementById("sync-model").value }),
      });
      const skipped = data.skipped.length ? `, ${data.skipped.length} skipped (${data.skipped[0].reason})` : "";
      toast(`${data.jobs.length} job${data.jobs.length === 1 ? "" : "s"} queued${skipped}`);
      if (data.jobs.length) { KB.closeDrawer(); KB.openJobs?.(); }
    } catch (err) {
      toast(err.message);
    } finally {
      button.disabled = false;
    }
  }

  const body = document.getElementById("drawer-body");
  body.addEventListener("change", (e) => {
    if (!e.target.closest(".sync")) return;
    if (e.target.dataset.syncPath) {
      e.target.checked ? sync.selected.add(e.target.dataset.syncPath) : sync.selected.delete(e.target.dataset.syncPath);
      document.getElementById("sync-count").textContent = sync.selected.size;
    } else if (e.target.id === "sync-stages") toggleSummaryFields();
  });
  body.addEventListener("click", (e) => {
    if (!e.target.closest(".sync")) return;
    const all = e.target.closest("[data-sync-all]");
    if (all) {
      e.preventDefault();
      sync.data.items.filter((i) => i.status === all.dataset.syncAll).forEach((i) => sync.selected.add(i.path));
      render();
    } else if (e.target.id === "sync-rescan") open();
    else if (e.target.closest("#sync-run")) run();
  });

  KB.openSync = open;
  document.getElementById("lib-sync")?.addEventListener("click", open);
})();
