/* Library (#/library): every paper as a table, filtered, sorted and paged on
   the server (/api/papers). Select papers to ask about them together, queue
   jobs on them (summaries, inventory, re-parse), export or remove them. */
(() => {
  const KB = window.KB;
  if (!KB) return;
  const { API, esc, toast } = KB;
  const $ = (id) => document.getElementById(id);
  const main = $("main"), view = $("library-page"), rowsEl = $("lib-rows");
  const PAGE = 50;
  const KIND_LABEL = { narrative: "Narrative", structured_full: "Structured", technical: "Technical",
    brief: "Brief", bullet_points: "Bullets", layman: "Plain" };
  const NOTES_LABEL = { edited: "Your note", generated: "Draft" };

  const store = {
    get(key) { try { return JSON.parse(localStorage.getItem(key)); } catch { return null; } },
    set(key, value) { try { localStorage.setItem(key, JSON.stringify(value)); } catch {} },
  };
  const lib = {
    filters: { match: "", inventory: "", year_min: "", year_max: "", notes: "", summary_kind: "",
      sort: "title", order: "asc", ...(store.get("kb-lib-sort") || {}) },
    offset: 0, data: null, selected: new Map(), timer: 0, request: 0,
  };

  /* ---------- loading ---------- */
  function query(extra = {}) {
    const params = { ...lib.filters, offset: lib.offset, limit: PAGE, ...extra };
    return new URLSearchParams(Object.entries(params).filter(([, v]) => v !== "" && v !== null && v !== undefined));
  }
  async function load() {
    const ticket = ++lib.request;
    try {
      const res = await fetch(`${API}/api/papers?${query()}`);
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || res.statusText);
      if (ticket !== lib.request) return;
      // Coming back to the Library: if nothing changed, keep the rows as they are (no re-render).
      const text = JSON.stringify(data);
      if (text === lib.text && rowsEl.childElementCount) return;
      lib.text = text;
      lib.data = data;
      render();
    } catch (err) {
      rowsEl.innerHTML = `<p class="hint lib-empty">Could not load the library: ${esc(err.message)}</p>`;
    }
  }
  const reload = (resetPage = true) => { if (resetPage) lib.offset = 0; load(); };

  /* ---------- rendering ---------- */
  function render() {
    const { data } = lib;
    const counts = data.notes_counts || {};
    $("lib-meta").textContent = `${data.library_size} papers, ${counts.edited || 0} with your notes.`;
    $("lib-notes-edited").textContent = counts.edited || 0;
    $("lib-notes-todo").textContent = (counts.generated || 0) + (counts.none || 0);
    const kinds = $("lib-kind");
    const current = lib.filters.summary_kind;
    kinds.innerHTML = `<option value="">Any summary</option>` + (data.summary_kinds || [])
      .map((k) => `<option value="${esc(k)}" ${k === current ? "selected" : ""}>${esc(KIND_LABEL[k] || k)}</option>`).join("");
    document.querySelectorAll("[data-lib-notes]").forEach((b) =>
      b.setAttribute("aria-pressed", String(b.dataset.libNotes === lib.filters.notes)));
    document.querySelectorAll("[data-lib-sort]").forEach((b) => {
      const on = b.dataset.libSort === lib.filters.sort;
      b.setAttribute("aria-sort", on ? (lib.filters.order === "asc" ? "ascending" : "descending") : "none");
    });

    rowsEl.innerHTML = data.papers.map((p) => {
      const checked = lib.selected.has(p.doc_id);
      const kindsHtml = (p.summary_kinds || []).filter(Boolean).sort()
        .map((k) => `<span class="kind">${esc(KIND_LABEL[k] || k)}</span>`).join("");
      return `<div class="lib-row ${checked ? "selected" : ""}" role="row" data-doc="${esc(p.doc_id)}">
        <label class="lib-check" role="cell"><input type="checkbox" ${checked ? "checked" : ""} aria-label="Select ${esc(p.title)}" /></label>
        <a class="lib-title" role="cell" href="#/paper/${encodeURIComponent(p.doc_id)}">
          <span class="t">${esc(p.title)}</span>
          <span class="a">${esc(p.authors || p.doc_id)}</span>
        </a>
        <span class="lib-year" role="cell">${esc(p.year || "")}</span>
        <span class="lib-kinds" role="cell">${kindsHtml || '<span class="none">None</span>'}</span>
        <span class="lib-notes ${p.notes || ""}" role="cell">${NOTES_LABEL[p.notes] || ""}</span>
      </div>`;
    }).join("") || `<p class="hint lib-empty">${data.library_size ? "No paper matches these filters." : "The library is empty. Add papers to start."}</p>`;

    const from = data.total ? lib.offset + 1 : 0, to = Math.min(lib.offset + PAGE, data.total);
    $("lib-range").textContent = data.total === data.library_size ? `${from}–${to} of ${data.total}`
      : `${from}–${to} of ${data.total} matching`;
    $("lib-prev").disabled = lib.offset === 0;
    $("lib-next").disabled = lib.offset + PAGE >= data.total;
    $("lib-all").checked = data.papers.length > 0 && data.papers.every((p) => lib.selected.has(p.doc_id));
    $("lib-select-matching").hidden = !(data.total > data.papers.length && data.papers.every((p) => lib.selected.has(p.doc_id))
      && lib.selected.size < data.total);
    $("lib-select-matching").textContent = `Select all ${data.total}`;
    renderSelection();
  }

  function renderSelection() {
    const n = lib.selected.size;
    $("lib-bar").hidden = !n;
    $("lib-bar-count").textContent = `${n} selected`;
  }

  /* ---------- filters ---------- */
  const debounce = (fn) => { clearTimeout(lib.timer); lib.timer = setTimeout(fn, 250); };
  [["lib-match", "match"], ["lib-inventory", "inventory"], ["lib-year-min", "year_min"], ["lib-year-max", "year_max"]]
    .forEach(([id, key]) => $(id).addEventListener("input", (e) => { lib.filters[key] = e.target.value.trim(); debounce(reload); }));
  $("lib-kind").onchange = (e) => { lib.filters.summary_kind = e.target.value; reload(); };
  document.querySelectorAll("[data-lib-notes]").forEach((b) => b.addEventListener("click", () => {
    lib.filters.notes = b.dataset.libNotes;
    reload();
  }));
  document.querySelectorAll("[data-lib-sort]").forEach((b) => b.addEventListener("click", () => {
    const key = b.dataset.libSort;
    lib.filters.order = lib.filters.sort === key && lib.filters.order === "asc" ? "desc" : (key === "year" && lib.filters.sort !== key ? "desc" : "asc");
    lib.filters.sort = key;
    store.set("kb-lib-sort", { sort: lib.filters.sort, order: lib.filters.order });
    reload();
  }));
  $("lib-prev").onclick = () => { lib.offset = Math.max(0, lib.offset - PAGE); load(); $("lib-scroll").scrollTop = 0; };
  $("lib-next").onclick = () => { lib.offset += PAGE; load(); $("lib-scroll").scrollTop = 0; };

  /* ---------- selection ---------- */
  rowsEl.addEventListener("change", (e) => {
    const row = e.target.closest("[data-doc]");
    if (!row) return;
    const paper = lib.data.papers.find((p) => p.doc_id === row.dataset.doc);
    e.target.checked ? lib.selected.set(paper.doc_id, paper) : lib.selected.delete(paper.doc_id);
    row.classList.toggle("selected", e.target.checked);
    $("lib-all").checked = lib.data.papers.every((p) => lib.selected.has(p.doc_id));
    render();
  });
  rowsEl.addEventListener("click", (e) => {
    const link = e.target.closest(".lib-title");
    if (!link || e.ctrlKey || e.metaKey) return;
    e.preventDefault();
    KB.openPaper(link.closest("[data-doc]").dataset.doc, link.querySelector(".t"));
  });
  $("lib-all").onchange = (e) => {
    lib.data.papers.forEach((p) => (e.target.checked ? lib.selected.set(p.doc_id, p) : lib.selected.delete(p.doc_id)));
    render();
  };
  $("lib-select-matching").onclick = async () => {
    const data = await (await fetch(`${API}/api/papers?${query({ offset: 0, limit: 100000 })}`)).json();
    (data.papers || []).forEach((p) => lib.selected.set(p.doc_id, p));
    render();
  };
  $("lib-clear").onclick = () => { lib.selected.clear(); render(); };

  /* ---------- batch actions ---------- */
  const ids = () => [...lib.selected.keys()];
  async function queue(options, label) {
    try {
      const res = await fetch(`${API}/api/jobs`, { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ doc_ids: ids(), options }) });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || res.statusText);
      toast(`${label}: ${data.jobs.length} job${data.jobs.length > 1 ? "s" : ""} queued. Follow them in Jobs.`);
      lib.selected.clear();
      render();
    } catch (err) { toast(`Could not queue: ${err.message}`); }
  }
  $("lib-ask").onclick = () => {
    const papers = [...lib.selected.values()];
    const scope = papers.length === 1 ? papers[0]
      : { doc_ids: papers.map((p) => p.doc_id), title: `${papers.length} selected papers` };
    Promise.resolve(KB.go("/")).then(() => {  // a new conversation clears the scope first
      KB.setScope(scope);
      KB.focusInput();
      toast(papers.length === 1 ? "Questions now target this paper" : `Questions now target these ${papers.length} papers`);
    });
  };
  $("lib-summarize").onclick = () => {
    const menu = $("lib-kind-menu");
    menu.hidden = !menu.hidden;
    if (!menu.hidden) menu.querySelector("button")?.focus();
  };
  $("lib-kind-menu").addEventListener("click", (e) => {
    const btn = e.target.closest("[data-kind]");
    if (!btn) return;
    $("lib-kind-menu").hidden = true;
    queue({ actions: ["summarize"], summary_kinds: [btn.dataset.kind] }, `${btn.textContent} summaries`);
  });
  $("lib-facets").onclick = () => queue({ actions: ["facets"] }, "Inventory re-extraction");
  $("lib-reparse").onclick = () => {
    if (confirm(`Parse ${lib.selected.size} paper(s) again with Docling and re-embed them? Their summaries and notes are kept.`)) {
      queue({ actions: ["parse"], facets: false }, "Re-parse");
    }
  };
  $("lib-export").onchange = (e) => {
    const format = e.target.value;
    e.target.value = "";
    if (format) window.location.href = `${API}/api/papers/export?format=${format}&doc_ids=${encodeURIComponent(ids().join(","))}`;
  };
  $("lib-remove").onclick = async () => {
    const n = lib.selected.size;
    if (n === 1) {
      if (await KB.removePaper(ids()[0])) { lib.selected.clear(); reload(false); }
      return;
    }
    if (!confirm(`Move ${n} papers to the trash? They disappear from search at once; you can restore them from the Trash.`)) return;
    try {
      const res = await fetch(`${API}/api/papers/batch-delete`, { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ doc_ids: ids() }) });
      const data = await res.json();
      const moved = (data.papers || []).map((p) => p.doc_id);
      const failed = Object.keys(data.errors || {});
      toast(`Moved ${moved.length} paper${moved.length === 1 ? "" : "s"} to the trash${failed.length ? `; ${failed.length} could not be moved` : ""}`);
      lib.selected.clear();
      await KB.reloadPapers?.();
      reload(false);
    } catch (err) { toast(`Could not remove: ${err.message}`); }
  };

  /* ---------- page ---------- */
  async function loadKinds() {
    const menu = $("lib-kind-menu");
    if (menu.childElementCount) return;
    try {
      const data = await (await fetch(`${API}/api/ingest/options`)).json();
      menu.innerHTML = (data.summary_kinds || []).map((k) =>
        `<button type="button" role="menuitem" data-kind="${esc(k)}">${esc(KIND_LABEL[k] || k)}</button>`).join("");
    } catch {}
  }
  function openLibrary() {
    loadKinds();
    main.classList.add("library-open");
    view.hidden = false;
    document.title = "Library · ResearchOnIt";
    for (const [id, key] of [["lib-match", "match"], ["lib-inventory", "inventory"], ["lib-year-min", "year_min"], ["lib-year-max", "year_max"]]) {
      $(id).value = lib.filters[key];
    }
    return load();  // the page change waits briefly for it (router.js)
  }
  function closeLibrary() {
    main.classList.remove("library-open");
    view.hidden = true;
    $("lib-kind-menu").hidden = true;
    document.title = "ResearchOnIt";
    return true;
  }
  $("open-library").onclick = () => { document.getElementById("app").classList.remove("nav-open"); KB.openLibrary(); };
  view.querySelector("[data-open-nav]").onclick = () => document.getElementById("app").classList.add("nav-open");
  $("lib-add").onclick = () => KB.openIngest();
  $("lib-trash").onclick = () => KB.openTrash();
  KB.router.register("library", { key: () => "library", enter: openLibrary, leave: closeLibrary });
  KB.refreshLibrary = () => { if (!view.hidden) load(); };
})();
