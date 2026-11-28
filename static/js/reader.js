/* Paper reader: full article (left) + summary editor saved in the paper repository (right). */
(() => {
  const KB = window.KB;
  if (!KB) return;
  const { API, esc, toast } = KB;
  const $ = (id) => document.getElementById(id);
  const main = $("main"), editor = $("editor"), preview = $("preview"), articleEl = $("article-md");
  const articleScroll = $("article-scroll"), quoteBtn = $("quote-btn"), body = $("reader-body");

  const store = {
    get(key) { try { return JSON.parse(localStorage.getItem(key)); } catch { return null; } },
    set(key, value) { try { localStorage.setItem(key, JSON.stringify(value)); } catch {} },
    del(key) { try { localStorage.removeItem(key); } catch {} },
  };
  const KIND_LABEL = { narrative: "Narrative", structured_full: "Structured", technical: "Technical",
    brief: "Brief", bullet_points: "Bullet points", layman: "Plain language" };

  const r = {
    doc: null, article: null, kind: "narrative", note: null,
    dirty: false, mode: "edit", view: store.get("kb-reader-view") || "split", draftTimer: 0, saving: false,
    previewTimer: 0, anchors: null,
  };
  const showsPreview = () => r.mode !== "edit";
  const editScroll = editor.closest(".pane-scroll");
  const draftKey = () => `kb-draft:${r.doc}:${r.kind}`;
  const sharedBase = () => `${API}/api/papers/${encodeURIComponent(r.doc)}/shared/`;

  /* ---------- prefetching ----------
     Pointing at a link to a paper (Library row, inventory, chat source)
     starts loading its article and summary, so a click usually finds them
     already here. A prefetched answer is used once, within PREFETCH_TTL. */
  const PREFETCH_TTL = 30000;
  const prefetched = new Map();  // url -> {at, promise of {ok, data}}
  const getJSON = (url) => fetch(url).then(async (res) => ({ ok: res.ok, data: await res.json() }));
  function fetchOnce(url) {
    const hit = prefetched.get(url);
    prefetched.delete(url);
    return hit && Date.now() - hit.at < PREFETCH_TTL ? hit.promise : getJSON(url);
  }
  const articleUrl = (doc) => `${API}/api/papers/${encodeURIComponent(doc)}/article`;
  const noteUrl = (doc, kind) => `${API}/api/papers/${encodeURIComponent(doc)}/notes?kind=${encodeURIComponent(kind)}`;
  const artifactsUrl = (doc) => `${API}/api/papers/${encodeURIComponent(doc)}/artifacts`;
  function prefetch(doc) {
    if (!doc || doc === r.doc) return;
    const kind = store.get(`kb-kind:${doc}`) || "narrative";
    const urls = [noteUrl(doc, kind), artifactsUrl(doc)];
    if (!rendered.has(doc)) urls.push(articleUrl(doc));  // a recently read paper keeps its article
    for (const url of urls) {
      if (prefetched.has(url)) continue;
      const promise = getJSON(url);
      promise.catch(() => prefetched.delete(url));
      prefetched.set(url, { at: Date.now(), promise });
    }
    if (prefetched.size > 30) prefetched.delete(prefetched.keys().next().value);
  }
  const paperOf = (el) => {
    const link = el.closest?.("[data-open-paper], a[href^='#/paper/']");
    if (!link) return null;
    if (link.dataset.openPaper) return link.dataset.openPaper;
    try { return decodeURIComponent(link.getAttribute("href").slice("#/paper/".length).split("?")[0]); } catch { return null; }
  };
  let hoverTimer = 0;
  document.addEventListener("pointerover", (e) => {
    clearTimeout(hoverTimer);
    const doc = paperOf(e.target);
    if (doc) hoverTimer = setTimeout(() => prefetch(doc), 60);  // skip links merely swept over
  });
  document.addEventListener("pointerdown", (e) => prefetch(paperOf(e.target)), true);
  document.addEventListener("focusin", (e) => prefetch(paperOf(e.target)));
  KB.prefetchPaper = prefetch;

  // Recently read papers keep their rendered article, so going back to one is instant.
  const rendered = new Map();  // doc -> {article, html}
  function remember(doc, article, html) {
    rendered.delete(doc);
    rendered.set(doc, { article, html });
    if (rendered.size > 6) rendered.delete(rendered.keys().next().value);
  }

  /* ---------- open / close ---------- */
  function confirmDiscard() {
    return !r.dirty || confirm("You have unsaved changes in this summary. They are kept as a local draft. Leave anyway?");
  }

  /* Opened by the router (#/paper/<doc>?kind=&view=). The DOM switch happens
     synchronously so the page transition captures it; content loads after.
     Re-opening the paper that is already loaded only shows it again. */
  function openReader(docId, { kind = "", view = "" } = {}) {
    const reuse = r.doc === docId && r.article;
    main.classList.add("reading");
    $("reader").hidden = false;
    setView(view || r.view, false);
    renderBackLabel();
    const paper = KB.findPaper(docId) || { title: r.article?.title || docId };
    $("reader-title").textContent = reuse ? r.article.title : paper.title;
    document.title = `${$("reader-title").textContent} · ResearchOnIt`;
    if (reuse) {
      if (kind && kind !== r.kind) loadNote(kind);
      restoreScroll();
      return;
    }
    r.doc = docId; r.dirty = false; r.article = null; r.artifacts = {}; r.note = null;
    $("reader-meta").textContent = [paper.year, paper.authors].filter(Boolean).join(" · ");
    const cached = KB.findPaper(docId) ? rendered.get(docId) : null;  // not for a paper removed meanwhile
    if (cached) showArticle(cached.article, cached.html);
    else articleEl.innerHTML = `<div class="status-line"><span class="dots"><i></i><i></i><i></i></span>Loading article…</div>`;
    editor.value = ""; setStatus("Loading…");
    return Promise.all([cached ? null : loadArticle(), loadNote(kind || null), loadArtifacts(docId)]).then(restoreScroll);
  }

  // Scroll positions per paper, so coming back lands where you were.
  const scrollKey = () => `kb-reader-scroll:${r.doc}`;
  function saveScroll() {
    if (!r.doc) return;
    try {
      sessionStorage.setItem(scrollKey(), JSON.stringify({
        article: articleScroll.scrollTop, editor: editor.scrollTop, preview: editScroll.scrollTop }));
    } catch {}
  }
  function restoreScroll() {
    let saved = null;
    try { saved = JSON.parse(sessionStorage.getItem(scrollKey())); } catch {}
    if (!saved) return;
    requestAnimationFrame(() => {
      articleScroll.scrollTop = saved.article || 0;
      editor.scrollTop = saved.editor || 0;
      editScroll.scrollTop = saved.preview || 0;
    });
  }
  function renderBackLabel() {
    const label = KB.router?.backLabel() || "Conversation";
    $("reader-back-label").textContent = label;
    $("reader-back").title = `Back to ${label.toLowerCase()}`;
    $("reader-back").setAttribute("aria-label", $("reader-back").title);
  }

  // Figures/tables by id, for "[figure-4]" references in summaries.
  async function loadArtifacts(docId) {
    try {
      const { data } = await fetchOnce(artifactsUrl(docId));
      if (r.doc !== docId) return;
      r.artifacts = data.artifacts || {};
      if (showsPreview()) renderPreview();
    } catch { r.artifacts = {}; }
  }

  /** Leaving the reader (router). False keeps it open (unsaved changes kept). */
  function closeReader() {
    if (!confirmDiscard()) return false;
    saveScroll();
    if (r.dirty) { r.dirty = false; r.article = null; }  // discarded edits: reload next time
    main.classList.remove("reading");
    $("reader").hidden = true;
    quoteBtn.hidden = true;
    document.title = "ResearchOnIt";
    return true;
  }

  /* ---------- article ---------- */
  async function loadArticle() {
    const doc = r.doc;
    try {
      const res = await fetchOnce(articleUrl(doc));
      const data = res.data;
      if (doc !== r.doc) return;  // another paper was opened meanwhile
      if (data.removed) {  // a citation or bookmark to a paper in the trash
        $("reader-title").textContent = doc;
        articleEl.innerHTML = `<div class="removed-note"><p>This paper was removed from the library. It is in the Trash.</p>
          <button class="ink-btn small" id="reader-restore">Restore it</button></div>`;
        $("reader-restore").onclick = async () => { await KB.restorePaper(doc); loadArticle(); };
        $("toc-list").innerHTML = "";
        return;
      }
      if (!res.ok) throw new Error(data.error || "Article not available");
      const html = KB.renderMarkdown(data.markdown, { cites: false });
      remember(doc, data, html);
      showArticle(data, html);
    } catch (err) {
      articleEl.innerHTML = `<p class="hint">${esc(err.message)}</p>`;
      $("toc-list").innerHTML = "";
    }
  }

  function showArticle(data, html) {
    r.article = data;
    $("reader-title").textContent = data.title;
    $("reader-meta").textContent = [data.year, data.authors].filter(Boolean).join(" · ");
    const pdf = $("reader-pdf");
    pdf.hidden = !data.has_pdf;
    pdf.href = `${API}/api/papers/${encodeURIComponent(r.doc)}/pdf`;
    articleEl.innerHTML = html;
    articleScroll.scrollTop = 0;
    buildToc();
  }

  function buildToc() {
    const headings = [...articleEl.querySelectorAll("h1, h2, h3, h4")];
    $("toc-list").innerHTML = headings.map((h, i) =>
      `<a href="#" data-h="${i}" class="l${h.tagName[1]}">${esc(h.textContent)}</a>`).join("") || `<p class="hint">No headings.</p>`;
    $("toc-list").onclick = (e) => {
      const a = e.target.closest("[data-h]"); if (!a) return;
      e.preventDefault();
      headings[Number(a.dataset.h)]?.scrollIntoView({ block: "start" });
      $("toc").open = false;
    };
  }

  /* ---------- note (summary) ---------- */
  async function loadNote(kind) {
    const doc = r.doc;
    const wanted = kind || store.get(`kb-kind:${doc}`) || "narrative";
    try {
      let { data } = await fetchOnce(noteUrl(doc, wanted));
      if (data.error) throw new Error(data.error);
      if (!kind && data.source === "empty" && data.kinds?.length && !data.kinds.includes(wanted)) {
        data = await (await fetch(`${API}/api/papers/${encodeURIComponent(r.doc)}/notes?kind=${encodeURIComponent(data.kinds[0])}`)).json();
      }
      if (doc !== r.doc) return;  // another paper was opened meanwhile
      applyNote(data);
    } catch (err) {
      if (doc === r.doc) setStatus(err.message || "Could not load the summary");
    }
  }

  function applyNote(data) {
    r.note = data; r.kind = data.kind; r.dirty = false;
    store.set(`kb-kind:${r.doc}`, r.kind);
    KB.router?.replace("paper", { doc: r.doc, kind: r.kind });
    editor.value = data.content || "";
    editor.readOnly = !data.writable;
    $("toolbar").classList.toggle("disabled", !data.writable);
    $("save-btn").disabled = !data.writable;
    renderKinds();
    renderSharedChip();
    renderNoteFile();
    if (document.querySelector("#app.drawer-open #drawer-body .files")) showFiles();  // keep commands in sync with the tab
    if (!data.writable) setStatus("Read-only: set the paper repository in Settings to edit");
    else if (data.source === "shared") setStatus("In the paper repository", "saved");
    else if (data.source === "generated") setStatus("Generated summary, not in the paper repository yet");
    else setStatus("Empty: start writing");
    offerDraft();
    editor.scrollTop = 0;
    if (showsPreview()) renderPreview();
  }

  function renderKinds() {
    const kinds = r.note?.kinds?.length ? r.note.kinds : [r.kind];
    $("kind-tabs").innerHTML = kinds.map((k) =>
      `<button class="kind-tab" role="tab" data-kind="${esc(k)}" aria-selected="${k === r.kind}">${esc(KIND_LABEL[k] || k)}</button>`).join("");
  }
  $("kind-tabs").addEventListener("click", (e) => {
    const tab = e.target.closest("[data-kind]");
    if (!tab || tab.dataset.kind === r.kind || !confirmDiscard()) return;
    r.dirty = false;
    loadNote(tab.dataset.kind);
  });

  function renderSharedChip() {
    const chip = $("shared-chip");
    chip.hidden = false;
    if (!r.note.writable) { chip.className = "status-chip"; chip.textContent = "No paper repository"; return; }
    chip.className = `status-chip${r.note.in_shared_bib ? " shared" : ""}`;
    chip.textContent = r.note.in_shared_bib ? "In repository" : "Not in repository yet";
    chip.title = r.note.folder || "Saving creates the folder and copies the PDF";
  }

  /* ---------- file names and re-run commands ---------- */
  const fileName = (path) => String(path || "").split(/[\\/]/).pop();
  function renderNoteFile() {
    const el = $("note-file");
    const path = r.note?.path;
    el.hidden = !path;
    if (!path) return;
    el.textContent = fileName(path);
    el.dataset.copyText = path;
  }
  $("note-file").onclick = (e) => copy(e.currentTarget.dataset.copyText, "Note path copied");
  function copy(text, message = "Copied") {
    navigator.clipboard?.writeText(text).then(() => toast(message), () => toast("Copy failed: select the text instead"));
  }

  async function showFiles() {
    KB.openDrawer("Files", `<div class="status-line"><span class="dots"><i></i><i></i><i></i></span>Loading…</div>`);
    let info;
    try {
      const res = await fetch(`${API}/api/papers/${encodeURIComponent(r.doc)}/info`);
      info = await res.json();
      if (!res.ok) throw new Error(info.error || "Not available");
    } catch (err) {
      $("drawer-body").innerHTML = `<p class="hint">${esc(err.message)}</p>`;
      return;
    }
    const kind = r.kind;
    const label = KIND_LABEL[kind] || kind;
    const q = (s) => (/[\s"'&|<>^]/.test(s) ? `"${s.replace(/"/g, '\\"')}"` : s);
    const rerun = `uv run main.py --article ${q(info.selector)} --summarize-only --force-summary --summary-kind ${kind}`;
    const row = (title, value, copyValue = value, note = "") => `
      <div class="file-row">
        <div class="file-label">${esc(title)}</div>
        <button class="file-value" data-copy-text="${esc(copyValue)}" title="Copy">${esc(value)}</button>
        ${note ? `<div class="file-note">${note}</div>` : ""}
      </div>`;
    const cmd = (title, command, note = "") => `
      <div class="file-row">
        <div class="file-label">${esc(title)}</div>
        <button class="file-cmd" data-copy-text="${esc(command)}" title="Copy command"><code>${esc(command)}</code></button>
        ${note ? `<div class="file-note">${note}</div>` : ""}
      </div>`;
    const generated = info.summaries.map((s) => row(
      `Generated · ${KIND_LABEL[s.kind] || s.kind}`, fileName(s.file), s.file,
      esc([s.model.replace(/^\w+:/, ""), s.generated_at && new Date(s.generated_at).toLocaleString()].filter(Boolean).join(" · ")))).join("");
    const note = r.note?.path
      ? row(`Your note · ${label}`, fileName(r.note.path), r.note.path, esc(r.note.folder || ""))
      : row(`Your note · ${label}`, "not saved yet", r.note?.folder || "",
            r.note?.writable ? "Saving creates it in the paper repository." : "Set the paper repository in Settings to save notes.");
    const regenKinds = (KB.summaryKinds || Object.keys(KIND_LABEL)).map((k) =>
      `<option value="${esc(k)}" ${k === kind ? "selected" : ""}>${esc(KIND_LABEL[k] || k)}</option>`).join("");
    const history = info.summary_versions || {};
    const versions = Object.entries(history).map(([k, list]) => list.map((v) => `
      <div class="version-row"><b>${esc(KIND_LABEL[k] || k)}</b>
        <span>${esc([v.model.replace(/^\w+:/, ""), v.generated_at && new Date(v.generated_at).toLocaleString()].filter(Boolean).join(" · "))}</span>
        <button class="mini" data-version-kind="${esc(k)}" data-version="${esc(v.version)}" title="Open this earlier version in the editor (not saved until you save)">Load</button></div>`).join("")).join("");
    $("drawer-body").innerHTML = `<div class="files">
      <section>
        <h3>This paper</h3>
        ${row("Article name (for --article)", info.selector)}
        ${info.pdf ? row("PDF", info.pdf.name, info.pdf.path, info.pdf.exists
          ? esc({ shared: "Original in the paper repository", library: "Library copy", recorded: "Recorded path" }[info.pdf.origin] || "")
          : esc(info.pdf.reason || "File not found")) : ""}
        ${note}
        ${generated || `<div class="file-note">No generated summary yet.</div>`}
      </section>
      <section>
        <h3>Regenerate a summary</h3>
        <div class="regen-form">
          <label>Kind <select id="regen-kind">${regenKinds}</select></label>
          <label>Model <select id="regen-model"><option value="">Default model</option></select></label>
          <div class="sync-actions"><span class="file-note">The current version is kept in its history; your note is never overwritten.</span>
            <span class="spacer"></span><button class="ink-btn small" id="regen-run">Regenerate</button></div>
        </div>
        ${versions || ""}
      </section>
      <section>
        <h3>Re-run from the command line</h3>
        ${cmd(`Regenerate the ${label.toLowerCase()} summary`, rerun,
          "Run it in the project folder. The new version replaces the generated one; your saved note is never overwritten" +
          (r.note?.source === "shared" ? ", and the reader keeps showing your note." : "."))}
        ${cmd("…with a specific model", `${rerun} --summary-model flash`,
          "Model aliases: <code>flash</code>, <code>flash-lite</code>, <code>pro</code>, <code>nemotron</code> (<code>--list-models</code> shows all).")}
        ${cmd("Re-extract its inventory entries", `uv run python -m scripts.facets --paper ${q(info.doc_id)} --force`)}
      </section>
      <p class="file-note">Click any name or command to copy it.</p>
    </div>`;
  }
  $("reader-files").onclick = async () => {
    await showFiles();
    const select = $("regen-model");
    if (!select) return;
    try {
      const options = await (await fetch(`${API}/api/ingest/options`)).json();
      KB.summaryKinds = options.summary_kinds;
      select.innerHTML = `<option value="">Default (${esc(options.default_summary_model)})</option>` + (options.summary_models || [])
        .map((m) => `<option value="${esc(m.ref)}" ${m.available ? "" : "disabled"}>${esc(m.label)}${m.available ? "" : ` (${esc(m.reason)})`}</option>`).join("");
    } catch { /* the default model still works */ }
  };

  /* Regenerate: a job on this paper (POST /api/jobs); the previous generated
     version goes to summaries/history and can be loaded back below. */
  async function regenerate() {
    const button = $("regen-run");
    button.disabled = true;
    const kind = $("regen-kind").value;
    try {
      const res = await fetch(`${API}/api/jobs`, {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ doc_ids: [r.doc], options: { actions: ["summarize"], summary_kinds: [kind],
          summary_model: $("regen-model").value } }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || res.statusText);
      toast(`Regenerating the ${(KIND_LABEL[kind] || kind).toLowerCase()} summary — follow it on the Jobs page`);
      watchJob(data.jobs[0]?.id, kind);
    } catch (err) {
      toast(err.message);
    } finally {
      button.disabled = false;
    }
  }
  function watchJob(id, kind) {
    if (!id) return;
    const doc = r.doc;
    const tick = async () => {
      try {
        const job = (await (await fetch(`${API}/api/jobs/${encodeURIComponent(id)}`)).json()).job;
        if (!job || ["queued", "waiting", "running"].includes(job.status)) return setTimeout(tick, 3000);
        if (job.status !== "done") return toast(`Summary job ${job.status}: ${job.error || "see the Jobs page"}`);
        toast("Summary regenerated");
        if (doc === r.doc && kind === r.kind && r.note?.source !== "shared" && !r.dirty) loadNote(kind);
      } catch { setTimeout(tick, 5000); }
    };
    setTimeout(tick, 3000);
  }
  async function loadVersion(kind, version) {
    if (kind !== r.kind) {
      if (!confirmDiscard()) return;
      r.dirty = false;
      await loadNote(kind);
    }
    if (!confirmDiscard()) return;
    try {
      const res = await fetch(`${API}/api/papers/${encodeURIComponent(r.doc)}/summaries/${encodeURIComponent(kind)}/versions/${encodeURIComponent(version)}`);
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || res.statusText);
      editor.value = data.content;
      editor.dispatchEvent(new Event("input", { bubbles: true }));
      toast("Earlier version loaded in the editor — save to keep it as your note");
    } catch (err) {
      toast(err.message);
    }
  }
  $("drawer-body").addEventListener("click", (e) => {
    if (e.target.closest("#regen-run")) return regenerate();
    const version = e.target.closest("[data-version]");
    if (version && version.closest(".files")) loadVersion(version.dataset.versionKind, version.dataset.version);
  });
  $("drawer-body").addEventListener("click", (e) => {
    const target = e.target.closest("[data-copy-text]");
    if (target && target.closest(".files")) copy(target.dataset.copyText);
  });

  function setStatus(text, kind = "") {
    const el = $("save-state");
    el.textContent = text;
    el.className = `save-state ${kind}`;
  }

  /* ---------- local drafts ---------- */
  function offerDraft() {
    document.querySelector(".draft-banner")?.remove();
    const draft = store.get(draftKey());
    if (!draft || draft.content === editor.value || !r.note.writable) return;
    const when = new Date(draft.at).toLocaleString();
    const banner = document.createElement("div");
    banner.className = "draft-banner";
    banner.innerHTML = `<span>Unsaved draft from ${esc(when)}</span><span class="spacer"></span>
      <button data-draft="restore">Restore</button><button data-draft="discard">Discard</button>`;
    banner.onclick = (e) => {
      const act = e.target.closest("[data-draft]")?.dataset.draft; if (!act) return;
      if (act === "restore") { editor.value = draft.content; markDirty(false); if (showsPreview()) renderPreview(); }
      else store.del(draftKey());
      banner.remove();
    };
    $("toolbar").after(banner);
  }

  function markDirty(saveDraft = true) {
    r.dirty = true;
    setStatus("Unsaved changes", "dirty");
    if (showsPreview()) schedulePreview();
    clearTimeout(r.draftTimer);
    if (saveDraft) r.draftTimer = setTimeout(() =>
      store.set(draftKey(), { content: editor.value, base_mtime: r.note?.mtime, at: Date.now() }), 600);
    else store.set(draftKey(), { content: editor.value, base_mtime: r.note?.mtime, at: Date.now() });
  }
  editor.addEventListener("input", () => markDirty());

  /* ---------- save / conflicts ---------- */
  async function save(force = false) {
    if (!r.note?.writable || r.saving) return;
    r.saving = true;
    setStatus("Saving…");
    try {
      const res = await fetch(`${API}/api/papers/${encodeURIComponent(r.doc)}/notes`, {
        method: "PUT", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ kind: r.kind, content: editor.value, base_mtime: r.note.mtime, force }),
      });
      const data = await res.json();
      if (res.status === 409) return showConflict(data);
      if (!res.ok) throw new Error(data.error || `Save failed (${res.status})`);
      Object.assign(r.note, { mtime: data.mtime, source: "shared", in_shared_bib: true, folder: data.folder, content: editor.value, path: data.path });
      renderNoteFile();
      r.dirty = false;
      store.del(draftKey());
      renderSharedChip();
      KB.setNotes?.(r.doc, "edited");
      setStatus(`Saved to the repository · ${new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}`, "saved");
      toast("Saved to the paper repository");
    } catch (err) {
      setStatus(err.message, "dirty");
    } finally {
      r.saving = false;
    }
  }
  $("save-btn").onclick = () => save();

  function showConflict(data) {
    r.saving = false;
    setStatus("Changed elsewhere: choose a version", "dirty");
    store.set(draftKey(), { content: editor.value, base_mtime: r.note.mtime, at: Date.now() });
    const modal = $("conflict");
    modal.hidden = false;
    modal.querySelector('[data-conflict="mine"]').focus();
    modal.onclick = (e) => {
      const act = e.target.closest("[data-conflict]")?.dataset.conflict;
      if (!act && e.target !== modal) return;
      modal.hidden = true;
      if (act === "theirs") {
        Object.assign(r.note, { content: data.content, mtime: data.mtime || null });
        editor.value = data.content || "";
        r.dirty = false;
        setStatus("Loaded the version from the repository (yours is kept as a draft)", "saved");
        offerDraft();
        if (showsPreview()) renderPreview();
      } else if (act === "mine") {
        save(true);
      } else {
        setStatus("Unsaved changes", "dirty");
      }
    };
  }

  /* ---------- editing helpers ---------- */
  function replaceSelection(before, after = "", placeholder = "") {
    const { selectionStart: a, selectionEnd: b, value } = editor;
    const selected = value.slice(a, b) || placeholder;
    editor.setRangeText(before + selected + after, a, b, "end");
    if (!value.slice(a, b) && placeholder) editor.setSelectionRange(a + before.length, a + before.length + placeholder.length);
    editor.focus();
    markDirty();
  }
  function prefixLines(prefix) {
    const { selectionStart: a, selectionEnd: b, value } = editor;
    const start = value.lastIndexOf("\n", a - 1) + 1;
    const endIdx = value.indexOf("\n", b);
    const end = endIdx === -1 ? value.length : endIdx;
    const block = value.slice(start, end).split("\n")
      .map((line) => line.replace(/^(#{1,6}\s|>\s|-\s)/, "")).map((line) => prefix + line).join("\n");
    editor.setRangeText(block, start, end, "end");
    editor.focus();
    markDirty();
  }
  function insertBlock(text) {
    const { selectionStart: a, value } = editor;
    const needsBreak = a > 0 && value[a - 1] !== "\n" ? "\n\n" : "";
    editor.setRangeText(needsBreak + text + "\n", a, editor.selectionEnd, "end");
    editor.focus();
    markDirty();
  }
  const ACTIONS = {
    bold: () => replaceSelection("**", "**", "bold text"),
    italic: () => replaceSelection("*", "*", "italic text"),
    highlight: () => replaceSelection("==", "==", "highlighted"),
    h2: () => prefixLines("## "),
    h3: () => prefixLines("### "),
    list: () => prefixLines("- "),
    quote: () => prefixLines("> "),
    link: () => replaceSelection("[", "](https://)", "link text"),
    image: () => $("image-input").click(),
  };
  $("toolbar").addEventListener("click", (e) => {
    const btn = e.target.closest("[data-md]"); if (!btn || editor.readOnly) return;
    if (r.mode === "preview") setMode("live");
    ACTIONS[btn.dataset.md]?.();
  });
  editor.addEventListener("keydown", (e) => {
    if (!(e.ctrlKey || e.metaKey) || editor.readOnly) return;
    const key = e.key.toLowerCase();
    const map = { b: "bold", i: "italic", h: "highlight" };
    if (map[key]) { e.preventDefault(); ACTIONS[map[key]](); }
  });

  /* ---------- images: paste, drop, pick ---------- */
  async function uploadImage(file) {
    if (!file?.type?.startsWith("image/")) return;
    if (!r.note?.writable) return toast("Set the paper repository in Settings to add images");
    setStatus("Uploading image…");
    const form = new FormData();
    form.append("image", file, file.name || "pasted.png");
    try {
      const res = await fetch(`${API}/api/papers/${encodeURIComponent(r.doc)}/notes/images`, { method: "POST", body: form });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Upload failed");
      insertBlock(`![alt text](${data.path})`);
      r.note.in_shared_bib = true;
      renderSharedChip();
    } catch (err) {
      setStatus(err.message, "dirty");
    }
  }
  editor.addEventListener("paste", (e) => {
    const file = [...(e.clipboardData?.files || [])].find((f) => f.type.startsWith("image/"));
    if (file) { e.preventDefault(); uploadImage(file); }
  });
  editor.addEventListener("dragover", (e) => { if (e.dataTransfer?.types?.includes("Files")) e.preventDefault(); });
  editor.addEventListener("drop", (e) => {
    const file = [...(e.dataTransfer?.files || [])].find((f) => f.type.startsWith("image/"));
    if (file) { e.preventDefault(); uploadImage(file); }
  });
  $("image-input").addEventListener("change", (e) => { uploadImage(e.target.files?.[0]); e.target.value = ""; });

  /* ---------- edit / live / preview ---------- */
  function renderPreview() {
    clearTimeout(r.previewTimer);
    preview.innerHTML = KB.renderMarkdown(embedArtifactRefs(editor.value, r.artifacts), { cites: false, imageBase: sharedBase() });
    r.anchors = null;  // recomputed lazily on the next sync
    if (r.mode === "live") syncPreview();
  }
  /* Mirror of shared_bib.embed_artifact_refs: summaries cite artifacts by id
     ("Figure 3 (`[figure-4]`)"). In the preview the id becomes readable text and
     each cited figure/table is shown once, after the paragraph that first cites
     it. The note text itself is not changed. */
  const REF = "`?\\[(?:figure|table)-\\d+\\]`?";
  const REF_GROUP = new RegExp(`(\\(\\s*)?(${REF}(?:\\s*(?:[–—-]|,|;|and|to|through)\\s*${REF})*)(\\s*\\))?`, "g");
  const LABEL_BEFORE = /(?:Fig(?:ure)?s?\.?|Tables?)\s*[A-Z]?\d+[a-z]?(?:\s*(?:[–—-]|,|and|to|through)\s*[A-Z]?\d+)*\s*$/i;
  function refIds(refs) {
    const found = [...refs.matchAll(/\[((figure|table)-(\d+))\]/g)];
    const ids = [];
    found.forEach((m, i) => {
      const prev = found[i - 1];
      if (prev && prev[2] === m[2] && new RegExp(`\\[${prev[1]}\\]\`?\\s*(?:[–—-]|to|through)\\s*\`?\\[${m[1]}\\]`).test(refs))
        for (let n = Number(prev[3]) + 1; n < Number(m[3]); n++) ids.push(`${m[2]}-${n}`);
      ids.push(m[1]);
    });
    return [...new Set(ids)];
  }
  function artifactLabel(ids, index) {
    const known = ids.map((i) => index[i]).filter(Boolean);
    if (!known.length) return "";
    const kind = known[0].kind === "figure" ? "Figure" : "Table";
    const nums = known.map((a) => a.number).filter(Boolean);
    if (!nums.length) return kind.toLowerCase();
    if (nums.length === 1) return `${kind} ${nums[0]}`;
    return nums.length > 2 ? `${kind}s ${nums[0]}–${nums[nums.length - 1]}` : `${kind}s ${nums[0]} and ${nums[1]}`;
  }
  function artifactBlock(id, a) {
    const label = artifactLabel([id], { [id]: a });
    const caption = a.caption || label.charAt(0).toUpperCase() + label.slice(1);
    if (a.kind === "figure") return `![${caption.replace(/[[\]]/g, (c) => (c === "[" ? "(" : ")"))}](img/${a.file})`;
    return a.markdown?.trim() ? `**${caption}**\n\n${a.markdown.trim()}` : `*${caption}*`;
  }
  function embedArtifactRefs(markdown, index) {
    if (!index || !Object.keys(index).length || !/\[(?:figure|table)-\d+\]/.test(markdown)) return markdown;
    const embedded = new Set();
    let fenced = false;
    return markdown.split(/(\n\s*\n)/).map((block) => {
      const fences = (block.match(/^\s*(?:```|~~~)/gm) || []).length;
      if (fenced || fences) { if (fences % 2) fenced = !fenced; return block; }
      if (!block.trim()) return block;
      const pending = [];
      let text = block.replace(REF_GROUP, (match, open, refs, close, offset, whole) => {
        const ids = refIds(refs);
        if (!ids.some((i) => index[i])) return match;
        ids.forEach((i) => { if (index[i] && !embedded.has(i) && !pending.includes(i)) pending.push(i); });
        // Unbalanced parentheses belong to the surrounding text: keep them.
        const keepOpen = open && !close ? open : "", keepClose = close && !open ? close : "";
        if (LABEL_BEFORE.test(whole.slice(Math.max(0, offset - 40), offset))) return keepOpen + keepClose;
        const label = artifactLabel(ids, index);
        return open && close ? ` (${label})` : keepOpen + label + keepClose;
      });
      text = text.replace(/[ \t]+([.,;:)])/g, "$1").replace(/(\S) {2,}(?=\S)/g, "$1 ");
      pending.forEach((id) => embedded.add(id));
      return text + pending.map((id) => "\n\n" + artifactBlock(id, index[id])).join("");
    }).join("");
  }

  function schedulePreview() {
    clearTimeout(r.previewTimer);
    r.previewTimer = setTimeout(() => requestAnimationFrame(renderPreview), 150);
  }

  /* Live mode keeps the preview aligned with the editor at headings: each
     Markdown heading line is paired with the rendered heading, and scroll
     positions are interpolated between pairs. Without matching headings it
     falls back to the scroll ratio. Sync is one-way (editor -> preview). */
  const mirror = document.createElement("div");
  mirror.setAttribute("aria-hidden", "true");
  mirror.style.cssText = "position:absolute;visibility:hidden;top:0;left:-9999px;white-space:pre-wrap;overflow-wrap:break-word;";
  document.body.appendChild(mirror);

  function headingLines(text) {
    const lines = text.split("\n"), found = [];
    let fence = false;
    lines.forEach((line, i) => {
      if (/^\s*(```|~~~)/.test(line)) fence = !fence;
      else if (!fence && /^ {0,3}#{1,6}\s+\S/.test(line)) found.push(i);
    });
    return { lines, found };
  }
  function computeAnchors() {
    const { lines, found } = headingLines(editor.value);
    const rendered = [...preview.querySelectorAll("h1, h2, h3, h4, h5, h6")];
    if (!found.length || found.length !== rendered.length) return [];
    const cs = getComputedStyle(editor);
    for (const prop of ["fontFamily", "fontSize", "lineHeight", "letterSpacing", "paddingLeft", "paddingRight", "paddingTop", "tabSize"])
      mirror.style[prop] = cs[prop];
    mirror.style.width = `${editor.clientWidth}px`;
    mirror.innerHTML = lines.map((line) => `<div>${KB.esc(line) || "&#8203;"}</div>`).join("");
    const rows = mirror.children;
    const previewTop = preview.getBoundingClientRect().top - preview.scrollTop;
    const pairs = found.map((line, i) => [rows[line].offsetTop, rendered[i].getBoundingClientRect().top - previewTop - 12]);
    mirror.innerHTML = "";
    return pairs.filter((p, i) => i === 0 || (p[0] > pairs[i - 1][0] && p[1] > pairs[i - 1][1]));
  }
  function syncPreview() {
    if (r.mode !== "live") return;
    const eMax = editor.scrollHeight - editor.clientHeight, pMax = preview.scrollHeight - preview.clientHeight;
    if (pMax <= 0) return;
    if (eMax <= 0) { preview.scrollTop = 0; return; }
    r.anchors ??= computeAnchors();
    const points = [[0, 0], ...r.anchors.filter(([e, p]) => e < eMax && p < pMax), [eMax, pMax]];
    const y = editor.scrollTop;
    let i = 0;
    while (i < points.length - 2 && points[i + 1][0] <= y) i++;
    const [e0, p0] = points[i], [e1, p1] = points[i + 1];
    preview.scrollTop = p0 + (e1 > e0 ? (y - e0) / (e1 - e0) : 0) * (p1 - p0);
  }
  editor.addEventListener("scroll", () => requestAnimationFrame(syncPreview));
  new ResizeObserver(() => { r.anchors = null; syncPreview(); }).observe(editor);

  const ratioOf = (el) => { const max = el.scrollHeight - el.clientHeight; return max > 0 ? el.scrollTop / max : 0; };
  const applyRatio = (el, ratio) => { el.scrollTop = ratio * (el.scrollHeight - el.clientHeight); };
  const defaultMode = (view) => store.get(`kb-editor-mode:${view}`) || (view === "summary" ? "live" : "edit");

  function setMode(mode, remember = true) {
    const ratio = r.mode === "preview" ? ratioOf(editScroll) : ratioOf(editor);
    r.mode = mode;
    if (remember) store.set(`kb-editor-mode:${r.view}`, mode);
    document.querySelectorAll("[data-edit]").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.edit === mode)));
    editScroll.classList.toggle("live", mode === "live");
    editor.hidden = mode === "preview";
    preview.hidden = mode === "edit";
    if (showsPreview()) renderPreview();
    requestAnimationFrame(() => {
      if (mode === "preview") applyRatio(editScroll, ratio);
      else { editScroll.scrollTop = 0; applyRatio(editor, ratio); syncPreview(); }
    });
    if (mode !== "preview") editor.focus({ preventScroll: true });
  }
  document.querySelectorAll("[data-edit]").forEach((b) => b.addEventListener("click", () => setMode(b.dataset.edit)));

  /* ---------- layout ---------- */
  function setView(view, fromUser = true) {
    if (view === "split" && matchMedia("(max-width: 1180px)").matches) view = "article";
    r.view = view;
    store.set("kb-reader-view", view);
    if (fromUser) KB.router?.replace("paper", { doc: r.doc, view });
    body.className = `reader-body view-${view}`;
    document.querySelectorAll("[data-view]").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.view === view)));
    if (view !== "article") setMode(defaultMode(view), false);
  }
  document.querySelectorAll("[data-view]").forEach((b) => b.addEventListener("click", () => setView(b.dataset.view)));

  /* ---------- quote selection ---------- */
  function selectionInArticle() {
    const sel = window.getSelection();
    if (!sel || sel.isCollapsed) return null;
    const text = sel.toString().trim();
    if (text.length < 3 || !articleEl.contains(sel.anchorNode)) return null;
    return { sel, text };
  }
  articleScroll.addEventListener("mouseup", () => setTimeout(() => {
    const found = selectionInArticle();
    if (!found || !r.note?.writable) { quoteBtn.hidden = true; return; }
    const rect = found.sel.getRangeAt(0).getBoundingClientRect();
    const pane = articleScroll.closest(".pane").getBoundingClientRect();
    quoteBtn.style.top = `${Math.max(56, rect.top - pane.top - 42)}px`;
    quoteBtn.style.left = `${Math.min(pane.width - 170, Math.max(12, rect.left - pane.left + rect.width / 2 - 75))}px`;
    quoteBtn.hidden = false;
  }, 0));
  articleScroll.addEventListener("scroll", () => { quoteBtn.hidden = true; });
  quoteBtn.addEventListener("mousedown", (e) => e.preventDefault());  // keep the selection
  quoteBtn.addEventListener("click", () => {
    const found = selectionInArticle(); if (!found) return;
    // nearest heading above the selection = the section it came from
    let node = found.sel.anchorNode.nodeType === 1 ? found.sel.anchorNode : found.sel.anchorNode.parentElement;
    while (node && node.parentElement !== articleEl) node = node.parentElement;
    let heading = node;
    while (heading && !/^H[1-4]$/.test(heading.tagName)) heading = heading.previousElementSibling;
    const quoted = found.text.split(/\n+/).map((line) => `> ${line.trim()}`).join("\n");
    if (r.view === "article") setView(matchMedia("(max-width: 1180px)").matches ? "summary" : "split");
    if (r.mode === "preview") setMode("live");
    insertBlock(quoted + (heading ? `\n> — *${heading.textContent.trim()}*` : ""));
    found.sel.removeAllRanges();
    quoteBtn.hidden = true;
    toast("Quoted in the summary");
  });

  /* ---------- header actions ---------- */
  $("reader-back").onclick = () => KB.router.back();
  $("reader-ask").onclick = async () => {
    const paper = KB.findPaper(r.doc) || { doc_id: r.doc, title: r.article?.title || r.doc };
    if (!(await KB.go(KB.chatPath()))) return;  // cancelled (unsaved changes)
    KB.setScope(paper);
    KB.focusInput();
    toast("Questions now target this paper (full text)");
  };
  $("reader-remove").onclick = () => {
    if (confirmDiscard()) KB.removePaper?.(r.doc);
  };

  document.addEventListener("keydown", (e) => {
    if (!main.classList.contains("reading")) return;
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "s") { e.preventDefault(); save(); }
    if (e.key === "Escape") { $("toc").open = false; quoteBtn.hidden = true; }
  });
  window.addEventListener("beforeunload", (e) => {
    if (r.dirty) { e.preventDefault(); e.returnValue = ""; }
  });

  KB.router.register("paper", {
    key: (params) => params.doc,
    enter: (params) => openReader(params.doc, params),
    update(params) {
      if (params.view && params.view !== r.view) setView(params.view, false);
      if (params.kind && params.kind !== r.kind && confirmDiscard()) { r.dirty = false; loadNote(params.kind); }
    },
    leave: () => closeReader(),
  });
})();
