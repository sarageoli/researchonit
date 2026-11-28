/* Removing papers: the confirmation dialog (what will be removed), the Undo
   toast, and the Trash page (#/trash) with Restore / Delete permanently.
   Removal is two-step: papers go to the trash first (restorable, nothing is
   re-embedded), and are only deleted for good from the Trash page. */
(() => {
  const KB = window.KB;
  if (!KB) return;
  const { API, esc, toast } = KB;
  const $ = (id) => document.getElementById(id);
  const main = $("main"), view = $("trash"), body = $("trash-body");
  const dialog = $("remove-dialog");
  const t = { items: [], undoTimer: 0 };

  const size = (n) => (n >= 1 << 20 ? `${(n / (1 << 20)).toFixed(1)} MB` : `${Math.round(n / 1024)} KB`);
  const enc = encodeURIComponent;
  async function call(method, path, json) {
    const res = await fetch(`${API}${path}`, { method, headers: json ? { "Content-Type": "application/json" } : {},
      body: json ? JSON.stringify(json) : undefined });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.error || res.statusText);
    return data;
  }

  /* ---------- remove (dialog) ---------- */
  function planHtml(plan) {
    const records = Object.values(plan.records).reduce((a, b) => a + b, 0);
    const rows = [
      [`${records} search record${records === 1 ? "" : "s"}`, "hidden now, deleted with the paper"],
      plan.article_dir ? ["Parsed text, figures, summaries, inventory", size(plan.article_bytes)] : null,
      plan.pdf_path ? ["PDF", plan.pdf_moved ? `moved to the trash (${size(plan.pdf_bytes)})` : "kept: it is outside bib/articles"] : null,
      plan.mention_names.length ? ["Inventory", `${plan.mention_names.length} name(s) only this paper contributed`] : null,
      plan.active_jobs.length ? ["Jobs", `${plan.active_jobs.length} queued job(s) cancelled`] : null,
      plan.conversations ? ["Conversations", `${plan.conversations} cite it; they keep their text`] : null,
      ...plan.notes.map((n) => ["Your note (kept)", n.split(/[\\/]/).pop()]),
    ].filter(Boolean);
    return `<dl>${rows.map(([k, v]) => `<dt>${esc(k)}</dt><dd>${esc(v)}</dd>`).join("")}</dl>`;
  }

  KB.removePaper = async (docId) => {
    let plan;
    try { plan = (await call("GET", `/api/papers/${enc(docId)}/removal-plan`)).plan; }
    catch (err) { toast(err.message); return false; }
    $("remove-title").textContent = `Remove “${plan.title}”?`;
    $("remove-plan").innerHTML = planHtml(plan);
    $("remove-purge").checked = false;
    $("remove-ok").textContent = "Move to trash";
    dialog.showModal();
    const choice = await new Promise((resolve) => dialog.addEventListener("close", () => resolve(dialog.returnValue), { once: true }));
    if (choice !== "ok") return false;
    const purge = $("remove-purge").checked;
    try {
      await call("DELETE", `/api/papers/${enc(docId)}?purge=${purge}`);
    } catch (err) { toast(`Could not remove: ${err.message}`); return false; }
    await KB.reloadPapers?.();
    refreshCount();
    if (KB.router.current()?.name === "paper") KB.router.back();
    if (purge) toast(`Deleted ${plan.title}`);
    else undoToast(`Moved ${plan.title} to the trash`, () => restore(docId));
    return true;
  };
  $("remove-purge").onchange = (e) => {
    $("remove-ok").textContent = e.target.checked ? "Delete permanently" : "Move to trash";
  };

  function undoToast(text, undo) {
    const el = $("undo-toast");
    el.querySelector("span").textContent = text;
    el.classList.add("show");
    clearTimeout(t.undoTimer);
    t.undoTimer = setTimeout(() => el.classList.remove("show"), 8000);
    el.querySelector("button").onclick = async () => {
      el.classList.remove("show");
      await undo();
    };
  }

  async function restore(docId) {
    try { await call("POST", `/api/papers/${enc(docId)}/restore`); }
    catch (err) { toast(`Could not restore: ${err.message}`); return; }
    await KB.reloadPapers?.();
    toast("Restored");
    refreshCount();
    if (!view.hidden) load();
  }
  KB.restorePaper = restore;

  /* ---------- Trash page ---------- */
  async function refreshCount() {
    try {
      t.items = (await call("GET", "/api/trash")).papers || [];
      $("trash-count").textContent = t.items.length;
      $("trash-count").hidden = !t.items.length;
    } catch {}
  }

  async function load() {
    await refreshCount();
    $("trash-meta").textContent = t.items.length
      ? `${t.items.length} paper${t.items.length > 1 ? "s" : ""} · ${size(t.items.reduce((a, i) => a + i.bytes, 0))}. Hidden from search; restore brings them back as they were.`
      : "Removed papers wait here until you delete them for good.";
    $("trash-empty").disabled = !t.items.length;
    body.innerHTML = t.items.length ? t.items.map((item) => `
      <article class="trash-item" data-doc="${esc(item.doc_id)}">
        <div class="job-title"><b>${esc(item.title)}</b>
          <small>${esc(item.doc_id)} · removed ${esc((item.trashed_at || "").replace("T", " ").replace("Z", " UTC"))} · ${size(item.bytes)}</small></div>
        <div class="job-actions">
          <button class="mini" data-act="purge">Delete permanently</button>
          <button class="ink-btn small" data-act="restore">Restore</button>
        </div>
      </article>`).join("") : `<p class="hint">The trash is empty.</p>`;
  }

  body.addEventListener("click", async (e) => {
    const btn = e.target.closest("[data-act]");
    if (!btn) return;
    const doc = btn.closest("[data-doc]").dataset.doc;
    if (btn.dataset.act === "restore") return restore(doc);
    if (!confirm(`Delete ${doc} permanently? Its search records and files are removed; this cannot be undone.`)) return;
    try { await call("DELETE", `/api/trash/${enc(doc)}`); toast("Deleted"); }
    catch (err) { toast(err.message); }
    load();
  });
  $("trash-empty").onclick = async () => {
    if (!confirm(`Delete all ${t.items.length} papers in the trash permanently? This cannot be undone.`)) return;
    try { await call("POST", "/api/trash/purge"); toast("Trash emptied"); }
    catch (err) { toast(err.message); }
    load();
  };

  function openTrash() {
    main.classList.add("trash-open");
    view.hidden = false;
    document.title = "Trash · ResearchOnIt";
    $("trash-back-label").textContent = KB.router.backLabel();
    return load();
  }
  function closeTrash() {
    main.classList.remove("trash-open");
    view.hidden = true;
    document.title = "ResearchOnIt";
    return true;
  }
  $("trash-back").onclick = () => KB.router.back();
  $("open-trash").onclick = () => KB.openTrash();
  KB.router.register("trash", { key: () => "trash", enter: openTrash, leave: closeTrash });
  refreshCount();
})();
