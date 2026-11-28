/* Jobs: the shared job card (also used by the Add papers page) and the Jobs
   page (#/jobs): every job, live over /api/jobs/events, with how busy each
   resource pool is. A pool's slots are drawn as dots: filled = busy. */
(() => {
  const KB = window.KB;
  if (!KB) return;
  const { API, esc, toast } = KB;
  const $ = (id) => document.getElementById(id);
  const main = $("main"), view = $("jobs");

  const STAGE_LABEL = { download: "Download", parse: "Parse", embed: "Embed", summarize: "Summarize", facets: "Inventory" };
  const STATUS_LABEL = { queued: "Queued", waiting: "Waiting", running: "Running", done: "Done", error: "Failed", cancelled: "Cancelled" };
  const ACTIVE = ["queued", "waiting", "running"];
  const POOL_LABEL = { download: "Downloads", parse: "Parsing (Docling)", write: "Embedding and index writes",
    gpu: "Local GPU" };
  const poolLabel = (name) => POOL_LABEL[name] || (name.startsWith("llm:") ? `${name.slice(4)} model calls` : name);

  function card(job, { open = false, log = [] } = {}) {
    const steps = job.stages.map((s) => {
      const state = job.done_stages.includes(s) ? "done"
        : job.stage === s ? (job.status === "error" ? "failed" : "active")
        : job.status === "done" ? "skipped" : "";
      return `<li class="${state}">${STAGE_LABEL[s] || s}</li>`;
    }).join("");
    const title = job.name || job.source;
    const sub = job.origin === "url" ? job.source : job.origin === "paper" ? "Paper in the library" : `Uploaded ${job.source}`;
    const kinds = job.options.summary_kinds.length ? `, summaries: ${job.options.summary_kinds.join(", ")}` : "";
    return `<article class="job ${job.status}" data-job="${job.id}">
      <div class="job-head">
        <div class="job-title"><b>${esc(title)}</b><small>${esc(sub)}${esc(kinds)}</small></div>
        <span class="status-chip job-status">${STATUS_LABEL[job.status] || job.status}</span>
      </div>
      <ol class="stepper">${steps}</ol>
      ${job.duplicate ? `<p class="job-note">Same PDF already in the library: existing results are reused.</p>` : ""}
      ${job.status === "waiting" && job.waiting ? `<p class="job-note waiting">${esc(job.waiting)}</p>` : ""}
      ${job.error ? `<p class="job-error">${esc(job.error)}</p>` : ""}
      ${job.warnings.length ? `<p class="job-note">${esc(job.warnings.join("; "))}</p>` : ""}
      ${!open && job.last_line && ACTIVE.includes(job.status) ? `<p class="job-line">${esc(job.last_line)}</p>` : ""}
      <div class="job-actions">
        <button class="mini" data-act="log">${open ? "Hide log" : "Show log"}</button>
        ${ACTIVE.includes(job.status) ? `<button class="mini" data-act="cancel">Cancel</button>` : ""}
        ${["error", "cancelled"].includes(job.status) ? `<button class="mini" data-act="retry">Retry</button>` : ""}
        ${job.status === "done" && job.doc_id ? `<button class="ink-btn small" data-act="open">Open paper</button>` : ""}
      </div>
      ${open ? `<div class="job-log"><pre>${esc(log.join("\n"))}</pre></div>` : ""}
    </article>`;
  }

  /* Clicks inside a list of cards. ``ctx``: {jobs, openLogs, refresh()} */
  async function handle(e, ctx) {
    const btn = e.target.closest("[data-act]");
    if (!btn || !btn.closest("[data-job]")) return;
    const id = btn.closest("[data-job]").dataset.job;
    const job = ctx.jobs().find((j) => j.id === id);
    if (btn.dataset.act === "log") {
      ctx.openLogs.has(id) ? ctx.openLogs.delete(id) : ctx.openLogs.add(id);
    } else if (btn.dataset.act === "cancel") {
      await fetch(`${API}/api/jobs/${id}`, { method: "DELETE" });
    } else if (btn.dataset.act === "retry") {
      await fetch(`${API}/api/jobs/${id}/retry`, { method: "POST" });
    } else if (btn.dataset.act === "open" && job) {
      if (!KB.findPaper(job.doc_id)) await KB.reloadPapers?.();
      return KB.openPaper(job.doc_id);
    }
    ctx.refresh();
  }
  async function logsFor(openLogs, logs) {
    await Promise.all([...openLogs].map(async (id) => {
      try { logs[id] = (await (await fetch(`${API}/api/jobs/${id}`)).json()).job?.log || []; } catch {}
    }));
  }
  function setBadge(jobs) {
    const active = jobs.filter((j) => ACTIVE.includes(j.status)).length;
    $("ingest-badge").hidden = !active;
    $("ingest-badge").textContent = active;
    return active;
  }
  KB.jobs = { STAGE_LABEL, STATUS_LABEL, ACTIVE, card, handle, logsFor, setBadge, poolLabel };

  /* ---------- Jobs page ----------
     The history can grow to thousands of jobs: the page shows one page at a
     time (/api/jobs/history: group, status, search, offset), grouped by day.
     Live events refresh the pools at once and the visible page shortly after. */
  const PAGE = 30;
  const st = { jobs: [], pools: [], resources: null, filter: "active", status: "", q: "", offset: 0,
    page: { jobs: [], total: 0, groups: {} }, openLogs: new Set(), logs: {}, source: null, timer: 0, refetch: 0, seq: 0 };

  function slots(pool) {
    const dots = Array.from({ length: pool.size }, (_, i) => `<i class="${i < pool.active ? "busy" : ""}"></i>`).join("");
    const state = pool.held ? pool.held : pool.paused_until ? pool.pause_reason
      : pool.waiting ? `${pool.waiting} waiting` : pool.active ? `${pool.active} of ${pool.size} busy` : "idle";
    return `<div class="pool ${pool.paused_until || pool.held ? "paused" : ""}">
      <span class="pool-name">${esc(poolLabel(pool.name))}</span>
      <span class="slots" aria-label="${pool.active} of ${pool.size} slots busy">${dots}</span>
      <span class="pool-state">${esc(state)}</span>
    </div>`;
  }

  function dayLabel(seconds) {
    const d = new Date((Number(seconds) || 0) * 1000), today = new Date();
    const days = Math.round((new Date(today.toDateString()) - new Date(d.toDateString())) / 864e5);
    if (days === 0) return "Today";
    if (days === 1) return "Yesterday";
    return d.toLocaleDateString(undefined, { day: "numeric", month: "long", year: d.getFullYear() === today.getFullYear() ? undefined : "numeric" });
  }

  async function fetchPage() {
    const seq = ++st.seq;
    const params = new URLSearchParams({ group: st.filter, status: st.status, q: st.q, offset: st.offset, limit: PAGE });
    try {
      const data = await (await fetch(`${API}/api/jobs/history?${params}`)).json();
      if (seq !== st.seq) return;  // a newer request is on its way
      st.page = { jobs: data.jobs || [], total: data.total || 0, groups: data.groups || {} };
      if (st.offset && st.offset >= st.page.total) { st.offset = Math.max(0, st.offset - PAGE); return fetchPage(); }
    } catch {}
    if (!view.hidden) render();
  }
  const refetchSoon = () => { clearTimeout(st.refetch); st.refetch = setTimeout(fetchPage, 800); };

  async function render() {
    const r = st.resources;
    $("jobs-meta").textContent = r ? `Sized for ${r.cpus} CPUs, ${r.ram_total_gb} GB of RAM${r.gpu_gb ? ` and a ${r.gpu_gb} GB GPU` : ""}. `
      + "Change the sizes with the INGEST_* settings in .env." : "";
    $("jobs-pools").innerHTML = st.pools.map(slots).join("");
    $("jobs-resume").hidden = !st.pools.some((p) => p.paused_until);
    document.querySelectorAll("[data-jobs-filter]").forEach((b) => {
      b.setAttribute("aria-pressed", String(b.dataset.jobsFilter === st.filter));
      b.querySelector("span").textContent = st.page.groups[b.dataset.jobsFilter] ?? 0;
    });
    $("jobs-status").hidden = st.filter === "active";
    // Cards show the freshest state: live events win over the fetched page.
    const live = new Map(st.jobs.map((j) => [j.id, j]));
    const list = st.page.jobs.map((j) => live.get(j.id) || j);
    await logsFor(st.openLogs, st.logs);
    let day = "";
    $("jobs-list").innerHTML = list.map((j) => {
      const label = dayLabel(j.created_at);
      const head = label !== day ? `<h3 class="jobs-day">${esc(label)}</h3>` : "";
      day = label;
      return head + card(j, { open: st.openLogs.has(j.id), log: st.logs[j.id] });
    }).join("") || `<p class="hint">${st.q || st.status ? "No job matches." : st.filter === "active"
      ? "Nothing is running. Add papers, or select papers in the Library to summarize or re-extract them." : "No jobs yet."}</p>`;
    $("jobs-list").querySelectorAll(".job-log pre").forEach((pre) => { pre.scrollTop = pre.scrollHeight; });
    const { total } = st.page;
    $("jobs-pager").hidden = total <= PAGE;
    $("jobs-range").textContent = `${total ? st.offset + 1 : 0}–${Math.min(st.offset + PAGE, total)} of ${total}`;
    $("jobs-newer").disabled = st.offset === 0;
    $("jobs-older").disabled = st.offset + PAGE >= total;
  }

  function update(data) {
    st.jobs = data.jobs || [];
    st.pools = data.pools || [];
    st.resources = data.resources || st.resources;
    setBadge(st.jobs);
    if (!view.hidden) { render(); refetchSoon(); }
  }
  async function poll() {
    clearTimeout(st.timer);
    try { update(await (await fetch(`${API}/api/jobs?limit=100`)).json()); } catch {}
    if (!view.hidden && !st.source) st.timer = setTimeout(poll, 2000);
  }
  function listen() {
    if (st.source || !window.EventSource) return poll();
    st.source = new EventSource(`${API}/api/jobs/events`);
    st.source.addEventListener("jobs", (e) => { try { update(JSON.parse(e.data)); } catch {} });
    st.source.onerror = () => { st.source.close(); st.source = null; poll(); };
  }

  const all = () => [...st.page.jobs, ...st.jobs];
  $("jobs-list").addEventListener("click", (e) => handle(e, { jobs: all, openLogs: st.openLogs, refresh: () => { render(); fetchPage(); } }));
  document.querySelectorAll("[data-jobs-filter]").forEach((b) => b.addEventListener("click", () => {
    st.filter = b.dataset.jobsFilter; st.offset = 0;
    if (st.filter === "active") { st.status = ""; $("jobs-status").value = ""; }
    fetchPage();
  }));
  $("jobs-status").onchange = (e) => { st.status = e.target.value; st.offset = 0; fetchPage(); };
  let searchTimer = 0;
  $("jobs-search").addEventListener("input", (e) => {
    clearTimeout(searchTimer);
    searchTimer = setTimeout(() => { st.q = e.target.value.trim(); st.offset = 0; fetchPage(); }, 250);
  });
  $("jobs-newer").onclick = () => { st.offset = Math.max(0, st.offset - PAGE); fetchPage().then(() => $("jobs-list").scrollIntoView({ block: "start" })); };
  $("jobs-older").onclick = () => { st.offset += PAGE; fetchPage().then(() => $("jobs-list").scrollIntoView({ block: "start" })); };
  $("jobs-resume").onclick = async () => {
    await fetch(`${API}/api/jobs/resume`, { method: "POST" });
    toast("Paused model calls resumed");
    poll();
  };
  $("jobs-add").onclick = () => KB.openIngest();

  function openJobs() {
    main.classList.add("jobs-open");
    view.hidden = false;
    document.title = "Jobs · ResearchOnIt";
    $("jobs-back-label").textContent = KB.router.backLabel();
    listen();
    return Promise.all([poll(), fetchPage()]);
  }
  function closeJobs() {
    main.classList.remove("jobs-open");
    view.hidden = true;
    if (st.source) { st.source.close(); st.source = null; }
    clearTimeout(st.timer);
    clearTimeout(st.refetch);
    document.title = "ResearchOnIt";
    return true;
  }
  $("jobs-back").onclick = () => KB.router.back();
  $("open-jobs").onclick = () => KB.openJobs();
  KB.router.register("jobs", { key: () => "jobs", enter: openJobs, leave: closeJobs });
  poll();  // the sidebar badge
})();
