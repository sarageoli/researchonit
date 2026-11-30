(() => {
  const API = location.origin.startsWith("http") ? location.origin : "http://localhost:8000";
  const $ = (id) => document.getElementById(id);
  const app = $("app"), messagesEl = $("messages"), thread = $("thread"), input = $("input"), sendBtn = $("send");

  const ICONS = {
    send: sendBtn.innerHTML,
    stop: '<svg viewBox="0 0 24 24" fill="currentColor"><rect x="7" y="7" width="10" height="10" rx="2.5"/></svg>',
    sources: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M4 5h11a3 3 0 0 1 3 3v11H7a3 3 0 0 1-3-3z"/><path d="M8 9h6M8 13h6"/></svg>',
    copy: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><rect x="9" y="9" width="11" height="11" rx="2"/><path d="M5 15V5a1 1 0 0 1 1-1h9"/></svg>',
    retry: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M4 12a8 8 0 0 1 14-5.3L20 9M20 4v5h-5M20 12a8 8 0 0 1-14 5.3L4 15M4 20v-5h5"/></svg>',
  };
  // Example questions on the start page: the inventory profile's own
  // (example_questions in profiles/*.yaml), or these field-neutral ones.
  let CARDS = [
    ["Compare", "How do the approaches proposed in these papers compare?"],
    ["Complete list", "Which of the papers introduce a new dataset or benchmark?"],
    ["Method", "What are the main methods used across the corpus, and how are they evaluated?"],
    ["Gaps", "Which limitations and open problems do the papers report?"],
  ];
  const PLACEHOLDER = { chain: "Ask anything about your papers…", agent: "Explore the corpus — e.g. which papers study…" };

  const TASK = { chain: "answer", agent: "explore" };
  const state = {
    mode: "chain", scope: null, papers: [], turns: [], busy: false, controller: null,
    conversationId: null, conversations: [], maxConversations: 0,
    models: { answer: [], explore: [] }, model: null, notesFilter: "all",
  };
  const ICON_EDIT = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M4 20h4L19 9l-4-4L4 16z"/></svg>';
  const ICON_DELETE = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M5 7h14M10 7V4h4v3M7 7l1 13h8l1-13"/></svg>';

  /* ---------- helpers ---------- */
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  function toast(text) {
    const t = $("toast"); t.textContent = text; t.classList.add("show");
    clearTimeout(toast.timer); toast.timer = setTimeout(() => t.classList.remove("show"), 1800);
  }
  function citeChips(inner) {
    return inner.split(/\s*[,;]\s*/).map((part) => {
      const range = part.split(/\s*[–-]\s*/).map(Number);
      const nums = range.length === 2 && range[1] >= range[0] && range[1] - range[0] < 30
        ? Array.from({ length: range[1] - range[0] + 1 }, (_, i) => range[0] + i) : [Number(part)];
      return nums.filter((n) => n > 0).map((n) => `<button class="cite" data-cite="${n}" aria-label="Open source ${n}">${n}</button>`).join("");
    }).join("");
  }
  const slug = (text) => String(text).toLowerCase().replace(/<[^>]+>/g, "").replace(/&[a-z#0-9]+;/g, "")
    .replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "").slice(0, 80) || "section";
  let imageBase = "";
  if (window.marked) {
    marked.use({
      extensions: [{
        // Obsidian highlight: ==text==
        name: "mark", level: "inline",
        start(src) { const i = src.indexOf("=="); return i < 0 ? undefined : i; },
        tokenizer(src) {
          const m = /^==(?=\S)([\s\S]*?\S)==/.exec(src);
          if (m) return { type: "mark", raw: m[0], tokens: this.lexer.inlineTokens(m[1]) };
        },
        renderer(token) { return `<mark>${this.parser.parseInline(token.tokens)}</mark>`; },
      }],
      renderer: {
        heading(text, level) { return `<h${level} id="${slug(text)}">${text}</h${level}>\n`; },
        image(href, title, text) {
          // Obsidian size syntax: ![alt|400](src); relative paths resolve against imageBase.
          let alt = text || "", width = "";
          const sized = /^(.*)\|(\d{2,4})(?:x\d{2,4})?$/.exec(alt);
          if (sized) { alt = sized[1]; width = sized[2]; }
          let src = String(href || "").replace(/\\/g, "/");
          if (imageBase && src && !/^([a-z]+:|\/|#|data:)/i.test(src)) src = imageBase + src.split("/").map(encodeURIComponent).join("/");
          return `<img src="${esc(src)}" alt="${esc(alt)}"${width ? ` width="${width}"` : ""}${title ? ` title="${esc(title)}"` : ""} loading="lazy">`;
        },
      },
    });
  }
  function renderMarkdown(text, options = {}) {
    if (!window.marked || !window.DOMPurify) return `<p>${esc(text).replace(/\n/g, "<br>")}</p>`;
    imageBase = options.imageBase || "";
    let html = DOMPurify.sanitize(marked.parse(text || ""));
    imageBase = "";
    html = html.replace(/<table>/g, '<div class="table-wrap"><table>').replace(/<\/table>/g, "</table></div>");
    if (options.cites === false) return html;
    return html.replace(/>([^<]+)</g, (_, txt) =>
      ">" + txt.replace(/\[(\d+(?:\s*[,;–-]\s*\d+)*)\]/g, (__, inner) => citeChips(inner)) + "<");
  }
  function scrollToEnd(force) {
    const nearBottom = thread.scrollHeight - thread.scrollTop - thread.clientHeight < 160;
    if (force || nearBottom) thread.scrollTop = thread.scrollHeight;
  }
  function autoGrow() { input.style.height = "auto"; input.style.height = Math.min(input.scrollHeight, 180) + "px"; }
  function pagesLabel(pages) {
    if (!pages?.length) return "";
    const lo = Math.min(...pages), hi = Math.max(...pages);
    return lo === hi ? `p. ${lo}` : `pp. ${lo}–${hi}`;
  }
  function setTitle(text) {
    $("thread-title").textContent = text || "Research assistant";
    document.title = text ? `${text} · ResearchOnIt` : "ResearchOnIt";
  }

  /* ---------- theme ---------- */
  const prefersDark = matchMedia("(prefers-color-scheme: dark)").matches;
  try { const t = localStorage.getItem("kb-theme"); document.documentElement.dataset.theme = t || (prefersDark ? "dark" : "light"); } catch {}
  $("theme-toggle").onclick = () => {
    const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    try { localStorage.setItem("kb-theme", next); } catch {}
  };

  /* ---------- status & library ---------- */
  // The inventory profile (GET /api/profile): its categories name the
  // inventory in the UI, and its example questions fill the start page.
  async function loadProfile() {
    try {
      const res = await fetch(`${API}/api/profile`);
      if (!res.ok) return;
      const profile = await res.json();
      window.KB.profile = profile;
      if (profile.example_questions?.length) CARDS = profile.example_questions.slice(0, 4).map((e) => [e.label, e.question]);
      const list = profileCategories(profile);
      $("open-inventory").title = `Every item across the corpus: ${list}`;
      const uses = $("lib-inventory");
      uses.title = `Papers whose inventory lists this name (${list})`;
      uses.previousElementSibling.textContent = `Papers using an inventory item (${list})`;
      if (profile.example_name) uses.placeholder = `Uses… (e.g. ${profile.example_name})`;
      $("opt-facets-text").textContent = `extract ${list}`;
    } catch {}
  }
  // "benchmarks & datasets, attacks, defenses, metrics and baselines"
  function profileCategories(profile) {
    const labels = (profile?.facets || []).map((f) => f.label.toLowerCase());
    return labels.length > 1 ? `${labels.slice(0, -1).join(", ")} and ${labels.at(-1)}` : labels[0] || "the inventory categories";
  }

  async function loadStatus() {
    try {
      const h = await (await fetch(`${API}/health`)).json();
      $("status-dot").className = "dot ok";
      $("status-text").textContent = "API connected";
      $("status-text").title = `Default model: ${h.model}`;
    } catch {
      $("status-dot").className = "dot err";
      $("status-text").textContent = "API offline — run kb serve";
    }
  }
  // The paper list (for citations, the reader and the scope chip); the
  // Library page (library.js) shows and filters it.
  async function loadPapers() {
    try { state.papers = (await (await fetch(`${API}/api/papers`)).json()).papers || []; } catch { state.papers = []; }
    $("paper-count").textContent = state.papers.length;
    window.KB.refreshLibrary?.();
  }
  function renderLibrary() {}  // notes status changes are shown by the Library page on its next load

  /* ---------- mode & scope ---------- */
  function setMode(mode) {
    state.mode = mode;
    document.querySelectorAll("[data-mode]").forEach((x) => x.setAttribute("aria-pressed", String(x.dataset.mode === mode)));
    input.placeholder = PLACEHOLDER[mode];
    renderModels();
  }
  document.querySelectorAll("[data-mode]").forEach((b) => b.addEventListener("click", () => {
    setMode(b.dataset.mode); input.focus();
    if (state.conversationId) patchConversation(state.conversationId, { mode: state.mode, model: state.model });
  }));

  /* ---------- model menu ---------- */
  async function loadModels() {
    await Promise.all(Object.values(TASK).map(async (task) => {
      try { state.models[task] = (await (await fetch(`${API}/api/models?task=${task}`)).json()).models || []; }
      catch { state.models[task] = []; }
    }));
    renderModels();
  }
  function modelLabel(ref) {
    const all = [...state.models.answer, ...state.models.explore];
    return all.find((m) => m.ref === ref)?.label || String(ref || "").replace(/^\w+:/, "");
  }
  function renderModels() {
    const select = $("model-select");
    const options = state.models[TASK[state.mode]] || [];
    select.hidden = !options.length;
    const usable = (ref) => options.some((m) => m.ref === ref && m.available);
    if (!usable(state.model)) state.model = (options.find((m) => m.default && m.available) || options.find((m) => m.available))?.ref || null;
    select.innerHTML = options.map((m) => {
      const badge = [m.default && "default", m.preview && "preview", m.free && !m.preview && "free"].filter(Boolean).join(", ");
      const text = `${m.label}${badge ? ` (${badge})` : ""}${m.available ? "" : ` · ${m.reason}`}`;
      return `<option value="${esc(m.ref)}" ${m.available ? "" : "disabled"} ${m.ref === state.model ? "selected" : ""} title="${esc(m.note || "")}">${esc(text)}</option>`;
    }).join("");
    select.title = options.find((m) => m.ref === state.model)?.note || "Model for this conversation";
  }
  $("model-select").addEventListener("change", (e) => {
    state.model = e.target.value;
    renderModels();
    if (state.conversationId) patchConversation(state.conversationId, { model: state.model });
  });
  // Scope: one paper {doc_id, title} or several {doc_ids, title} (from the Library).
  function setScope(paper) {
    state.scope = !paper ? null : paper.doc_ids ? { doc_ids: paper.doc_ids, title: paper.title }
      : { doc_id: paper.doc_id, title: paper.title };
    $("scope-chip").hidden = !paper;
    $("scope-title").textContent = paper ? paper.title : "";
    $("scope-chip").title = paper ? `Questions target: ${paper.title}` : "";
  }
  $("scope-clear").onclick = () => {
    setScope(null); input.focus();
    if (state.conversationId) patchConversation(state.conversationId, { scope: null });
  };

  /* ---------- drawer ---------- */
  function openDrawer(title, html) {
    $("drawer-title").textContent = title;
    $("drawer-body").innerHTML = html;
    $("drawer-body").scrollTop = 0;
    app.classList.add("drawer-open");
  }
  function closeDrawer() { app.classList.remove("drawer-open"); }
  $("drawer-close").onclick = closeDrawer;

  function sourceCard(s) {
    const meta = [s.year, s.section, pagesLabel(s.pages)].filter(Boolean).map(esc).join(" · ");
    return `<article class="source" id="src-${s.n}">
      <div class="source-top">
        <span class="cite source-num">${s.n}</span>
        <div><div class="source-title">${esc(s.title)}</div><div class="source-meta">${meta}</div></div>
      </div>
      <div class="source-text">${esc(s.text || "")}</div>
      <div class="source-actions">
        ${s.text ? `<button class="mini" data-toggle-src>Show excerpt</button>` : ""}
        <button class="mini" data-open-paper="${esc(s.doc_id)}">Open paper</button>
        ${s.pdf_path ? `<button class="mini" data-copy="${esc(s.pdf_path)}" title="${esc(s.pdf_path)}">Copy PDF path</button>` : ""}
      </div>
    </article>`;
  }
  function showSources(turn, focus) {
    const sources = turn?.sources || [];
    openDrawer("Sources", sources.length ? sources.map(sourceCard).join("") : `<p class="hint">This answer cites no sources.</p>`);
    const el = focus && $(`src-${focus}`);
    if (el) {
      el.classList.add("open", "flash");
      const toggle = el.querySelector("[data-toggle-src]"); if (toggle) toggle.textContent = "Hide excerpt";
      el.scrollIntoView({ block: "center" });
      setTimeout(() => el.classList.remove("flash"), 1400);
    }
  }
  $("drawer-body").addEventListener("click", (e) => {
    const toggle = e.target.closest("[data-toggle-src]");
    if (toggle) {
      const card = toggle.closest(".source"); card.classList.toggle("open");
      toggle.textContent = card.classList.contains("open") ? "Hide excerpt" : "Show excerpt"; return;
    }
    const open = e.target.closest("[data-open-paper]");
    if (open) return window.KB.openPaper(open.dataset.openPaper, open.closest(".source")?.querySelector(".source-title"));
    const copy = e.target.closest("[data-copy]");
    if (copy) { navigator.clipboard?.writeText(copy.dataset.copy); return toast("PDF path copied"); }
  });

  /* ---------- shared with reader.js ---------- */
  window.KB = {
    API, esc, toast, renderMarkdown, slug, state, profile: null,
    profileCategories: () => profileCategories(window.KB.profile),
    openDrawer(title, html) { openDrawer(title, html); },
    closeDrawer() { closeDrawer(); },
    setScope(paper) { setScope(paper); },
    focusInput() { input.focus(); },
    prefill(text) { input.value = text; autoGrow(); input.focus(); input.setSelectionRange(text.length, text.length); },
    findPaper: (docId) => state.papers.find((p) => p.doc_id === docId),
    reloadPapers: () => loadPapers(),  // after ingest.js adds a paper
    setNotes(docId, notes) {  // called by reader.js after a save
      const paper = state.papers.find((p) => p.doc_id === docId);
      if (paper && paper.notes !== notes) { paper.notes = notes; renderLibrary(); }
    },
  };

  /* ---------- conversation ---------- */
  function renderEmpty() {
    setTitle("");
    const hour = new Date().getHours();
    const greeting = hour < 12 ? "Good morning" : hour < 18 ? "Good afternoon" : "Good evening";
    messagesEl.innerHTML = `
      <section class="empty">
        <div class="hello">${greeting} — ${state.papers.length || "your"} papers indexed</div>
        <h2>What should we <span class="hl hl-apricot">find out</span><br>in the <span class="hl hl-peri">literature</span> today?</h2>
        <p>Every answer is grounded in your papers, with numbered citations you can open and verify.</p>
        ${window.KB.guideBanner?.() || ""}
        <div class="cards">${CARDS.map(([tag, q], i) =>
          `<button class="card c${i + 1}" data-q="${esc(q)}"><span class="tag">${tag}</span><span>${esc(q)}</span></button>`).join("")}</div>
      </section>`;
  }
  function referencesText(turn) {
    if (!turn.sources?.length) return "";
    return "\n\nReferences\n" + turn.sources.map((s) => `[${s.n}] ${s.citation || s.title}`).join("\n");
  }
  messagesEl.addEventListener("click", (e) => {
    const card = e.target.closest(".card");
    if (card) { input.value = card.dataset.q; autoGrow(); return send(); }
    const msg = e.target.closest(".msg.assistant"); if (!msg) return;
    const turn = state.turns[Number(msg.dataset.turn)];
    const cite = e.target.closest(".cite[data-cite]");
    if (cite) return showSources(turn, Number(cite.dataset.cite));
    const act = e.target.closest("[data-act]"); if (!act) return;
    if (act.dataset.act === "sources") showSources(turn);
    if (act.dataset.act === "copy") { navigator.clipboard?.writeText(turn.answer + referencesText(turn)); toast("Copied with references"); }
    if (act.dataset.act === "retry" && !state.busy) { input.value = turn.question; autoGrow(); send(); }
    if (act.dataset.act === "inventory") window.KB.openInventory(turn.facet);
  });

  function addUser(text) {
    const el = document.createElement("div");
    el.className = "msg user";
    el.innerHTML = `<div class="bubble">${esc(text)}</div>`;
    messagesEl.appendChild(el);
  }
  function addAssistant(index) {
    const el = document.createElement("div");
    el.className = "msg assistant"; el.dataset.turn = index;
    el.innerHTML = `<div class="md answer"></div><div class="answer-actions" hidden></div>`;
    messagesEl.appendChild(el);
    return el;
  }
  function finishAssistant(el, turn) {
    const answer = el.querySelector(".answer");
    answer.classList.remove("caret");
    answer.innerHTML = renderMarkdown(turn.answer);
    const actions = el.querySelector(".answer-actions");
    actions.hidden = false;
    const n = turn.sources?.length || 0;
    actions.innerHTML = `
      <button class="act sources" data-act="sources">${ICONS.sources}${n} source${n === 1 ? "" : "s"}</button>
      <button class="act" data-act="copy">${ICONS.copy}Copy</button>
      <button class="act" data-act="retry">${ICONS.retry}Try again</button>
      ${ROUTE_BADGE[turn.route] ? ROUTE_BADGE[turn.route](turn) : ""}
      ${turn.model ? `<span class="via${turn.fallback ? " fallback" : ""}" title="${esc(turn.fallback
        ? `The selected model was unavailable; ${turn.model} answered instead.` : turn.model)}">${esc(turn.fallback
        ? `via ${turn.model} (fallback)` : `via ${modelLabel(turn.model)}`)}</span>` : ""}`;
    if (turn.invalid?.length) el.insertAdjacentHTML("beforeend",
      `<div class="notice">Cites sources that were not retrieved: ${turn.invalid.map((x) => `[${x}]`).join(", ")}. Treat those claims with care.</div>`);
  }
  // How the answer was grounded: the complete inventory, or a sample of papers.
  const ROUTE_BADGE = {
    inventory: (t) => `<button class="route-badge inventory" data-act="inventory" title="Answered from the complete corpus inventory (every paper), not from a top-k search. Click to open the table.">Complete inventory${t.facet ? ` · ${esc(t.facet)}` : ""}${t.role ? ` · ${esc(t.role)}` : ""}</button>`,
    broad: () => `<span class="route-badge broad" title="A list question without an inventory category: one passage from each of up to 30 papers. It may be incomplete.">Sampled list · may be incomplete</span>`,
  };
  function setBusy(busy) {
    state.busy = busy;
    sendBtn.innerHTML = busy ? ICONS.stop : ICONS.send;
    sendBtn.setAttribute("aria-label", busy ? "Stop generating" : "Send");
  }

  async function send() {
    if (state.busy) { state.controller?.abort(); return; }
    const question = input.value.trim();
    if (!question) return;
    if (messagesEl.querySelector(".empty")) { messagesEl.innerHTML = ""; setTitle(question); }
    input.value = ""; autoGrow();
    addUser(question);
    const turn = { question, answer: "", sources: [], invalid: [] };
    const el = addAssistant(state.turns.push(turn) - 1);
    const answerEl = el.querySelector(".answer");
    answerEl.innerHTML = `<div class="status-line"><span class="dots"><i></i><i></i><i></i></span>${state.mode === "agent"
      ? "Exploring the corpus — finding papers and gathering evidence…" : "Searching papers…"}</div>`;
    scrollToEnd(true);
    setBusy(true);
    state.controller = new AbortController();

    let raf = 0;
    const paint = () => { raf = 0; answerEl.innerHTML = renderMarkdown(turn.answer); answerEl.classList.add("caret"); scrollToEnd(); };
    try {
      const res = await fetch(`${API}/api/chat/stream`, {
        method: "POST", headers: { "Content-Type": "application/json" }, signal: state.controller.signal,
        body: JSON.stringify({ query: question, pipeline: state.mode, include_history: true,
          papers: state.scope ? (state.scope.doc_ids || [state.scope.doc_id]) : undefined, scope: state.scope,
          conversation_id: state.conversationId, model: state.model || undefined }),
      });
      if (!res.ok || !res.body) {
        const detail = await res.json().catch(() => ({}));
        throw new Error(detail.error || `Server error ${res.status}`);
      }
      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        let nl;
        while ((nl = buffer.indexOf("\n")) >= 0) {
          const line = buffer.slice(0, nl).trim(); buffer = buffer.slice(nl + 1);
          if (!line) continue;
          const ev = JSON.parse(line);
          if (ev.event === "start" && ev.conversation_id && !state.conversationId) {
            state.conversationId = ev.conversation_id; window.KB.router.replace("chat", { id: ev.conversation_id });
          }
          else if (ev.event === "token") { turn.answer += ev.text; if (!raf) raf = requestAnimationFrame(paint); }
          else if (ev.event === "response") {
            Object.assign(turn, { answer: ev.text, sources: ev.sources || [], invalid: ev.invalid_citations || [],
              fallback: !!ev.fallback, model: ev.fallback ? ev.model : ev.model_ref,
              route: ev.route || "", facet: ev.facet || "", role: ev.role || "" });
            if (ev.conversation) upsertConversation(ev.conversation);
          }
          else if (ev.event === "error") throw new Error(ev.message);
        }
      }
      if (raf) cancelAnimationFrame(raf);
      finishAssistant(el, turn);
    } catch (err) {
      if (raf) cancelAnimationFrame(raf);
      const aborted = err.name === "AbortError";
      if (!turn.answer) turn.answer = aborted ? "_Stopped._" : "";
      finishAssistant(el, turn);
      if (!aborted) el.insertAdjacentHTML("beforeend", `<div class="notice">${esc(err.message || "Request failed")}</div>`);
    } finally {
      setBusy(false); scrollToEnd(); input.focus();
    }
  }

  $("composer").addEventListener("submit", (e) => { e.preventDefault(); send(); });
  input.addEventListener("input", autoGrow);
  input.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); send(); }
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") { closeDrawer(); app.classList.remove("nav-open"); }
    if (e.key === "/" && !["INPUT", "TEXTAREA"].includes(document.activeElement?.tagName)) { e.preventDefault(); input.focus(); }
  });

  function resetThread() {
    if (state.busy) state.controller?.abort();
    state.turns = []; messagesEl.innerHTML = ""; closeDrawer();
  }
  function newChat() {
    resetThread();
    state.conversationId = null;
    setScope(null); renderEmpty(); renderConversations(); input.focus();
  }
  $("new-chat").onclick = () => {
    app.classList.remove("nav-open");
    const at = window.KB.router.current();
    if (at?.name === "chat" && !at.params.id) { newChat(); return; }  // already on a new conversation: just clear it
    window.KB.go("/");
  };
  $("menu-btn").onclick = () => app.classList.add("nav-open");
  $("backdrop").onclick = () => app.classList.remove("nav-open");

  $("export-btn").onclick = () => {
    if (!state.turns.length) return toast("Nothing to export yet");
    const md = state.turns.map((t) => `## ${t.question}\n\n${t.answer}${referencesText(t)}`).join("\n\n---\n\n");
    const blob = new Blob([`# Research notes — ${new Date().toLocaleString()}\n\n${md}\n`], { type: "text/markdown" });
    const a = Object.assign(document.createElement("a"), { href: URL.createObjectURL(blob), download: `kb-notes-${Date.now()}.md` });
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  };

  /* ---------- saved conversations ---------- */
  window.KB.chatPath = () => (state.conversationId ? `/c/${state.conversationId}` : "/");

  async function loadConversations() {
    try {
      const data = await (await fetch(`${API}/api/conversations`)).json();
      state.conversations = data.conversations || [];
      state.maxConversations = data.max_conversations || 0;
    } catch { state.conversations = []; }
    renderConversations();
  }
  function upsertConversation(entry) {
    state.conversations = [entry, ...state.conversations.filter((c) => c.id !== entry.id)];
    if (state.maxConversations) state.conversations = state.conversations.slice(0, state.maxConversations);
    renderConversations();
  }
  async function patchConversation(id, changes) {
    try {
      const res = await fetch(`${API}/api/conversations/${id}`, {
        method: "PATCH", headers: { "Content-Type": "application/json" }, body: JSON.stringify(changes) });
      if (res.ok) upsertConversation((await res.json()).conversation);
    } catch {}
  }
  function groupOf(iso) {
    const today = new Date(); today.setHours(0, 0, 0, 0);
    const then = new Date(iso);
    if (then >= today) return "Today";
    if (then >= today - 7 * 864e5) return "Previous 7 days";
    return "Older";
  }
  function renderConversations() {
    const list = [...state.conversations].sort((a, b) => b.updated_at.localeCompare(a.updated_at));
    let html = "", group = "";
    for (const c of list) {
      const g = groupOf(c.updated_at);
      if (g !== group) { group = g; html += `<div class="recent-group">${g}</div>`; }
      html += `<div class="chat-item ${c.id === state.conversationId ? "active" : ""}" data-chat="${c.id}">
        <button class="chat-open" title="${esc(c.title)}">${esc(c.title)}</button>
        <button class="chat-act" data-chat-act="rename" aria-label="Rename conversation" title="Rename">${ICON_EDIT}</button>
        <button class="chat-act" data-chat-act="delete" aria-label="Delete conversation" title="Delete">${ICON_DELETE}</button>
      </div>`;
    }
    $("recent").innerHTML = html || `<p class="recent-empty">Your conversations will appear here.</p>`;
    $("chat-count").textContent = list.length;
    $("recent-cap").textContent = state.maxConversations ? `Keeping the ${state.maxConversations} most recent chats` : "";
  }
  $("recent").addEventListener("click", async (e) => {
    const item = e.target.closest("[data-chat]"); if (!item) return;
    const id = item.dataset.chat, act = e.target.closest("[data-chat-act]")?.dataset.chatAct;
    if (act === "delete") {
      const chat = state.conversations.find((c) => c.id === id);
      if (!confirm(`Delete "${chat?.title || "this conversation"}"?`)) return;
      await fetch(`${API}/api/conversations/${id}`, { method: "DELETE" }).catch(() => {});
      state.conversations = state.conversations.filter((c) => c.id !== id);
      if (id === state.conversationId) { newChat(); window.KB.router.replace("chat", { id: null }); }
      else renderConversations();
    } else if (act === "rename") {
      startRename(item, id);
    } else if (e.target.closest(".chat-open")) {
      app.classList.remove("nav-open");
      window.KB.go(`/c/${id}`);
    }
  });
  function startRename(item, id) {
    const chat = state.conversations.find((c) => c.id === id); if (!chat) return;
    const field = document.createElement("input");
    field.className = "chat-rename"; field.value = chat.title; field.setAttribute("aria-label", "Conversation title");
    item.replaceChildren(field);
    field.focus(); field.select();
    let done = false;
    const finish = (save) => {
      if (done) return; done = true;
      const title = field.value.trim();
      if (save && title && title !== chat.title) {
        patchConversation(id, { title });
        if (id === state.conversationId) setTitle(title);
      } else renderConversations();
    };
    field.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter") { ev.preventDefault(); finish(true); }
      if (ev.key === "Escape") { ev.stopPropagation(); finish(false); }
    });
    field.addEventListener("blur", () => finish(true));
  }

  async function openConversation(id) {
    let chat;
    try {
      const res = await fetch(`${API}/api/conversations/${id}`);
      if (!res.ok) throw new Error();
      chat = (await res.json()).conversation;
    } catch {
      toast("That conversation no longer exists");
      newChat();
      window.KB.router.replace("chat", { id: null });
      return;
    }
    resetThread();
    state.conversationId = id;
    if (chat.model) state.model = chat.model;
    setMode(chat.mode === "agent" ? "agent" : "chain");
    setScope(chat.scope?.doc_ids ? chat.scope
      : chat.scope?.doc_id ? (window.KB.findPaper(chat.scope.doc_id) || chat.scope) : null);
    const msgs = chat.messages || [];
    for (let i = 0; i < msgs.length; i++) {
      if (msgs[i].role !== "user" || msgs[i + 1]?.role !== "assistant") continue;
      const reply = msgs[i + 1];
      const turn = { question: msgs[i].content, answer: reply.content, sources: reply.sources || [], invalid: [] };
      addUser(turn.question);
      finishAssistant(addAssistant(state.turns.push(turn) - 1), turn);
    }
    if (state.turns.length) setTitle(chat.title); else renderEmpty();
    renderConversations();
    scrollToEnd(true);
    input.focus();
  }
  /* ---------- chat page (router.js) ---------- */
  // The thread is only hidden while another page is shown, so its scroll
  // position survives; it is rebuilt only when the conversation changes.
  const chatPage = {
    key: (params) => params.id || "new",
    enter(params) {
      if (params.id && params.id !== state.conversationId) return openConversation(params.id);
      if (!params.id && (state.conversationId || state.turns.length)) newChat();
      if (!state.turns.length && !messagesEl.querySelector(".empty")) renderEmpty();
      document.title = state.turns.length ? `${$("thread-title").textContent} · ResearchOnIt` : "ResearchOnIt";
      renderConversations();
      requestAnimationFrame(() => input.focus({ preventScroll: true }));
    },
    leave: () => true,
  };

  (async () => {
    loadModels();  // the model menu fills in when ready; nothing waits for it
    await Promise.all([loadStatus(), loadPapers(), loadConversations(), loadProfile()]);
    window.KB.router.register("chat", chatPage);
    await window.KB.router.start();
    if (!state.turns.length && !messagesEl.querySelector(".empty")) renderEmpty();
    if (window.KB.router.current()?.name === "chat") { scrollToEnd(true); input.focus(); }
  })();
})();
