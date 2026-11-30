/* Guide: what the assistant can do and how to get the most out of it (drawer panel). */
(() => {
  const KB = window.KB;
  if (!KB) return;
  const { API, esc } = KB;
  const $ = (id) => document.getElementById(id);
  const SEEN = "kb-guide-seen-v1";
  const seen = () => { try { return localStorage.getItem(SEEN) === "1"; } catch { return true; } };
  const markSeen = () => { try { localStorage.setItem(SEEN, "1"); } catch {} };

  // Live numbers so the guide describes this corpus, not a generic one.
  async function stats() {
    const out = { papers: KB.state.papers.length, edited: KB.state.papers.filter((p) => p.notes === "edited").length,
      maxChats: KB.state.maxConversations, coverage: null, counts: null, model: "" };
    try {
      const inv = await (await fetch(`${API}/api/inventory?q=__none__`)).json();
      out.coverage = inv.coverage; out.counts = inv.counts;
    } catch {}
    try { out.model = (await (await fetch(`${API}/health`)).json()).model.replace(/^\w+:/, ""); } catch {}
    return out;
  }

  const ask = (q) => `<button class="guide-q" data-guide-q="${esc(q)}">${esc(q)}</button>`;
  const kbd = (k) => k.split("+").map((x) => `<kbd>${esc(x)}</kbd>`).join("+");

  function render(s) {
    const cov = s.coverage;
    // The inventory categories and examples come from the profile (profiles/*.yaml).
    const profile = KB.profile || { facets: [], example_questions: [] };
    const categories = KB.profileCategories();
    const facets = profile.facets || [];
    const examples = (profile.example_questions || []).map((e) => e.question);
    const firstFacet = facets[0] || { id: "benchmarks", label: "benchmarks" };
    const firstLabel = firstFacet.label.toLowerCase();
    const itemName = profile.example_name || "a name";
    const scoped = examples[0] || "What problem does this paper address, and how is it evaluated?";
    const firstItem = firstLabel.split(/[\s&,/]+/)[0].replace(/s$/, "");  // "Benchmarks & datasets" -> "benchmark"
    const listQs = [`Which of the papers present a new ${firstItem}?`,
      ...facets.slice(1, 3).map((f, i) => i === 0 ? `List all the ${f.label.toLowerCase()}` : `How many ${f.label.toLowerCase()} are covered across the corpus?`)];
    const invLine = cov && cov.extracted
      ? `Built from <b>${cov.extracted}/${cov.total}</b> papers: ${Object.entries(s.counts || {}).map(([f, n]) => `${n} ${esc(f)}`).join(", ")}.`
      : `Not built yet: run <code>uv run python -m scripts.facets</code> once.`;
    return `<div class="guide">
      <p class="guide-lead">Everything here is grounded in your ${s.papers || ""} papers: answers cite numbered sources you can open and check.</p>

      <section>
        <h3><span class="g-num">1</span>Ask a question</h3>
        <ul>
          <li><span class="g-chip">⚡ Answer</span> one search, one cited answer. Fast; best for focused questions.</li>
          <li><span class="g-chip">◎ Explore</span> an agent that finds papers, reads their sections and gathers evidence over several steps. Slower; best for open or cross-paper questions.</li>
          <li>Click a <span class="cite">1</span> number to see the exact passage; <b>Sources</b> lists them all, <b>Copy</b> includes the references.</li>
          <li><b>Focus on one paper:</b> open it from the Library and click <b>Ask about it</b>. The whole article is sent, not fragments, so details and tables are not missed. Clear the focus with × on the chip.</li>
          <li><b>Focus on several papers:</b> select them in the Library and click <b>Ask about these</b>.</li>
        </ul>
        <div class="guide-try">${ask(scoped)}</div>
      </section>

      <section>
        <h3><span class="g-num">2</span>Complete lists, not samples</h3>
        <p>A normal answer reads the best ~8 passages, so “list all …” would be incomplete. For <b>${esc(categories)}</b> (the categories of the <i>${esc(profile.label || "inventory")}</i> profile, which you can change in Settings) the assistant answers from the <b>corpus inventory</b> instead: every paper, every entry, each with a verbatim quote checked against the article.</p>
        <p class="guide-note">${invLine}</p>
        <ul>
          <li>Use words like <i>all, list, how many, available, across</i>, or ask about the papers: <i>which of the papers…</i>, <i>papers that…</i></li>
          <li>Role words narrow it: <i>new / introduce / propose / present</i> → only papers that <b>introduce</b> one; <i>evaluate / use / tested on</i> → papers that <b>use</b> one.</li>
          <li>Look for the badge under the answer:
            <span class="route-badge inventory">Complete inventory</span> = exhaustive, with coverage stated;
            <span class="route-badge broad">Sampled list · may be incomplete</span> = a list question outside those categories (one passage from each of up to 30 papers).</li>
          <li>Items marked <i>unverified</i> had a quote not found word-for-word: usually right, but check the paper.</li>
          <li>Naming one specific item (“which papers use ${esc(itemName)}?”) uses normal search; for the full list open the <b>Inventory</b> and filter by its name.</li>
        </ul>
        <div class="guide-try">${listQs.map(ask).join("")}</div>
      </section>

      <section>
        <h3><span class="g-num">3</span>Inventory page</h3>
        <p>Sidebar → <b>Inventory</b>: one table per category with how many papers use each entry. Expand a row for each paper's role and quote, click a paper to open it, export <b>CSV</b> (Excel) or <b>Markdown</b> for your review, or <b>Ask about these</b>. Similar names (e.g. <i>GSM8K</i> / <i>Grade School Math 8K</i>) are grouped; add your own merges in <code>static/json/facet_aliases.json</code>.</p>
        <div class="guide-try"><button class="guide-q" data-guide-action="inventory">Open the inventory</button></div>
      </section>

      <section>
        <h3><span class="g-num">4</span>Models</h3>
        <ul>
          <li>The menu next to Answer / Explore picks the model for this conversation${s.model ? ` (default: <b>${esc(s.model)}</b>)` : ""}. <i>free</i> = free tier, <i>preview</i> = tight quota; greyed out = missing API key.</li>
          <li>When a model is rate-limited another one takes over automatically; the answer then says <span class="via fallback">via … (fallback)</span>.</li>
          <li>Rule of thumb: Flash for everyday use, Flash-Lite when quota runs out, Pro for hard comparisons, Nemotron for a non-Google second opinion. Explore only offers models with reliable tool calling.</li>
        </ul>
      </section>

      <section>
        <h3><span class="g-num">5</span>Read and annotate papers</h3>
        <ul>
          <li>Library tags: <span class="g-tag edited">edited</span> your note is in the paper repository (${s.edited} papers), <span class="g-tag draft">draft</span> only the generated summary. Filter with <b>Noted / Draft only</b> in the Library.</li>
          <li>The reader shows the full article (figures, tables, contents, PDF) beside the summary. Layouts: <b>Article / Split / Summary</b>.</li>
          <li>Editor modes: <b>Edit</b>, <b>Live</b> (Markdown and preview side by side, aligned at headings) and <b>Preview</b>. Obsidian syntax works: <code>==highlight==</code>, <code>![alt|400](img/…)</code>; paste or drop images.</li>
          <li>Select text in the article → <b>Quote in summary</b> inserts it with its section.</li>
          <li>${kbd("Ctrl+S")} saves to the paper repository. If the file changed elsewhere (e.g. Obsidian) you choose which version to keep; unsaved text survives as a local draft.</li>
        </ul>
      </section>

      <section>
        <h3><span class="g-num">6</span>Conversations</h3>
        <ul>
          <li><b>Recent</b> keeps your chats with their mode, paper focus and model${s.maxChats ? ` (the ${s.maxChats} most recent)` : ""}; rename or delete them on hover.</li>
          <li>Every page has its own address: the browser's <b>Back</b> and <b>Forward</b> work, reloading keeps you where you were, and you can bookmark a chat, a paper (with its summary tab) or an inventory tab. ${kbd("Esc")} goes back one page.</li>
          <li>Follow-up questions use the last few turns, so long chats stay fast and cheap.</li>
          <li><b>Export</b> saves the conversation as Markdown with references.</li>
        </ul>
      </section>

      <section>
        <h3><span class="g-num">7</span>Shortcuts</h3>
        <ul class="guide-keys">
          <li>${kbd("/")} focus the question box</li>
          <li>${kbd("Enter")} send · ${kbd("Shift+Enter")} new line</li>
          <li>${kbd("Esc")} close panels</li>
          <li>Editor: ${kbd("Ctrl+B")} ${kbd("Ctrl+I")} ${kbd("Ctrl+H")} bold, italic, highlight · ${kbd("Ctrl+S")} save</li>
        </ul>
      </section>

      <section>
        <h3><span class="g-num">8</span>Adding papers</h3>
        <p>Sidebar → <b>Add papers</b>: paste a link (PDF, arXiv, OpenReview, ACL or a publisher page) or <b>drop PDFs anywhere</b> in the app, pick what to run (embedding, summary kinds and model, inventory, figures, OCR) and follow each paper's progress. Papers are processed in parallel, within what this computer can take; <b>Jobs</b> shows every job, what each is waiting for, and how busy the machine is. Finished papers appear in the Library; <b>Open paper</b> jumps to the reader. To summarize or re-extract many papers at once, select them in the Library.</p>
        <p>From the terminal: put PDFs in <code>bib/articles</code> and run <code>uv run main.py</code> (add <code>--summarize</code> for a summary). New papers are parsed, embedded and added to the inventory automatically (one model call each; <code>--no-facets</code> skips it); reload this page to see them. The terminal assistant is <code>uv run scripts/rag.py</code>; <code>/inventory ${esc(firstFacet.id)}</code> prints a full list there.</p>
      </section>
    </div>`;
  }

  async function openGuide() {
    markSeen();
    document.querySelector(".guide-banner")?.remove();
    KB.openDrawer("Guide", `<div class="status-line"><span class="dots"><i></i><i></i><i></i></span>Loading…</div>`);
    $("drawer-body").innerHTML = render(await stats());
  }

  $("drawer-body").addEventListener("click", (e) => {
    const q = e.target.closest("[data-guide-q]");
    if (q) { KB.closeDrawer(); KB.prefill(q.dataset.guideQ); return; }
    if (e.target.closest('[data-guide-action="inventory"]')) { KB.closeDrawer(); KB.openInventory?.(); }
  });
  $("guide-btn").onclick = openGuide;

  // First visit: a small pointer on the empty screen (dismissed once opened or closed).
  KB.guideBanner = () => {
    if (seen()) return "";
    return `<div class="guide-banner"><span><b>New here?</b> See what the assistant can do: complete lists, paper focus, models, notes.</span>
      <button data-guide-open>Open the guide</button><button class="x" data-guide-dismiss aria-label="Dismiss">×</button></div>`;
  };
  document.getElementById("messages").addEventListener("click", (e) => {
    if (e.target.closest("[data-guide-open]")) openGuide();
    if (e.target.closest("[data-guide-dismiss]")) { markSeen(); e.target.closest(".guide-banner").remove(); }
  });
  KB.openGuide = openGuide;
})();
