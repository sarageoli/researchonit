/* Corpus inventory: every item of the profile's categories (e.g. benchmarks,
   attacks, defenses, metrics, baselines) across all papers. */
(() => {
  const KB = window.KB;
  if (!KB) return;
  const { API, esc } = KB;
  const $ = (id) => document.getElementById(id);
  const main = $("main"), view = $("inventory"), body = $("inv-body");

  const store = {
    get(key) { try { return JSON.parse(localStorage.getItem(key)); } catch { return null; } },
    set(key, value) { try { localStorage.setItem(key, JSON.stringify(value)); } catch {} },
  };
  const inv = { facet: store.get("kb-inv-facet") || "", sort: store.get("kb-inv-sort") || "papers",
    query: "", data: null, loaded: "", scroll: 0, open: new Set(), timer: 0, request: 0 };
  const scroller = view.querySelector(".pane-scroll");
  const loadedKey = () => `${inv.facet}|${inv.query}`;

  /* Opened by the router (#/inventory/<facet>?q=). Coming back with the same
     tab and filter reuses the list as it was: rows, expansions and scroll. */
  function openInventory({ facet = "", q = "" } = {}) {
    if (facet) inv.facet = facet;
    inv.query = q || "";
    $("inv-filter").value = inv.query;
    main.classList.add("inventory-open");
    view.hidden = false;
    document.title = "Inventory · ResearchOnIt";
    $("inv-back-label").textContent = KB.router.backLabel();
    let loading = null;
    if (inv.data && inv.loaded === loadedKey()) {
      requestAnimationFrame(() => { scroller.scrollTop = inv.scroll; });
    } else {
      inv.open.clear();
      loading = load();
    }
    syncAddress();
    return loading;  // the page change waits briefly for it (router.js)
  }
  function closeInventory() {
    inv.scroll = scroller.scrollTop;
    main.classList.remove("inventory-open");
    view.hidden = true;
    document.title = "ResearchOnIt";
    return true;
  }
  const syncAddress = () => KB.router.replace("inventory", { facet: inv.facet, q: inv.query });

  async function load() {
    const ticket = ++inv.request;
    body.innerHTML = `<div class="status-line"><span class="dots"><i></i><i></i><i></i></span>Loading inventory…</div>`;
    try {
      // A tab remembered from another profile is not a category here: open the first one.
      const ids = (KB.profile?.facets || []).map((f) => f.id);
      if (ids.length && !ids.includes(inv.facet)) inv.facet = ids[0];
      const params = new URLSearchParams({ facet: inv.facet, q: inv.query });
      const res = await fetch(`${API}/api/inventory?${params}`);
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Inventory not available");
      if (ticket !== inv.request) return;  // a newer request is on its way
      if (data.facet && data.facet !== inv.facet) { inv.facet = data.facet; syncAddress(); }
      inv.data = data;
      inv.loaded = loadedKey();
      render();
    } catch (err) {
      body.innerHTML = `<p class="hint">${esc(err.message)}</p>`;
    }
  }

  function render() {
    const { data } = inv;
    const cov = data.coverage;
    $("inv-tabs").innerHTML = data.facets.map((f) =>
      `<button data-facet="${f.id}" aria-pressed="${f.id === inv.facet}">${esc(f.label)} <span>${data.counts[f.id] ?? 0}</span></button>`).join("");
    const setAside = Object.values(cov.excluded || {}).reduce((a, b) => a + b, 0);
    $("inv-coverage").textContent = cov.extracted
      ? `${cov.extracted}/${cov.total} papers extracted${cov.missing.length ? `, ${cov.missing.length} still missing` : ""}`
        + (setAside ? `. ${setAside} items set aside by the ${cov.profile || ""} profile.` : ".")
      : "";
    $("inv-coverage").title = [cov.missing.length ? `Not extracted yet: ${cov.missing.join(", ")}` : "",
      setAside ? "Set aside: names the profile excludes from a category (its exclude lists, e.g. evaluated LLMs among baselines)." : ""]
      .filter(Boolean).join("\n");
    const base = `${API}/api/inventory/export?${new URLSearchParams({ facet: inv.facet, q: inv.query })}`;
    $("inv-csv").href = `${base}&format=csv`;
    $("inv-md").href = `${base}&format=md`;

    if (!cov.extracted) {
      body.innerHTML = `<div class="inv-empty"><h3>The inventory is empty</h3>
        <p>Extract the facets once (one call per paper, resumable):</p>
        <pre><code>uv run python -m scripts.facets</code></pre></div>`;
      return;
    }
    const rows = [...data.entries].sort(inv.sort === "name"
      ? (a, b) => a.name.localeCompare(b.name, undefined, { sensitivity: "base" })
      : (a, b) => b.count - a.count || a.name.localeCompare(b.name, undefined, { sensitivity: "base" }));
    if (!rows.length) {
      body.innerHTML = inv.query ? `<p class="hint">Nothing matches “${esc(inv.query)}”.</p>`
        : `<p class="hint">No entries in this category yet. If you just switched the inventory profile, extract the inventory
            again: Library → select all → <b>Re-extract inventory</b> (or <code>uv run kb jobs run all --action facets</code>).</p>`;
      return;
    }
    body.innerHTML = `<p class="inv-total">${rows.length} ${rows.length === 1 ? "entry" : "entries"}</p>
      <div class="inv-list">${rows.map(row).join("")}</div>`;
  }

  // How the evidence was checked against the paper's text.
  const CHECK = {
    name_in_quote: ["", "The quote is in the paper and names the item"],
    quote: ["quote only", "The quote is in the paper but does not name the item"],
    scan: ["passing mention", "Found by the name scan: the paper only mentions it"],
    none: ["unverified", "The quote was not found verbatim in the article text"],
  };
  const rolesOf = (p) => (p.roles && p.roles.length ? p.roles : [p.role]).join(", ");
  function row(entry) {
    const open = inv.open.has(entry.key);
    const chips = entry.papers.map((p) =>
      `<button class="inv-paper${p.verified ? "" : " unverified"}" data-open-paper="${esc(p.doc_id)}"
        title="${esc(`${p.title} (${p.year || "n.d."}), ${rolesOf(p)}. ${CHECK[p.check || (p.verified ? "quote" : "none")][1]}`)}">${esc(shortTitle(p.title))}</button>`).join("");
    const details = open ? `<ul class="inv-evidence">${entry.papers.map((p) => {
      const [flag, why] = CHECK[p.check || (p.verified ? "quote" : "none")];
      return `
        <li class="${p.verified ? "" : "unverified"}">
          <div class="inv-ev-head"><button class="link" data-open-paper="${esc(p.doc_id)}">${esc(p.title)}</button>
            <span>${esc([p.year || "n.d.", rolesOf(p), p.section].filter(Boolean).join(" · "))}</span>
            ${flag ? `<span class="inv-flag check-${esc(p.check || "none")}" title="${esc(why)}">${esc(flag)}</span>` : ""}</div>
          <blockquote>${esc(p.evidence || "(no quote)")}</blockquote>
        </li>`;
    }).join("")}</ul>` : "";
    const elsewhere = (entry.also_listed_as || []).map((f) => inv.data.facets.find((x) => x.id === f)?.label || f);
    return `<article class="inv-row${open ? " open" : ""}${entry.verified ? "" : " unverified"}" data-key="${esc(entry.key)}">
      <button class="inv-name" data-toggle aria-expanded="${open}">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round"><path d="M9 6l6 6-6 6"/></svg>
        <span><b>${esc(entry.name)}</b>${entry.aliases.length ? `<small>also: ${esc(entry.aliases.join(", "))}</small>` : ""}${elsewhere.length
          ? `<small title="Some papers listed it under another category; it is kept here, where most papers put it">also listed as ${esc(elsewhere.join(", "))}</small>` : ""}</span>
        <span class="inv-count">${entry.count}</span>
      </button>
      <div class="inv-papers">${chips}</div>
      ${details}
    </article>`;
  }
  const shortTitle = (title) => {
    const head = String(title).split(/[:—–-]\s/)[0];
    return head.length > 42 ? head.slice(0, 40) + "…" : head;
  };

  /* ---------- events ---------- */
  $("inv-tabs").addEventListener("click", (e) => {
    const tab = e.target.closest("[data-facet]"); if (!tab || tab.dataset.facet === inv.facet) return;
    inv.facet = tab.dataset.facet; inv.open.clear();
    store.set("kb-inv-facet", inv.facet);
    scroller.scrollTop = 0;
    syncAddress();
    load();
  });
  $("inv-filter").addEventListener("input", (e) => {
    clearTimeout(inv.timer);
    inv.timer = setTimeout(() => { inv.query = e.target.value.trim(); syncAddress(); load(); }, 200);
  });
  $("inv-sort").addEventListener("change", (e) => { inv.sort = e.target.value; store.set("kb-inv-sort", inv.sort); render(); });
  body.addEventListener("click", (e) => {
    const paper = e.target.closest("[data-open-paper]");
    if (paper) return KB.openPaper(paper.dataset.openPaper, paper);  // the inventory stays in history: Back returns here
    const toggle = e.target.closest("[data-toggle]");
    if (toggle) {
      const key = toggle.closest("[data-key]").dataset.key;
      inv.open.has(key) ? inv.open.delete(key) : inv.open.add(key);
      render();
    }
  });
  $("inv-back").onclick = () => KB.router.back();
  $("inv-ask").onclick = async () => {
    const label = inv.data?.facets.find((f) => f.id === inv.facet)?.label || inv.facet;
    if (!(await KB.go(KB.chatPath()))) return;
    KB.setScope(null);
    KB.prefill(`List all the ${label.toLowerCase()} in the corpus${inv.query ? ` related to "${inv.query}"` : ""}, grouped by purpose.`);
  };
  $("open-inventory").onclick = () => KB.openInventory(inv.facet, inv.query);  // back to where you left it

  KB.router.register("inventory", {
    key: () => "inventory",
    enter: (params) => openInventory(params),
    update(params) {
      const facet = params.facet || inv.facet, q = params.q || "";
      if (facet === inv.facet && q === inv.query) return;
      inv.facet = facet; inv.query = q; $("inv-filter").value = q;
      inv.open.clear(); load();
    },
    leave: () => closeInventory(),
  });
})();
