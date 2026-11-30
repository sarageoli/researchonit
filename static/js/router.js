/* Router: every page has an address, so Back/Forward, reload and bookmarks work.

     #/                              new conversation
     #/c/<id>                        saved conversation
     #/paper/<doc>?kind=&view=       paper reader (summary tab, layout)
     #/inventory/<facet>?q=          inventory tab and filter
     #/add                           add papers (URL / dropped PDFs) and their jobs
     #/trash                         removed papers (restore / delete permanently)
     #/library                       the library (also the landing page)
     #/jobs                          ingestion jobs and resource use
     #c=<id>                         old chat links, rewritten to #/c/<id>

   Pages register {key(params), enter(params), update(params), leave() -> bool}.
   Moving to another page (or another paper / chat) calls leave() then enter();
   the same page with new parameters (summary tab, filter) calls update().
   Page swaps run inside a short View Transition (Edge/Chrome): the main panel
   cross-fades with a slight shift in the direction of travel; nothing moves
   with reduced motion. enter() may return a promise (its data loading): the
   new page is shown as soon as that settles, or after FILL_WAIT ms, so it
   appears filled in rather than as a placeholder that then pops. */
(() => {
  const KB = window.KB;
  if (!KB) return;
  const app = document.getElementById("app");
  const pages = {};
  const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)");
  const PAGE_LABEL = { chat: "Conversation", paper: "Paper", inventory: "Inventory", add: "Add papers", trash: "Trash",
    library: "Library", jobs: "Jobs", settings: "Settings" };
  let current = null;                    // {name, params, path}
  let depth = 0;                         // position in this tab's history
  let queue = Promise.resolve(true);     // navigations run one at a time
  let started = false;
  const FILL_WAIT = 120;                 // ms a page may take to fill in before it is shown anyway

  /* ---------- addresses ---------- */
  const enc = encodeURIComponent;
  function build(name, params = {}) {
    const query = (obj) => {
      const q = new URLSearchParams(Object.entries(obj).filter(([, v]) => v));
      return q.toString() ? `?${q}` : "";
    };
    if (name === "paper") return `/paper/${enc(params.doc)}${query({ kind: params.kind, view: params.view })}`;
    if (name === "inventory") return `/inventory/${enc(params.facet || KB.profile?.facets?.[0]?.id || "")}${query({ q: params.q })}`;
    if (name === "add") return "/add";
    if (name === "trash") return "/trash";
    if (name === "library") return "/library";
    if (name === "jobs") return "/jobs";
    if (name === "settings") return params.tab ? `/settings/${enc(params.tab)}` : "/settings";
    return params.id ? `/c/${params.id}` : "/";
  }
  function parse(hash) {
    let text = String(hash || "").replace(/^#/, "");
    const legacy = /^c=([a-f0-9]{12})$/.exec(text);
    if (legacy) text = `/c/${legacy[1]}`;
    if (!text.startsWith("/")) text = "/";
    const [path, query = ""] = text.split("?");
    const q = Object.fromEntries(new URLSearchParams(query));
    const [head, arg] = path.split("/").filter(Boolean).map((s) => { try { return decodeURIComponent(s); } catch { return s; } });
    let route;
    if (head === "paper" && arg) route = { name: "paper", params: { doc: arg, kind: q.kind || "", view: q.view || "" } };
    else if (head === "inventory") route = { name: "inventory", params: { facet: arg || "", q: q.q || "" } };
    else if (head === "add") route = { name: "add", params: {} };
    else if (head === "trash") route = { name: "trash", params: {} };
    else if (head === "library") route = { name: "library", params: {} };
    else if (head === "jobs") route = { name: "jobs", params: {} };
    else if (head === "settings") route = { name: "settings", params: { tab: ["prompts", "profiles"].includes(arg) ? arg : "" } };
    else if (head === "c" && /^[a-f0-9]{12}$/.test(arg || "")) route = { name: "chat", params: { id: arg } };
    else route = { name: "chat", params: { id: null } };
    route.path = build(route.name, route.params);
    return route;
  }
  const keyOf = (route) => `${route.name}:${pages[route.name]?.key?.(route.params) ?? ""}`;

  /* ---------- history ---------- */
  function write(route, mode, from = current?.name || null) {
    const url = `#${route.path}`;
    if (mode === "push") {
      depth += 1;
      history.pushState({ kb: true, depth, from }, "", url);
    } else {
      history.replaceState({ ...(history.state || {}), kb: true, depth, from: history.state?.from ?? null }, "", url);
    }
  }

  /* ---------- transitions ---------- */
  // Waits for a page's enter() promise, at most FILL_WAIT ms; never rejects.
  const filled = (result) => result && typeof result.then === "function"
    ? Promise.race([Promise.resolve(result).catch(() => {}), new Promise((r) => setTimeout(r, FILL_WAIT))])
    : null;

  function transition(direction, swap, morph) {
    if (!document.startViewTransition || reduceMotion.matches || !started || document.hidden) { swap(); return; }
    const root = document.documentElement;
    root.dataset.nav = direction;
    if (morph) morph.style.viewTransitionName = "paper-title";  // the clicked title flies into the reader header
    const vt = document.startViewTransition(() => {
      if (morph) {
        morph.style.viewTransitionName = "";
        document.getElementById("reader-title").style.viewTransitionName = "paper-title";
      }
      return filled(swap());
    });
    vt.ready.catch(() => {});
    vt.finished.finally(() => {
      delete root.dataset.nav;
      document.getElementById("reader-title").style.viewTransitionName = "";
    });
  }

  async function navigate(route, { mode = "push", morph = null, direction = "forward" } = {}) {
    const same = current && keyOf(current) === keyOf(route);
    if (same) {
      if (mode !== "pop" && current.path === route.path) return true;
      current = route;
      if (mode !== "pop") write(route, "replace" === mode ? "replace" : "push");
      await pages[route.name]?.update?.(route.params);
      return true;
    }
    if (current) {
      const ok = await pages[current.name]?.leave?.(route);
      if (ok === false) {
        // Stay put (e.g. unsaved summary): put the address back.
        if (mode === "pop") history.pushState({ kb: true, depth: ++depth, from: history.state?.from ?? null }, "", `#${current.path}`);
        return false;
      }
    }
    const previous = current;
    current = route;
    if (mode !== "pop") write(route, mode, previous?.name || null);
    transition(direction, () => {
      KB.closeDrawer?.();
      app.classList.remove("nav-open");
      return pages[route.name]?.enter?.(route.params, previous);
    }, morph);
    return true;
  }

  function go(path, options = {}) {
    const route = parse(path);
    queue = queue.then(() => navigate(route, options), () => navigate(route, options));
    return queue;
  }

  window.addEventListener("popstate", (e) => {
    if (!started) return;
    const target = e.state?.depth ?? 0;
    const direction = target < depth ? "back" : "forward";
    depth = target;
    const route = parse(location.hash);
    queue = queue.then(() => navigate(route, { mode: "pop", direction }));
  });
  // Addresses typed or pasted into the address bar (no history state).
  window.addEventListener("hashchange", () => {
    if (!started || history.state?.kb) return;
    const route = parse(location.hash);
    depth += 1;
    history.replaceState({ kb: true, depth, from: current?.name || null }, "", `#${route.path}`);  // normalised (old #c= links)
    queue = queue.then(() => navigate(route, { mode: "pop" }));
  });

  /* ---------- Escape: drawer first, then back one page ---------- */
  document.addEventListener("keydown", (e) => {
    if (e.key !== "Escape" || !current || current.name === "chat") return;
    if (app.classList.contains("drawer-open") || app.classList.contains("nav-open")) return;  // app.js closes those
    const el = document.activeElement;
    if (el && (["INPUT", "TEXTAREA", "SELECT"].includes(el.tagName) || el.isContentEditable)) return;
    if (document.querySelector(".modal-backdrop:not([hidden])")) return;
    e.preventDefault();
    back();
  }, true);

  function back(fallback) {
    if (depth > 0 && history.state?.kb) { history.back(); return; }
    go(fallback || KB.chatPath(), { mode: "replace", direction: "back" });
  }

  KB.router = {
    register(name, page) { pages[name] = page; },
    go, back, build,
    current: () => current,
    /** Where Back leads, for button labels ("Inventory", "Conversation"). */
    backLabel() {
      const from = depth > 0 ? history.state?.from : null;
      return PAGE_LABEL[from] || "Conversation";
    },
    /** Same page, new parameters (tab, filter, new chat id): no new history entry. */
    replace(name, params) {
      if (!current || current.name !== name) return;
      current = { name, params: { ...current.params, ...params } };
      current.path = build(name, current.params);
      write(current, "replace");
    },
    start() {
      depth = history.state?.kb ? history.state.depth : 0;
      // Opening the app without an address shows the Library.
      const route = parse(location.hash && location.hash !== "#" ? location.hash : "#/library");
      current = null;
      queue = navigate(route, { mode: "replace" }).finally(() => { started = true; });
      return queue;
    },
  };

  // Shortcuts used across the app.
  KB.go = go;
  KB.openPaper = (doc, titleEl, extra = {}) =>
    go(build("paper", { doc, ...extra }), { morph: titleEl || null });
  KB.openReader = (doc) => KB.openPaper(doc);
  KB.openInventory = (facet, q) => go(build("inventory", { facet, q }));
  KB.openIngest = () => go(build("add"));
  KB.openTrash = () => go(build("trash"));
  KB.openLibrary = () => go(build("library"));
  KB.openJobs = () => go(build("jobs"));
  KB.openSettings = (tab) => go(build("settings", { tab }));
})();
