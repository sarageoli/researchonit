/* Layout: collapsible sidebar, draggable splitters (sidebar, reader panes,
   details drawer) and an image lightbox with zoom for every rendered Markdown
   view. Preferences are kept in localStorage ("kb-layout"). */
(() => {
  const app = document.getElementById("app");
  const root = document.documentElement;
  const KEY = "kb-layout";
  const LIMITS = {
    sidebar: { css: "--sidebar-w", min: 200, max: 420, unit: "px" },
    drawer: { css: "--drawer-w", min: 300, max: 760, unit: "px" },
    reader: { css: "--reader-split", min: 20, max: 80, unit: "%" },
    live: { css: "--live-split", min: 20, max: 80, unit: "%" },
  };
  const load = () => { try { return JSON.parse(localStorage.getItem(KEY)) || {}; } catch { return {}; } };
  const prefs = load();
  const save = () => { try { localStorage.setItem(KEY, JSON.stringify(prefs)); } catch { /* private mode */ } };
  const clamp = (name, value) => Math.min(LIMITS[name].max, Math.max(LIMITS[name].min, value));
  const apply = (name) => {
    if (prefs[name] != null) root.style.setProperty(LIMITS[name].css, clamp(name, prefs[name]) + LIMITS[name].unit);
  };
  Object.keys(LIMITS).forEach(apply);

  /* ---------- collapsible sidebar ---------- */
  const toggle = document.createElement("button");
  toggle.className = "sidebar-toggle";
  toggle.id = "sidebar-toggle";
  toggle.innerHTML = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="4" width="18" height="16" rx="2"/><path d="M9 4v16"/></svg>`;
  app.appendChild(toggle);
  function setCollapsed(collapsed) {
    app.classList.toggle("sidebar-collapsed", collapsed);
    const label = collapsed ? "Show the sidebar (Ctrl+\\)" : "Hide the sidebar (Ctrl+\\)";
    toggle.title = label;
    toggle.setAttribute("aria-label", label);
    toggle.setAttribute("aria-expanded", String(!collapsed));
    prefs.collapsed = collapsed;
    save();
  }
  setCollapsed(Boolean(prefs.collapsed));
  toggle.onclick = () => setCollapsed(!app.classList.contains("sidebar-collapsed"));
  document.addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === "\\") { e.preventDefault(); toggle.click(); }
  });

  /* ---------- splitters ---------- */
  function splitter(name, parent, measure) {
    const handle = document.createElement("div");
    handle.className = `splitter splitter-${name}`;
    handle.setAttribute("role", "separator");
    handle.setAttribute("aria-orientation", "vertical");
    handle.tabIndex = 0;
    handle.title = "Drag to resize · double-click to reset";
    parent.appendChild(handle);
    handle.addEventListener("pointerdown", (e) => {
      e.preventDefault();
      handle.setPointerCapture(e.pointerId);
      app.classList.add("resizing");
      const move = (ev) => { prefs[name] = Math.round(clamp(name, measure(ev.clientX)) * 10) / 10; apply(name); };
      const up = () => {
        app.classList.remove("resizing");
        handle.removeEventListener("pointermove", move);
        save();
      };
      handle.addEventListener("pointermove", move);
      handle.addEventListener("pointerup", up, { once: true });
      handle.addEventListener("pointercancel", up, { once: true });
    });
    handle.addEventListener("dblclick", () => { delete prefs[name]; root.style.removeProperty(LIMITS[name].css); save(); });
    handle.addEventListener("keydown", (e) => {
      if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
      e.preventDefault();
      const current = prefs[name] ?? (parseFloat(getComputedStyle(root).getPropertyValue(LIMITS[name].css)) || 50);
      const step = (LIMITS[name].unit === "%" ? 2 : 16) * (e.key === "ArrowLeft" ? -1 : 1) * (name === "drawer" ? -1 : 1);
      prefs[name] = clamp(name, current + step);
      apply(name);
      save();
    });
  }
  const box = () => app.getBoundingClientRect();
  splitter("sidebar", app, (x) => x - box().left);
  splitter("drawer", app, (x) => box().right - x);
  const reader = document.getElementById("reader-body");
  if (reader) {
    splitter("reader", reader, (x) => {
      const rect = reader.getBoundingClientRect();
      return ((x - rect.left) / rect.width) * 100;
    });
  }
  // Summary editor in Live mode: Markdown | rendered preview.
  const live = document.querySelector(".editor-scroll");
  if (live) {
    splitter("live", live, (x) => {
      const rect = live.getBoundingClientRect();
      return ((x - rect.left) / rect.width) * 100;
    });
  }

  /* ---------- lightbox ---------- */
  const box2 = document.createElement("div");
  box2.className = "lightbox";
  box2.hidden = true;
  box2.setAttribute("role", "dialog");
  box2.setAttribute("aria-modal", "true");
  box2.setAttribute("aria-label", "Image viewer");
  box2.innerHTML = `
    <div class="lightbox-bar">
      <span class="lightbox-caption" id="lightbox-caption"></span>
      <button data-zoom="-1" aria-label="Zoom out" title="Zoom out (-)">−</button>
      <span class="lightbox-level" id="lightbox-level">100%</span>
      <button data-zoom="1" aria-label="Zoom in" title="Zoom in (+)">+</button>
      <button data-zoom="0" aria-label="Fit to screen" title="Fit (0)">Fit</button>
      <a class="lightbox-open" id="lightbox-open" target="_blank" rel="noopener" title="Open the image in a new tab">Open</a>
      <button data-close aria-label="Close" title="Close (Esc)">✕</button>
    </div>
    <div class="lightbox-stage" id="lightbox-stage"><img alt="" id="lightbox-img" draggable="false" /></div>`;
  document.body.appendChild(box2);
  const img = box2.querySelector("#lightbox-img");
  const stage = box2.querySelector("#lightbox-stage");
  const view = { scale: 1, x: 0, y: 0, opener: null };
  const render = () => {
    img.style.transform = `translate(${view.x}px, ${view.y}px) scale(${view.scale})`;
    box2.querySelector("#lightbox-level").textContent = `${Math.round(view.scale * 100)}%`;
  };
  const zoom = (factor, cx = 0, cy = 0) => {
    const next = Math.min(8, Math.max(0.2, view.scale * factor));
    // keep the point under the cursor in place
    view.x = cx - ((cx - view.x) * next) / view.scale;
    view.y = cy - ((cy - view.y) * next) / view.scale;
    view.scale = next;
    render();
  };
  const fit = () => { view.scale = 1; view.x = 0; view.y = 0; render(); };
  function open(source) {
    view.opener = document.activeElement;
    img.src = source.currentSrc || source.src;
    img.alt = source.alt || "";
    box2.querySelector("#lightbox-caption").textContent = source.alt || source.title || "";
    box2.querySelector("#lightbox-open").href = img.src;
    box2.hidden = false;
    fit();
    box2.querySelector("[data-close]").focus();
  }
  function close() {
    box2.hidden = true;
    img.removeAttribute("src");
    view.opener?.focus?.();
  }
  KB.lightbox = { open, close };

  document.addEventListener("click", (e) => {
    const target = e.target.closest(".md img, .drawer-body img, .preview img");
    if (!target || box2.contains(target)) return;
    e.preventDefault();
    open(target);
  });
  box2.addEventListener("click", (e) => {
    const button = e.target.closest("[data-zoom]");
    if (button) {
      const step = Number(button.dataset.zoom);
      step === 0 ? fit() : zoom(step > 0 ? 1.25 : 0.8);
    } else if (e.target.closest("[data-close]") || e.target === stage) close();
  });
  stage.addEventListener("wheel", (e) => {
    e.preventDefault();
    const rect = stage.getBoundingClientRect();
    zoom(e.deltaY < 0 ? 1.15 : 1 / 1.15, e.clientX - rect.left - rect.width / 2, e.clientY - rect.top - rect.height / 2);
  }, { passive: false });
  img.addEventListener("pointerdown", (e) => {
    e.preventDefault();
    img.setPointerCapture(e.pointerId);
    const start = { x: e.clientX - view.x, y: e.clientY - view.y };
    const move = (ev) => { view.x = ev.clientX - start.x; view.y = ev.clientY - start.y; render(); };
    img.addEventListener("pointermove", move);
    img.addEventListener("pointerup", () => img.removeEventListener("pointermove", move), { once: true });
  });
  img.addEventListener("dblclick", () => (view.scale === 1 ? zoom(2) : fit()));
  document.addEventListener("keydown", (e) => {
    if (box2.hidden) return;
    if (e.key === "Escape") { e.stopPropagation(); close(); }
    else if (e.key === "+" || e.key === "=") zoom(1.25);
    else if (e.key === "-") zoom(0.8);
    else if (e.key === "0") fit();
    else if (e.key === "Tab") {  // keep focus in the dialog
      const items = [...box2.querySelectorAll("button, a")];
      const index = items.indexOf(document.activeElement);
      e.preventDefault();
      items[(index + (e.shiftKey ? -1 : 1) + items.length) % items.length].focus();
    }
  }, true);
})();
