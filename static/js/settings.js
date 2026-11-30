/* Settings page (#/settings): the main settings (GET/PUT /api/settings,
   saved in DATA_DIR/settings.json over .env) and the summary prompts
   (#/settings/prompts): each kind's guidance is editable, every save is a
   new version with a changelog note, any version can be used again. The
   system prompt, the fixed rules and the output schema are shown read-only:
   they are always sent, so an edit cannot break the summary's structure. */
(() => {
  const KB = window.KB;
  if (!KB) return;
  const { API, esc, toast } = KB;
  const $ = (id) => document.getElementById(id);
  const main = $("main"), view = $("settings"), body = $("settings-body");
  const st = { tab: "general", data: null, models: [], prompts: null, kind: "", prompt: null, dirty: false,
    profiles: null, profileName: "", profile: null };

  async function call(method, path, payload) {
    const res = await fetch(`${API}${path}`, payload === undefined ? { method }
      : { method, headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.error || res.statusText);
    return data;
  }
  const kindLabel = (k) => k.replace(/_/g, " ").replace(/^./, (c) => c.toUpperCase());
  const when = (iso) => { try { return new Date(iso).toLocaleString(); } catch { return iso || ""; } };

  /* ---------- General ---------- */
  function input(f) {
    const id = `set-${f.name}`, dis = f.locked ? "disabled" : "";
    if (f.type === "bool") return `<input type="checkbox" id="${id}" data-name="${f.name}" ${f.value === "true" ? "checked" : ""} ${dis} />`;
    if (f.type === "choice") return `<select id="${id}" data-name="${f.name}" ${dis}>${f.choices.map((c) =>
      `<option value="${esc(c)}" ${c === f.value ? "selected" : ""}>${esc(f.choice_labels?.[c] || kindLabel(c))}</option>`).join("")}</select>`;
    if (f.type === "int") return `<input type="number" id="${id}" data-name="${f.name}" value="${esc(f.value)}" min="${f.min ?? ""}" max="${f.max ?? ""}" ${dis} />`;
    const list = f.type === "model" ? `list="set-models"` : "";
    const ph = f.type === "path" ? "Folder path" : f.type === "model" ? "provider:model" : "";
    return `<input type="text" id="${id}" data-name="${f.name}" value="${esc(f.value)}" placeholder="${ph}" ${list} spellcheck="false" ${dis} />`;
  }
  function field(f) {
    const tags = [f.live ? "applies now" : "after restart", f.locked ? "set in the environment" : "", f.saved ? "saved here" : ""]
      .filter(Boolean).map((t) => `<span class="tag">${t}</span>`).join("");
    return `<div class="setting" data-field="${f.name}">
      <label for="set-${f.name}">${esc(f.label)}</label>${input(f)}
      <small>${esc(f.help)} <code>${esc(f.name)}</code>${tags}
        ${f.saved && !f.locked ? ` · <a href="#" data-reset="${f.name}">use the .env value</a>` : ""}</small></div>`;
  }
  function renderGeneral() {
    const { data } = st;
    const groups = {};
    data.fields.forEach((f) => (groups[f.group] ||= []).push(f));
    const restart = data.restart_needed.length
      ? `<p class="restart-note">Restart the server (<code>kb serve</code>) to apply: ${data.restart_needed.map(esc).join(", ")}.</p>` : "";
    const providers = data.providers.map((p) => `<span class="${p.configured ? "ok" : ""}" title="${p.configured ? "Ready" : `Needs ${esc(p.needs)} in .env`}">
      ${esc(p.name)}${p.local ? " (local)" : ""} · ${p.configured ? "ready" : "not set"}</span>`).join("");
    body.innerHTML = `${restart}
      ${Object.entries(groups).map(([name, fields]) => `<section class="settings-group"><h2>${esc(name)}</h2>
        ${fields.map(field).join("")}</section>`).join("")}
      <section class="settings-group"><h2>Providers</h2>
        <p>API keys stay in <code>.env</code> and are never shown or sent to the page: this only says which providers are ready.</p>
        <div class="provider-list">${providers}</div></section>
      <datalist id="set-models">${st.models.map((m) => `<option value="${esc(m.ref)}">${esc(m.label)}</option>`).join("")}</datalist>
      <div class="settings-actions"><small class="prompt-count">Saved in <code>${esc(data.file)}</code></small>
        <span class="spacer"></span><button class="ink-btn small" id="settings-save" disabled>Save changes</button></div>`;
  }
  function changedValues() {
    const out = {};
    body.querySelectorAll("[data-name]").forEach((el) => {
      const f = st.data.fields.find((x) => x.name === el.dataset.name);
      const value = el.type === "checkbox" ? String(el.checked) : el.value.trim();
      const changed = f && !f.locked && value !== f.value;
      el.closest(".setting").classList.toggle("changed", Boolean(changed));
      if (changed) out[f.name] = value;
    });
    return out;
  }
  async function saveGeneral() {
    const values = changedValues();
    if (!Object.keys(values).length) return;
    try {
      st.data = await call("PUT", "/api/settings", { values });
      toast(st.data.restart_needed.length ? "Saved: some changes apply after a restart" : "Settings saved");
      renderGeneral();
    } catch (err) { toast(err.message); }
  }

  /* ---------- Summary prompts ---------- */
  function renderPrompts() {
    const { prompts, prompt } = st;
    const kinds = prompts.kinds.map((k) => `<button data-kind="${k.kind}" aria-pressed="${k.kind === st.kind}">
      ${esc(kindLabel(k.kind))}<small>${k.active ? `v${k.active}` : "built-in"}</small></button>`).join("");
    const log = prompts.changelog.length ? prompts.changelog.map((c) => `<div><b>${esc(kindLabel(c.kind))}</b> → ${c.version ? `v${c.version}` : "built-in"}
      · ${esc(c.note)} <small>${esc(when(c.at))}</small></div>`).join("") : `<small>No changes yet: every kind uses its built-in prompt.</small>`;
    let editor = `<p class="hint">Choose a summary kind.</p>`;
    if (prompt) {
      const L = prompt.locked;
      const versions = [{ version: 0, note: "Built-in prompt", created_at: "" }, ...prompt.versions.slice().reverse()].reverse()
        .map((v) => `<div class="prompt-version ${v.version === prompt.active ? "active" : ""}">
          <b>${v.version ? `v${v.version}` : "built-in"}</b>
          <span>${esc(v.note || "")} <small>${esc(v.created_at ? when(v.created_at) : "")}</small></span>
          <span><button class="mini" data-load="${v.version}" title="Put this text in the editor (not saved)">Edit from this</button>
            ${v.version !== prompt.active ? `<button class="mini" data-use="${v.version}" title="Use this version for the next summaries">Use</button>` : ""}</span></div>`).join("");
      editor = `<div class="prompt-editor">
        <p class="prompt-locked">You can change what the <b>${esc(kindLabel(prompt.kind))}</b> summary covers and how it is written.
          The output stays <b>${esc(L.output)}</b>${L.fields.length ? ` with the fields <code>${L.fields.map(esc).join("</code>, <code>")}</code>` : ""}:
          the structure below is always sent with your text and the answer is checked against it.</p>
        <textarea id="prompt-text" spellcheck="true" maxlength="${prompt.limits.max}">${esc(prompt.text)}</textarea>
        <div class="settings-actions"><span class="prompt-count" id="prompt-count"></span><span class="spacer"></span>
          <input class="prompt-note" id="prompt-note" maxlength="300" placeholder="What changed and why (changelog)" style="max-width:340px" />
          <button class="mini" id="prompt-revert" disabled>Discard edits</button>
          <button class="ink-btn small" id="prompt-save" disabled>Save as new version</button></div>
        <details class="prompt-locked"><summary>Fixed parts sent with every ${esc(kindLabel(prompt.kind))} prompt</summary>
          <pre>${esc(L.system_prompt)}</pre><pre>${esc(L.code_rule)}</pre>
          <pre>${L.fields.length ? `Return ONLY a JSON object that validates against the ${esc(prompt.kind)} schema (fields: ${L.fields.map(esc).join(", ")}).` : "Markdown prose."}</pre></details>
        <section class="settings-group"><h2>Versions</h2><div class="prompt-versions">${versions}</div>
          <p>Each summary records the prompt version it was made with (<code>prompt_version</code>).</p></section>
      </div>`;
    }
    body.innerHTML = `<div class="prompt-layout"><nav class="prompt-kinds" aria-label="Summary kinds">${kinds}</nav>
      <div>${editor}<section class="settings-group" style="margin-top:18px"><h2>Changelog</h2><div class="prompt-log">${log}</div></section></div></div>`;
    updatePromptState();
  }
  function updatePromptState() {
    const text = $("prompt-text");
    if (!text || !st.prompt) return;
    const { min, max } = st.prompt.limits, n = text.value.trim().length;
    st.dirty = text.value.trim() !== st.prompt.text.trim();
    $("prompt-count").textContent = `${n} / ${max} characters${n < min ? ` (at least ${min})` : ""}`;
    $("prompt-save").disabled = !st.dirty || n < min || n > max;
    $("prompt-revert").disabled = !st.dirty;
  }
  async function loadPrompts(kind) {
    st.prompts = await call("GET", "/api/settings/prompts");
    st.kind = kind || st.kind || st.prompts.kinds[0]?.kind || "";
    st.prompt = st.kind ? await call("GET", `/api/settings/prompts/${encodeURIComponent(st.kind)}`) : null;
    st.dirty = false;
    renderPrompts();
  }
  const leavePrompt = () => !st.dirty || confirm("Discard the unsaved edits?");

  /* ---------- Inventory profiles ---------- */
  // A profile (YAML) sets the categories the inventory extracts for a field.
  // Built-in ones are read-only files; saving makes your own copy in
  // DATA_DIR/profiles. The one in use is the KB_PROFILE setting.
  const PROFILE_TEMPLATE = `# Inventory profile: the categories the inventory extracts from each paper.
# Roles are listed strongest first. After switching to this profile, restart
# the server and extract the inventory again (Library > select all > Re-extract inventory).

label: My field
domain: a literature review on <your topic>      # sent to the model with every paper
example_name: <a well-known item>                 # shown in the Library "Uses..." filter

facets:
  - id: datasets                  # lowercase letters, digits, _
    label: Datasets
    description: Datasets and benchmarks used or released.
    roles:
      introduced: ONLY if this paper itself creates and releases it
      used: the paper runs experiments on it
      discussed: only described or cited
    question_words: 'datasets?|benchmarks?'   # routes "list all datasets" to the inventory
    scan: true                    # also find passing mentions in other papers (no LLM)
    kind: true                    # an item belongs to exactly one "kind" category

  - id: methods
    label: Methods
    description: Named methods, models or techniques.
    roles:
      proposed: new in this paper
      used: used as a component or tool
      discussed: only described or cited
    question_words: 'methods?|techniques?'
    scan: true
    kind: true

role_questions:                   # role words in a question -> role per category
  introduces: {datasets: introduced, methods: proposed}
  evaluates: {datasets: used, methods: used}

example_questions:                # the start page cards
  - label: Compare
    question: "How do the proposed methods compare?"
  - label: Complete list
    question: "Which of the papers introduce a new dataset?"
`;
  function renderProfiles() {
    const { profiles: list, profile } = st;
    const nav = list.profiles.map((p) => `<button data-profile="${esc(p.name)}" aria-pressed="${p.name === st.profileName}">
      ${esc(p.label)}<small>${esc(p.name)} · ${p.active ? "in use" : p.builtin ? "built-in" : p.overrides_builtin ? "your copy" : "yours"}${p.error ? " · error" : ""}</small></button>`).join("")
      + `<button data-profile-new title="Start a profile for your field">+ New profile</button>`;
    let editor = `<p class="hint">Choose a profile or start a new one.</p>`;
    if (profile) {
      const meta = list.profiles.find((p) => p.name === profile.name);
      const own = profile.isNew || (meta && !meta.builtin);
      const active = meta?.active;
      editor = `<div class="prompt-editor">
        <p class="prompt-locked">${profile.isNew ? "A new profile: describe your field's categories below."
          : `<b>${esc(meta?.label || profile.name)}</b> ${active ? "is the profile in use." : "is not in use."}
             ${meta?.builtin ? "Built-in profiles are not changed: saving makes your own copy." : "Saved in your profiles folder."}`}
          Every option is explained in <i>Adapt the inventory to your field</i> (docs/GUIDE.md).</p>
        ${meta?.error ? `<p class="restart-note">This profile does not load: ${esc(meta.error)}</p>` : ""}
        <textarea id="profile-text" spellcheck="false">${esc(profile.text)}</textarea>
        <div id="profile-check" class="prompt-count"></div>
        <div class="settings-actions">
          <label class="prompt-count">Save as <input class="prompt-note" id="profile-name" maxlength="48" style="max-width:200px"
            value="${esc(own ? profile.name : `my-${profile.name}`)}" placeholder="name, e.g. chemistry" spellcheck="false" /></label>
          <span class="spacer"></span>
          ${own && !profile.isNew ? `<button class="mini" id="profile-delete">Delete</button>` : ""}
          <button class="mini" id="profile-validate">Check</button>
          <button class="ink-btn small" id="profile-save">Save</button>
          ${!profile.isNew && !active ? `<button class="ink-btn small" id="profile-use">Use this profile</button>` : ""}</div>
        <p class="prompt-locked">After changing the profile in use: restart the server (<code>kb serve</code>), then extract the
          inventory again (Library → select all → <b>Re-extract inventory</b>, or <code>kb jobs run all --action facets</code>).
          Your profiles are kept in <code>${esc(list.folder)}</code>.</p>
      </div>`;
    }
    body.innerHTML = `<div class="prompt-layout"><nav class="prompt-kinds profile-list" aria-label="Inventory profiles">${nav}</nav><div>${editor}</div></div>`;
  }
  async function loadProfiles(name) {
    st.profiles = await call("GET", "/api/settings/profiles");
    st.profileName = name || st.profileName || st.profiles.active;
    if (!st.profiles.profiles.some((p) => p.name === st.profileName)) st.profileName = st.profiles.active;
    const data = await call("GET", `/api/settings/profiles/${encodeURIComponent(st.profileName)}`).catch(() => null);
    st.profile = data ? { name: st.profileName, text: data.text } : null;
    st.dirty = false;
    renderProfiles();
  }
  function showCheck(result) {
    const out = $("profile-check");
    if (!out) return;
    out.innerHTML = result.error ? `<span class="profile-error">${esc(result.error)}</span>`
      : `Valid: ${result.profile.facets.map((f) => `<b>${esc(f.label)}</b> (${f.roles.map(esc).join(", ")})`).join("; ")}`;
  }
  async function profileAction(t) {
    if (t.id === "profile-validate") {
      try { showCheck(await call("POST", "/api/settings/profiles/check", { text: $("profile-text").value })); }
      catch (err) { showCheck({ error: err.message }); }
      return;
    }
    if (t.id === "profile-save") {
      const name = $("profile-name").value.trim();
      try {
        const res = await call("PUT", `/api/settings/profiles/${encodeURIComponent(name)}`, { text: $("profile-text").value });
        toast(res.active ? "Saved: restart the server and re-extract the inventory to apply it" : `Saved as ${name}`);
        return loadProfiles(name);
      } catch (err) { showCheck({ error: err.message }); return; }
    }
    if (t.id === "profile-use") {
      if (st.dirty && !confirm("Use the saved version of this profile (your unsaved edits are discarded)?")) return;
      await call("PUT", "/api/settings", { values: { KB_PROFILE: st.profileName } });
      toast("Profile chosen: restart the server, then re-extract the inventory");
      return loadProfiles(st.profileName);
    }
    if (t.id === "profile-delete") {
      if (!confirm(`Delete your profile "${st.profileName}"? This cannot be undone.`)) return;
      await call("DELETE", `/api/settings/profiles/${encodeURIComponent(st.profileName)}`);
      toast("Profile deleted");
      st.profileName = "";
      return loadProfiles();
    }
  }

  /* ---------- page ---------- */
  async function show(tab) {
    st.tab = ["prompts", "profiles"].includes(tab) ? tab : "general";
    document.querySelectorAll("[data-settings-tab]").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.settingsTab === st.tab)));
    $("settings-meta").textContent = st.tab === "prompts"
      ? "Adapt the instructions of each summary kind. Every save is a new version you can go back to."
      : st.tab === "profiles"
        ? "The categories the inventory extracts for your field (e.g. datasets, methods, materials). Write your own in YAML."
        : "Folders, default models, summary options and the inventory profile. API keys are set in .env only.";
    body.innerHTML = `<div class="status-line"><span class="dots"><i></i><i></i><i></i></span>Loading…</div>`;
    try {
      if (st.tab === "prompts") return await loadPrompts();
      if (st.tab === "profiles") return await loadProfiles();
      const [data, options] = await Promise.all([call("GET", "/api/settings"), call("GET", "/api/ingest/options").catch(() => ({}))]);
      st.data = data;
      st.models = (options.summary_models || []).filter((m) => m.available);
      renderGeneral();
    } catch (err) {
      body.innerHTML = `<p class="hint">Could not load the settings: ${esc(err.message)}</p>`;
    }
  }

  body.addEventListener("input", (e) => {
    if (e.target.id === "prompt-text") return updatePromptState();
    if (e.target.id === "profile-text") { st.dirty = true; return; }
    if (e.target.dataset.name && $("settings-save")) $("settings-save").disabled = !Object.keys(changedValues()).length;
  });
  body.addEventListener("change", (e) => {
    if (e.target.dataset.name && $("settings-save")) $("settings-save").disabled = !Object.keys(changedValues()).length;
  });
  body.addEventListener("click", async (e) => {
    const t = e.target;
    try {
      if (t.id === "settings-save") return saveGeneral();
      if (t.dataset.reset) {
        e.preventDefault();
        st.data = await call("DELETE", `/api/settings/${encodeURIComponent(t.dataset.reset)}`);
        toast("Back to the .env value");
        return renderGeneral();
      }
      const profileBtn = t.closest("[data-profile]");
      if (profileBtn) { if (leavePrompt()) await loadProfiles(profileBtn.dataset.profile); return; }
      if (t.closest("[data-profile-new]")) {
        if (!leavePrompt()) return;
        st.profileName = ""; st.profile = { name: "", text: PROFILE_TEMPLATE, isNew: true }; st.dirty = true;
        renderProfiles(); $("profile-name").focus();
        return;
      }
      if (t.id && t.id.startsWith("profile-")) return await profileAction(t);
      const kindBtn = t.closest("[data-kind]");
      if (kindBtn) { if (leavePrompt()) await loadPrompts(kindBtn.dataset.kind); return; }
      if (t.id === "prompt-revert") { $("prompt-text").value = st.prompt.text; return updatePromptState(); }
      if (t.dataset.load !== undefined) {
        const v = Number(t.dataset.load);
        $("prompt-text").value = v === 0 ? st.prompt.default : (st.prompt.versions.find((x) => x.version === v)?.text || "");
        $("prompt-note").value = v === 0 ? "based on the built-in prompt" : `based on v${v}`;
        return updatePromptState();
      }
      if (t.dataset.use !== undefined) {
        if (!leavePrompt()) return;
        const v = Number(t.dataset.use);
        await call("POST", `/api/settings/prompts/${encodeURIComponent(st.kind)}/restore`, { version: v });
        toast(v ? `Using v${v} for new ${kindLabel(st.kind)} summaries` : "Using the built-in prompt");
        return loadPrompts();
      }
      if (t.id === "prompt-save") {
        const text = $("prompt-text").value, note = $("prompt-note").value.trim();
        await call("PUT", `/api/settings/prompts/${encodeURIComponent(st.kind)}`, { text, note });
        toast("Saved as a new version: used for the next summaries");
        return loadPrompts();
      }
    } catch (err) { toast(err.message); }
  });
  document.querySelectorAll("[data-settings-tab]").forEach((b) => b.addEventListener("click", () => {
    if (b.dataset.settingsTab !== st.tab && (st.tab === "general" || leavePrompt())) (st.dirty = false, KB.openSettings(b.dataset.settingsTab === "general" ? "" : b.dataset.settingsTab));
  }));
  window.addEventListener("beforeunload", (e) => { if (!view.hidden && st.dirty) { e.preventDefault(); e.returnValue = ""; } });

  function openSettings(params = {}) {
    main.classList.add("settings-open");
    view.hidden = false;
    document.title = "Settings · ResearchOnIt";
    $("settings-back-label").textContent = KB.router.backLabel();
    return show(params.tab);
  }
  function closeSettings() {
    if (st.tab !== "general" && !leavePrompt()) return false;
    st.dirty = false;
    main.classList.remove("settings-open");
    view.hidden = true;
    document.title = "ResearchOnIt";
    return true;
  }
  $("settings-back").onclick = () => KB.router.back();
  $("open-settings").onclick = () => KB.openSettings();
  KB.router.register("settings", { key: (p) => `settings:${p?.tab || ""}`, enter: openSettings, leave: closeSettings });
})();
