// ---- Tab + panel definitions (chart container ids match figures/<id>.json) ----
const TABS = [
  { id: "overview",  label: "Overview",    charts: ["pareto"] },
  { id: "recommend", label: "Agent Stack", charts: [] },
  { id: "landscape", label: "Landscape",   charts: ["treemap", "provider_leaderboard"] },
  { id: "rankings",  label: "Rankings",    charts: ["rankings", "value_leaders"] },
  { id: "compare",   label: "Compare",     charts: ["radar"] },
  { id: "budget",    label: "Budget",      charts: ["cost_calc"] },
  { id: "table",     label: "Table",       charts: [] },
  { id: "local",     label: "Run Local",   charts: ["local_scatter", "local_compat"] },
  // Economics draws per VIEW (ECON_VIEWS below), so its own list is empty.
  { id: "economics", label: "Economics",   charts: [] },
  { id: "image",     label: "Image Gen",   charts: ["image_faceted"] },
  { id: "video",     label: "Video Gen",   charts: ["video_rankings", "video_scatter"] },
];

// Which manifest.captions keys each panel shows, in order. The prose itself
// lives in captions.py and rides the manifest — this side used to render
// exactly one of the fourteen captions app.py renders, so nine tabs of the
// DEPLOYED site explained nothing at all.
const TAB_CAPTIONS = {
  overview:  ["overview_price"],
  recommend: ["recommend"],
  landscape: ["landscape_treemap", "landscape_leaderboard"],
  rankings:  ["rankings_intelligence", "rankings_value"],
  compare:   ["compare"],
  budget:    ["budget"],
  table:     ["table"],
  local:     ["local"],
  // Every view's captions: each view pre-creates its [data-caption] elements,
  // which renderCaptions fills in place.
  economics: ["economics_serve", "economics_compute", "economics_labs", "economics_open_gap"],
  image:     ["image"],
  video:     ["video"],
};

// ---- Economics views (one VIEW radio, one container per view) ----
// Keys are `view:`, never `id:` — any `{ id: "…"` in this file reads as a tab.
// charts: pre-rendered figure ids (docs/figures/<id>.json, #chart-<id>);
// captions: manifest.captions keys shown above them; controls: the spans of
// #tab-controls-economics shown with the view; html: figure ids whose JSON is
// {html} (a ledger table built and escaped in Python), set as innerHTML.
// sections (optional): the view's captions, charts and html in display order,
// so a view can interleave caption + cards blocks; charts/captions/html are
// then filled from it below. Labs: lab economics first, then the
// open-vs-closed gap, then the ledger (with its credit line inside).
const ECON_VIEWS = [
  { view: "serve", label: "Serve", charts: ["econ_serve"], captions: ["economics_serve"],
    controls: ["econ-shared-controls", "econ-serve-controls"], html: [] },
  { view: "compute", label: "Compute",
    charts: ["econ_tco", "econ_ladder", "econ_rental_series"],
    captions: ["economics_compute"],
    controls: ["econ-shared-controls", "econ-compute-controls"], html: [] },
  { view: "labs",  label: "Labs", controls: [],
    sections: [
      { captions: ["economics_labs"],
        charts: ["econ_labs_runrate", "econ_labs_margins", "econ_labs_commitments",
                 "econ_labs_tokens", "econ_labs_stack"] },
      { captions: ["economics_open_gap"],
        charts: ["econ_open_gap_history", "econ_open_gap_lag", "econ_open_gap_price"] },
      { html: ["econ_labs_ledger"] },
    ] },
];
ECON_VIEWS.forEach(v => {
  if (!v.sections) return;
  ["captions", "charts", "html"].forEach(k => { v[k] = v.sections.flatMap(s => s[k] || []); });
});
// Figures shorter than the site-wide chart clamp (shell.css): each keeps the
// box its figure pins (pinFigureHeight) instead of being stretched to ~56vh.
// The number is the box held before the figure arrives, its layout height.
const ECON_CHART_MIN_HEIGHT = { econ_labs_commitments: 314, econ_labs_stack: 400 };
const ECON_CONTROL_SPANS = ["econ-shared-controls", "econ-serve-controls",
  "econ-compute-controls"];

function currentEconView() {
  const v = document.querySelector('input[name="econ-view"]:checked')?.value;
  return ECON_VIEWS.some(x => x.view === v) ? v : ECON_VIEWS[0].view;
}

// window.AF.state contract: { providers: string[], minQuality: number, search: string, tab: string }
const COMPARE_MAX = 5;   // mirrors static_helpers.COMPARE_MAX
// gpuMeta: preset name -> {vram_gb, bandwidth_gbps, hw_type, fp16_tflops},
// shipped with gpu_options at boot so a preset change resolves in-tick.
// drawn: chart div id -> "static" | "py", so a late pre-rendered figure can
// never paint over a live Python render.
window.AF = { pyReady: false, figCache: {}, manifest: null, localHwMeta: null,
  gpuMeta: {}, drawn: {}, compareOrder: [], state: {
  providers: [], minQuality: 0, search: "", tab: "overview" } };

const PLOT_CONFIG = { displaylogo: false, responsive: true,
  modeBarButtonsToRemove: ["select2d", "lasso2d", "toImage"] };

// Model, provider and context strings come from the scraped Artificial Analysis
// feed, so they are third-party text. Anything interpolated into an HTML string
// that later reaches .innerHTML must go through this first. Prefer
// createElement + textContent where the shape of the code allows it.
const ESCAPE_MAP = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };
function escapeHtml(value) {
  return String(value ?? "").replace(/[&<>"']/g, c => ESCAPE_MAP[c]);
}

// ---- Provider color map — mirrors CURATED_PROVIDER_COLORS in
// components/charts/constants.py. Kept in sync by hand; tests/
// test_static_site_wiring.py asserts they match. Companies with no hand-picked
// colour arrive in manifest.auto_provider_colors and are merged in by
// loadManifest(), so a company AA adds needs no edit here.
const PROVIDER_COLORS = {
  "Anthropic":               "#cc785c",
  "Meta":                    "#138df7",
  "OpenAI":                  "#efefef",
  "Alibaba":                 "#fb3eb2",
  "Google":                  "#6fcd81",
  "NVIDIA":                  "#a0f427",
  "Amazon":                  "#fea33d",
  "Mistral":                 "#ce1202",
  "DeepSeek":                "#274bfb",
  "SpaceXAI":                "#a2a2e8",
  "Kimi":                    "#af41c3",
  "Microsoft":               "#0078d5",
  "Cohere":                  "#d18ee2",
  "Z AI":                    "#1e710d",
  "MiniMax":                 "#eb3568",
  "InclusionAI":             "#4fb5ff",
  "Xiaomi":                  "#ff6900",
  "Baidu":                   "#2f4bec",
  "IBM":                     "#0f62fe",
  "LG AI Research":          "#df3b8a",
  "Nous Research":           "#006fa8",
  "Reka AI":                 "#546079",
  "AI21 Labs":               "#d63864",
  "Allen Institute for AI":  "#f0529c",
  "Inception":               "#47637c",
  "Upstage":                 "#7c59f5",
  "Perplexity":              "#1b818e",
  "KwaiKAT":                 "#489034",
  "Deep Cogito":             "#5080ec",
  "Thinking Machines":       "#5eead4",
  "Tencent":                 "#5cb9ff",
  "StepFun":                 "#017aff",
  "Arcee AI":                "#008c8d",
  "LongCat":                 "#2adb65",
  "Sapiens AI":              "#3152d8",
  "Nex AGI":                 "#125bc7",
  "Multiverse Computing":    "#f11338",
  "Apodex":                  "#0fd9d2",
  "Celeris":                 "#fdba74",
  "Sarvam":                  "#f472b6",
  "Swiss AI Initiative":     "#bee9fa",
  "Liquid AI":               "#b1ccf9",
};
const DEFAULT_PROVIDER_COLOR = "#6b7280";


// "148 models tracked" is only honest next to what upstream had that we cannot
// carry — but "· 110 NOT CARRIED" in the header read like an error. The label
// stays plain and the account rides its title (both stat tiles, so a hover on
// the number finds it too). Written as text, never markup — the names come
// from the scraped feed.
function renderCoverageNote(cov) {
  const label = document.querySelector("#stat-model-count + .stat-label");
  const value = document.getElementById("stat-model-count");
  if (!label || !cov) return;
  label.textContent = "Models tracked";
  const noScore = (cov.skipped_no_score || []).length;
  const noPrice = (cov.skipped_no_price || []).length;
  const total = noScore + noPrice;
  if (!total) { label.title = ""; if (value) value.title = ""; return; }
  const parts = [];
  if (noScore) parts.push(`${noScore} with no intelligence score: ` + (cov.skipped_no_score || []).join(", "));
  if (noPrice) parts.push(`${noPrice} with no published price: ` + (cov.skipped_no_price || []).join(", "));
  label.title =
    `${cov.kept} of ${(cov.kept || 0) + total} models upstream are shown; ` +
    `${total} are not carried.\n` + parts.join("\n");
  if (value) value.title = label.title;
}

// ---- Multi-pick popover ----
// PROVIDER, the Image / Video PROVIDER and TAGS, and Run Local TAGS were 32px
// native <select multiple> boxes: they showed whichever option happened to
// scroll into view as if it were selected, gave no count, needed Ctrl-click
// and did nothing useful on a touch screen. Each is now a button that says
// what is selected and opens a checkbox list. The <select> stays in the DOM,
// hidden, as the single source of truth: every reader (selectedOptions), ?p=
// restore and the presets keep working unchanged, and a checkbox click is
// replayed onto it as an ordinary "change" event.
const PICKER_NOUNS = { providers: ["provider", "providers"], tags: ["tag", "tags"] };

function pickerLabel(sel) {
  const nouns = PICKER_NOUNS[sel.dataset.picker] || ["item", "items"];
  const chosen = Array.from(sel.selectedOptions);
  if (!chosen.length) return { text: `All ${nouns[1]}`, set: false, title: "" };
  const names = chosen.map(o => o.textContent);
  if (chosen.length === 1) return { text: names[0], set: true, title: names[0] };
  return { text: `${chosen.length} ${nouns[1]}`, set: true, title: names.join(", ") };
}

function syncMultiPicker(sel) {
  const btn = sel && sel._mpButton;
  if (!btn) return;
  const l = pickerLabel(sel);
  btn.textContent = l.text;
  btn.title = l.title;
  btn.classList.toggle("is-set", l.set);
  const pop = sel._mpPopover;
  if (!pop || pop.hidden) return;
  // Update the open list in place: rebuilding it under the pointer dropped
  // keyboard focus after every tick.
  const boxes = pop.querySelectorAll(".mp-opt input");
  if (boxes.length !== sel.options.length) { renderPickerList(sel); return; }
  boxes.forEach((cb, i) => { cb.checked = sel.options[i].selected; });
  const n = sel.selectedOptions.length;
  const nouns = PICKER_NOUNS[sel.dataset.picker] || ["item", "items"];
  const count = pop.querySelector(".mp-head span");
  if (count) count.textContent = n ? `${n} of ${sel.options.length}` : `All ${nouns[1]}`;
  const clear = pop.querySelector(".mp-clear");
  if (clear) clear.disabled = !n;
}

function syncMultiPickers() {
  document.querySelectorAll("select[data-picker]").forEach(syncMultiPicker);
}

function renderPickerList(sel) {
  const pop = sel._mpPopover;
  const nouns = PICKER_NOUNS[sel.dataset.picker] || ["item", "items"];
  const head = document.createElement("div");
  head.className = "mp-head";
  const count = document.createElement("span");
  const n = sel.selectedOptions.length;
  count.textContent = n ? `${n} of ${sel.options.length}` : `All ${nouns[1]}`;
  const clear = document.createElement("button");
  clear.type = "button"; clear.className = "mp-clear"; clear.textContent = "Clear";
  clear.disabled = !n;
  clear.onclick = () => {
    Array.from(sel.options).forEach(o => { o.selected = false; });
    sel.dispatchEvent(new Event("change"));
  };
  head.append(count, clear);
  const items = Array.from(sel.options).map(o => {
    const lab = document.createElement("label");
    lab.className = "mp-opt";
    const cb = document.createElement("input");
    cb.type = "checkbox"; cb.value = o.value; cb.checked = o.selected;
    cb.onchange = () => {
      o.selected = cb.checked;
      sel.dispatchEvent(new Event("change"));
    };
    const txt = document.createElement("span");
    txt.textContent = o.textContent;
    lab.append(cb, txt);
    return lab;
  });
  pop.replaceChildren(head, ...items);
}

function closePicker(sel, refocus) {
  const pop = sel._mpPopover;
  if (!pop || pop.hidden) return;
  pop.hidden = true;
  sel._mpButton.setAttribute("aria-expanded", "false");
  if (refocus) sel._mpButton.focus();
}

function openPicker(sel) {
  document.querySelectorAll("select[data-picker]").forEach(o => { if (o !== sel) closePicker(o); });
  const pop = sel._mpPopover;
  renderPickerList(sel);
  pop.style.left = "0px";
  pop.hidden = false;
  sel._mpButton.setAttribute("aria-expanded", "true");
  // Keep it on screen: a picker near the right edge of a phone opened half
  // off the viewport.
  const r = pop.getBoundingClientRect();
  const over = r.right - (document.documentElement.clientWidth - 8);
  if (over > 0) pop.style.left = `${-Math.min(over, r.left - 8)}px`;
  pop.querySelector(".mp-opt input")?.focus();
}

function enhanceMultiSelect(sel) {
  if (!sel || sel._mpButton) return;
  const wrap = document.createElement("span");
  wrap.className = "mp";
  const btn = document.createElement("button");
  btn.type = "button";
  btn.className = "mp-btn";
  btn.id = sel.id + "-button";
  btn.setAttribute("aria-haspopup", "true");
  btn.setAttribute("aria-expanded", "false");
  const labelId = sel.getAttribute("aria-labelledby");
  if (labelId) btn.setAttribute("aria-labelledby", `${labelId} ${btn.id}`);
  const pop = document.createElement("div");
  pop.className = "mp-pop";
  pop.hidden = true;
  pop.setAttribute("role", "group");
  if (labelId) pop.setAttribute("aria-labelledby", labelId);
  wrap.append(btn, pop);
  sel.after(wrap);
  sel._mpButton = btn;
  sel._mpPopover = pop;
  btn.onclick = () => (pop.hidden ? openPicker(sel) : closePicker(sel));
  pop.addEventListener("keydown", e => {
    if (e.key === "Escape") { e.preventDefault(); closePicker(sel, true); }
  });
  btn.addEventListener("keydown", e => {
    if (e.key === "Escape") closePicker(sel);
    if (e.key === "ArrowDown" && pop.hidden) { e.preventDefault(); openPicker(sel); }
  });
  // addEventListener, not onchange: the tab wiring owns sel.onchange.
  sel.addEventListener("change", () => syncMultiPicker(sel));
  syncMultiPicker(sel);
}

// One document listener closes whichever picker is open on an outside press.
document.addEventListener("pointerdown", e => {
  document.querySelectorAll("select[data-picker]").forEach(sel => {
    const wrap = sel._mpButton && sel._mpButton.parentElement;
    if (wrap && !wrap.contains(e.target)) closePicker(sel);
  });
});

function buildTabsAndPanels() {
  const tabsEl = document.getElementById("tabs");
  const panelsEl = document.getElementById("tab-panels");
  TABS.forEach((t, i) => {
    const b = document.createElement("button");
    b.className = "tab" + (i === 0 ? " tab--selected" : "");
    b.textContent = t.label; b.dataset.tab = t.id;
    b.onclick = () => switchTab(t.id);
    tabsEl.appendChild(b);

    const panel = document.createElement("div");
    panel.id = "panel-" + t.id;
    panel.style.display = i === 0 ? "block" : "none";

    // Special panels that need extra containers beyond charts
    if (t.id === "table") {
      panel.innerHTML = `
        <div class="chart-card model-table-scroll">
          <table id="model-table" class="model-table">
            <thead id="model-table-head"></thead>
            <tbody id="model-table-body"></tbody>
          </table>
        </div>`;
    } else if (t.id === "compare") {
      panel.innerHTML = `
        <div class="chart-card"><div id="chart-radar" style="min-height:400px"></div></div>
        <div id="compare-raw-table" class="chart-card" style="overflow-x:auto;padding:16px;"></div>`;
    } else if (t.id === "recommend") {
      panel.innerHTML = `<div id="recommend-cards" class="chart-card" style="padding:16px;"></div>`;
    } else if (t.id === "economics") {
      // One container per view. The captions are created HERE, empty, so
      // renderCaptions fills them in place instead of inserting a sibling
      // before some card of another view.
      ECON_VIEWS.forEach((v, j) => {
        const box = document.createElement("div");
        box.id = "econ-view-" + v.view;
        box.style.display = j === 0 ? "block" : "none";
        (v.sections || [v]).forEach(sec => {
          (sec.captions || []).forEach(key => {
            const cap = document.createElement("div");
            cap.className = "chart-caption";
            cap.dataset.caption = key;
            box.appendChild(cap);
          });
          (sec.charts || []).forEach(c => {
            const card = document.createElement("div");
            card.className = "chart-card";
            const div = document.createElement("div");
            div.id = "chart-" + c;
            div.style.minHeight = (ECON_CHART_MIN_HEIGHT[c] || 460) + "px";
            if (ECON_CHART_MIN_HEIGHT[c]) {
              // Inline !important beats the site-wide clamp's stylesheet
              // !important even when a browser still holds an older shell.css
              // (no version query) without the chart--own-height rule.
              div.style.setProperty("min-height", ECON_CHART_MIN_HEIGHT[c] + "px", "important");
              div.classList.add("chart--own-height");
              div.style.setProperty("--chart-min", ECON_CHART_MIN_HEIGHT[c] + "px");
            }
            card.appendChild(div);
            box.appendChild(card);
          });
          (sec.html || []).forEach(h => {
            const card = document.createElement("div");
            card.className = "chart-card";
            card.id = "econ-html-" + h;
            card.style.cssText = "overflow-x:auto;padding:16px;";
            box.appendChild(card);
          });
        });
        panel.appendChild(box);
      });
    } else {
      panel.innerHTML = t.charts.map(c =>
        `<div class="chart-card"><div id="chart-${c}" style="min-height:400px"></div></div>`
      ).join("");
    }
    panelsEl.appendChild(panel);
  });
}

// Tabs that read none of PROVIDER / MIN SCORE / SEARCH — mirrors
// static_helpers.TABS_WITHOUT_GLOBAL_FILTERS.
const TABS_WITHOUT_GLOBAL_FILTERS = ["recommend", "local", "image", "video", "economics"];

// Show/hide per-tab control rows
function showTabControls(id) {
  // The global filter bar lives outside #tab-panels, so nothing hid it on the
  // four tabs that ignore it: ?tab=image&p=Anthropic&q=45 showed
  // "Anthropic · ≥ 45" over a chart plotting 72 models from a dozen providers.
  // Only the filters go (.export-only, assets/style.css): ↓CSV sits in the
  // same bar, and hiding all of it made those tabs' exports unreachable.
  const globalFilters = document.querySelector(".filters");
  if (globalFilters) {
    globalFilters.classList.toggle("export-only",
      TABS_WITHOUT_GLOBAL_FILTERS.includes(id));
  }
  // Hide all tab control rows first
  document.querySelectorAll('[id^="tab-controls-"]').forEach(el => {
    el.style.display = "none";
  });
  // Hide recommend-specific rows
  const provRow = document.getElementById("recommend-providers-row");
  const hwRow = document.getElementById("recommend-hw-row");
  if (provRow) provRow.style.display = "none";
  if (hwRow) hwRow.style.display = "none";
  // The budget answer block lives outside #tab-panels, so it needs hiding too
  // Coming back to Budget with unchanged inputs skips the re-render (the
  // per-tab memo), so the card is re-shown here rather than by the render.
  const budgetAnswer = document.getElementById("budget-answer");
  if (budgetAnswer) {
    budgetAnswer.style.display =
      id === "budget" && budgetAnswer.hasChildNodes() ? "block" : "none";
  }

  // Overview's X AXIS lives in the global bar (index.html), not a row of its own.
  const xaxisFg = document.getElementById("overview-xaxis-fg");
  if (xaxisFg) xaxisFg.style.display = id === "overview" ? "" : "none";

  // Show controls for the active tab
  const ctrl = document.getElementById("tab-controls-" + id);
  if (ctrl) ctrl.style.display = "flex";
  if (id === "economics") syncEconControls(currentEconView());

  // For Agent Stack, also show providers/hw rows based on current mode
  if (id === "recommend") {
    const mode = document.querySelector('input[name="recommend-mode"]:checked')?.value || "api";
    if (provRow) provRow.style.display = mode !== "local" ? "flex" : "none";
    if (hwRow) hwRow.style.display = (mode === "hybrid" || mode === "hybrid2" || mode === "local") ? "flex" : "none";
  }
}

const VALID_TABS = TABS.map(t => t.id);

function switchTab(id) {
  // An unknown id used to hide EVERY panel — `display = t.id === id` matches
  // nothing — leaving the header, stat bar and filter row above a blank page
  // with no error. Not hypothetical: `insights`, `performance` and `embeddings`
  // were all live tab values this app once emitted into share URLs. The Dash
  // side has had _VALID_TABS since commit 82effa0; this side never got it.
  if (!VALID_TABS.includes(id)) id = VALID_TABS[0];
  // Close the model detail panel. It was only ever cleared by its own close
  // button, so it stayed open — and still armed to an LLM with a live "Add to
  // Compare" — over the Video Gen and Image Gen tabs.
  const panel = document.getElementById("detail-panel");
  if (panel) panel.className = "detail-panel";
  window.AF.detailModel = null;
  window.AF.state.tab = id;
  document.querySelectorAll(".tab").forEach(b => {
    const on = b.dataset.tab === id;
    b.classList.toggle("tab--selected", on);
    // On a phone the strip scrolls sideways: keep the active tab in view
    // (a restored ?tab=video otherwise opened with its tab off-screen).
    if (on && b.parentElement && b.parentElement.scrollWidth > b.parentElement.clientWidth) {
      const strip = b.parentElement;
      const l = b.offsetLeft - strip.offsetLeft, r = l + b.offsetWidth;
      if (l < strip.scrollLeft) strip.scrollLeft = l - 16;
      else if (r > strip.scrollLeft + strip.clientWidth) strip.scrollLeft = r - strip.clientWidth + 16;
    }
  });
  TABS.forEach(t => {
    document.getElementById("panel-" + t.id).style.display = t.id === id ? "block" : "none";
  });
  showTabControls(id);
  if (id === "economics") showEconView(currentEconView());
  // First visit: draw the pre-rendered figures now, into a panel that is
  // already visible, so Plotly measures the real width. Drawing all twelve
  // into display:none panels at init laid every one out at Plotly's 700 px
  // default and jumped to full width 60 ms after each tab switch.
  loadStaticFigures(id);
  // A plot drawn while hidden (a Python answer that landed after the user left
  // its tab) still needs a resize. Next frame, once layout has the width —
  // not a 60 ms timer, which showed the 700 px chart for four frames.
  requestAnimationFrame(() => fitPlotsIn(id));
  // Re-render active tab with current filters once Pyodide is ready. This also
  // writes the tab into the URL (syncUrl).
  rerenderActiveFilterCharts();
}

// Resize every drawn plot in a panel whose width no longer matches its box.
// Plotly.Plots.resize defers its work by 100 ms; relayout({autosize}) does the
// same thing now. A plot that already fits is left alone, so an ordinary tab
// switch costs nothing.
function fitPlotsIn(tabId) {
  document.querySelectorAll("#panel-" + tabId + " .js-plotly-plot").forEach(el => {
    const box = el.clientWidth;
    const drawn = el._fullLayout && el._fullLayout.width;
    if (!box || (drawn && Math.abs(drawn - box) < 2)) return;
    if (el.layout && el.layout.width) return;          // a fixed-width figure
    try { Plotly.relayout(el, { autosize: true }); } catch (e) { console.warn("resize:", e); }
  });
}

// Draw a tab's pre-rendered figures, once. Nothing is fetched for tabs the
// visitor never opens.
function loadStaticFigures(tabId) {
  const tab = TABS.find(t => t.id === tabId);
  if (!tab) return Promise.resolve();
  // Economics draws only the VISIBLE view: a figure drawn into a hidden view
  // container would lay out at Plotly's 700 px default.
  const econ = tabId === "economics"
    ? ECON_VIEWS.find(v => v.view === currentEconView()) : null;
  if (econ) loadEconHtml(econ);
  const charts = econ ? econ.charts : tab.charts;
  return Promise.all(charts
    .filter(c => !window.AF.drawn["chart-" + c])
    .map(c => {
      window.AF.drawn["chart-" + c] = "loading";     // one fetch per chart
      // Overview's one div shows the pre-built figure of the X AXIS in force,
      // which a restored ?x=speed link sets before the first draw.
      const fig = tabId === "overview" && c === "pareto"
        ? (OVERVIEW_FIGURES[currentOverviewX()] || c) : c;
      return renderFigure("chart-" + c, fig).catch(e => {
        if (window.AF.drawn["chart-" + c] === "loading") delete window.AF.drawn["chart-" + c];
        console.error(`figure ${c} failed:`, e);
      });
    }));
}

// A figure that sets layout.height keeps it. Plotly's responsive resize
// (Plots.resize) deletes layout.height whenever layout.width is unset and
// re-reads the height from the div, which has none of its own, so after any
// window resize a 640 px chart fell to Plotly's 450 default (clipped by the
// card) or collapsed its plot area under the legend. Giving the div the
// figure's height makes that re-read return the figure's own number. A
// figure without a height clears it.
function pinFigureHeight(divId, layout) {
  const el = document.getElementById(divId);
  if (!el) return;
  const h = Number(layout && layout.height);
  el.style.height = h > 0 ? `${h}px` : "";
  // A pinned figure also owns its box's MIN height: the site-wide clamp
  // (shell.css, ~56vh) otherwise left a short figure — Run Local's ranking of
  // five models — sitting on 100-200px of empty card.
  if (h > 0) {
    el.classList.add("chart--own-height");
    if (!ECON_CHART_MIN_HEIGHT[divId.replace(/^chart-/, "")]) el.style.setProperty("--chart-min", `${h}px`);
  } else if (!ECON_CHART_MIN_HEIGHT[divId.replace(/^chart-/, "")]) {
    el.classList.remove("chart--own-height");
    el.style.removeProperty("--chart-min");
  }
}

// A figure may carry layout.meta.narrow = {max_width, data: {index: trace
// update}, layout: {key: value}} (Labs margins and commitments): the patch
// that keeps it legible when drawn narrower than max_width (a phone). It is
// applied to a copy, never to the cached figure; an object value is merged
// one level deep into the layout key, anything else replaces it.
function narrowFigure(fig, width) {
  const n = fig.layout && fig.layout.meta && fig.layout.meta.narrow;
  let out = fig;
  if (n && width > 0 && width < n.max_width) {
    const data = fig.data.map((t, i) =>
      (n.data && n.data[i]) ? Object.assign({}, t, n.data[i]) : t);
    const layout = Object.assign({}, fig.layout);
    for (const [k, v] of Object.entries(n.layout || {})) {
      const cur = layout[k];
      layout[k] = (v && typeof v === "object" && !Array.isArray(v)
                   && cur && typeof cur === "object" && !Array.isArray(cur))
        ? Object.assign({}, cur, v) : v;
    }
    out = { data, layout };
  }
  return phoneFigure(out, width);
}

// Below PHONE_PX every figure gets the same treatment, so no chart has to
// remember it: a desktop title runs 725-1380 px and Plotly titles neither wrap
// nor clip, so on a 356 px phone plot they ran off the card on every tab;
// point-label text traces collided and ran off the left edge; a legend parked
// a paper fraction under the axis landed on rotated tick labels. Here:
//   - the title keeps its headline only (the grey <span> subtitle is the
//     desktop key; the caption above the card carries the same facts), wrapped
//     at word boundaries to the plot width;
//   - pure text traces (point labels) are hidden and "markers+text" loses its
//     text; hover still names every mark. layout.meta.keep_text opts out;
//   - an explicit tick list is thinned until it fits without rotating;
//   - the legend goes under everything, pinned to the figure's bottom edge,
//     with the bottom margin and height grown by the rows it needs.
// Applied to a copy; the cached figure is never touched.
const PHONE_PX = 600;
const PHONE_TITLE_CHAR_PX = 8.4;      // 14 px Inter, average glyph
const PHONE_LEGEND_ROW_PX = 22;

function phoneTitle(text, width) {
  const head = String(text || "").split(/<span|<br>/i)[0].replace(/\s+/g, " ").trim();
  const max = Math.max(12, Math.floor((width - 32) / PHONE_TITLE_CHAR_PX));
  const lines = [];
  let cur = "";
  head.split(" ").forEach(w => {
    if (cur && (cur + " " + w).length > max) { lines.push(cur); cur = w; }
    else cur = cur ? cur + " " + w : w;
  });
  if (cur) lines.push(cur);
  return lines;
}

function legendEntries(data) {
  const seen = new Set();
  const names = [];
  data.forEach(t => {
    if (t.showlegend === false || t.visible === false || !t.name) return;
    if (t.showlegend !== true && (t.type === "pie" || t.type === "treemap")) return;
    const key = t.legendgroup ? "g:" + t.legendgroup : "n:" + t.name + names.length;
    if (seen.has(key)) return;
    seen.add(key);
    names.push(String(t.name).replace(/<[^>]*>/g, ""));
  });
  return names;
}

function phoneFigure(fig, width) {
  if (!(width > 0) || width >= PHONE_PX || !fig || !fig.layout) return fig;
  const src = fig.layout;
  const keepText = !!(src.meta && src.meta.keep_text);
  const layout = Object.assign({}, src);
  const margin = Object.assign({ l: 56, r: 28, t: 52, b: 52 }, src.margin || {});
  let height = Number(src.height) || 0;

  // Title: headline only, wrapped.
  const title = src.title && (typeof src.title === "string" ? { text: src.title } : src.title);
  if (title && title.text) {
    const lines = phoneTitle(title.text, width);
    layout.title = Object.assign({}, title, {
      text: lines.join("<br>"),
      font: Object.assign({}, title.font || {}, { size: 14 }),
      pad: Object.assign({}, title.pad || {}, { l: 12 }),
    });
    const extra = (lines.length - 1) * 18;
    if (extra > 0) { margin.t += extra; if (height) height += extra; }
  }

  // Point labels.
  const data = fig.data.map(t => {
    const isScatter = !t.type || t.type === "scatter" || t.type === "scattergl";
    if (keepText || !isScatter || typeof t.mode !== "string" || !t.mode.includes("text")) return t;
    if (t.mode === "text") return Object.assign({}, t, { visible: false });
    return Object.assign({}, t, { mode: t.mode.split("+").filter(m => m !== "text").join("+") });
  });

  // Annotations: point-label plates go the way of text traces; a "note"
  // (constants.size_note) keeps the leading " · " segments that fit; other
  // multi-line paper notes keep their first line.
  if (Array.isArray(src.annotations) && !keepText) {
    const maxChars = Math.floor((width - 24) / 5.6);
    layout.annotations = src.annotations.filter(a => a.name !== "point-label").map(a => {
      if (a.name === "note") {
        const segs = String(a.text || "").split("  ·  ");
        let txt = segs[0];
        for (const sgm of segs.slice(1)) {
          if ((txt + "  ·  " + sgm).length > maxChars) break;
          txt += "  ·  " + sgm;
        }
        return Object.assign({}, a, { text: txt });
      }
      return a;
    });
  }

  // Explicit tick lists: thin until they fit flat.
  const maxTicks = Math.max(3, Math.floor((width - margin.l - margin.r) / 52));
  Object.keys(layout).filter(k => /^xaxis\d*$/.test(k)).forEach(k => {
    const ax = layout[k];
    if (!ax || !Array.isArray(ax.tickvals) || ax.tickvals.length <= maxTicks) return;
    const step = Math.ceil(ax.tickvals.length / maxTicks);
    const keep = (_, i) => i % step === 0;
    layout[k] = Object.assign({}, ax, {
      tickvals: ax.tickvals.filter(keep),
      ticktext: Array.isArray(ax.ticktext) ? ax.ticktext.filter(keep) : ax.ticktext,
      tickangle: 0,
    });
  });

  // Legend under everything.
  const names = src.showlegend === false ? [] : legendEntries(data);
  if (names.length) {
    const usable = width - 16;
    let rows = 1, x = 0;
    names.forEach(nm => {
      const w = 34 + Math.min(nm.length, 22) * 6.2;
      if (x && x + w > usable) { rows += 1; x = 0; }
      x += w;
    });
    const hasTitle = !!(src.legend && src.legend.title && src.legend.title.text);
    const legendH = (rows + (hasTitle ? 1 : 0)) * PHONE_LEGEND_ROW_PX + 8;
    const leg = Object.assign({}, src.legend || {});
    layout.legend = Object.assign(leg, {
      orientation: "h", x: 0, xanchor: "left", xref: "container",
      y: 0, yanchor: "bottom", yref: "container",
      font: Object.assign({}, leg.font || {}, { size: 10 }),
    });
    // Room for the tick labels and the x title's lines above the legend.
    const xt = layout.xaxis && layout.xaxis.title;
    const xtText = String((xt && (xt.text || xt)) || "");
    const xtLines = xtText ? xtText.split(/<br>/i).length : 0;
    const oldB = margin.b;
    margin.b = 30 + xtLines * 17 + legendH;
    // Keep the plot area the desktop figure had (or a phone default).
    height = Math.max(320, (height || 440) - oldB + margin.b);
  }
  layout.margin = margin;
  if (height) layout.height = height;
  return { data, layout };
}

async function renderFigure(divId, figId) {
  let fig = window.AF.figCache[figId];
  if (!fig) {
    const r = await fetch(`figures/${figId}.json?v=${window.AF.version || ""}`);
    fig = await r.json();
    window.AF.figCache[figId] = fig;
  }
  // The fetch can outlive a Python render of the same div; the live answer wins.
  if (window.AF.drawn[divId] === "py") return;
  window.AF.drawn[divId] = "static";
  const host = document.getElementById(divId);
  const shown = narrowFigure(fig, host ? host.clientWidth : 0);
  pinFigureHeight(divId, shown.layout);
  await Plotly.react(divId, shown.data, shown.layout, PLOT_CONFIG);
  // react() drops event handlers, and the Python render that re-attaches the
  // click may be skipped by its memo.
  if (divId === "chart-pareto") attachParetoClickHandler();
  if (divId === "chart-econ_serve") attachEconServeClick();
}

// A view's {html} figures (G's ledger): JSON built and escaped in Python,
// fetched once per figure id.
function loadEconHtml(view) {
  (view.html || []).forEach(async h => {
    const host = document.getElementById("econ-html-" + h);
    if (!host || host.dataset.loaded) return;
    host.dataset.loaded = "1";
    try {
      const r = await fetch(`figures/${h}.json?v=${window.AF.version || ""}`);
      const j = await r.json();
      host.innerHTML = typeof j.html === "string" ? j.html : "";
    } catch (e) {
      delete host.dataset.loaded;
      console.error(`figure ${h} failed:`, e);
    }
  });
}

// Show one Economics view: its container, its control spans, its figures
// (drawn once, now that the container is visible), then a resize pass.
function syncEconControls(view) {
  const v = ECON_VIEWS.find(x => x.view === view) || ECON_VIEWS[0];
  ECON_CONTROL_SPANS.forEach(id => {
    const el = document.getElementById(id);
    if (el) el.style.display = (v.controls || []).includes(id) ? "inline-flex" : "none";
  });
}

function showEconView(view) {
  const v = ECON_VIEWS.find(x => x.view === view) || ECON_VIEWS[0];
  ECON_VIEWS.forEach(x => {
    const box = document.getElementById("econ-view-" + x.view);
    if (box) box.style.display = x.view === v.view ? "block" : "none";
  });
  syncEconControls(v.view);
  const drawn = loadStaticFigures("economics");
  requestAnimationFrame(() => fitPlotsIn("economics"));
  return drawn;
}

// A measured point carries its InferenceX run link (customdata[1], raw).
// Only a GitHub Actions run of SemiAnalysisAI/InferenceX is ever opened.
const IX_RUN_PREFIX = "https://github.com/SemiAnalysisAI/InferenceX/actions/runs/";
function attachEconServeClick() {
  const div = document.getElementById("chart-econ_serve");
  if (!div || !div.on) return;
  div.removeAllListeners && div.removeAllListeners("plotly_click");
  div.on("plotly_click", (ev) => {
    const cd = ev.points?.[0]?.customdata;
    const url = Array.isArray(cd) ? String(cd[1] || "") : "";
    if (url.startsWith(IX_RUN_PREFIX) && /^\d+\/?$/.test(url.slice(IX_RUN_PREFIX.length))) {
      window.open(url, "_blank", "noopener");
    }
  });
}

async function loadManifest() {
  const m = await (await fetch("figures/manifest.json", { cache: "no-store" })).json();
  window.AF.manifest = m;
  for (const [name, hex] of Object.entries(m.auto_provider_colors || {})) {
    if (!(name in PROVIDER_COLORS)) PROVIDER_COLORS[name] = hex;
  }
  window.AF.version = m.version || "";
  window.AF.codeVersion = m.code_version || "";
  window.AF.generatedIso = m.generated_iso || null;
  document.getElementById("stat-model-count").textContent = m.model_count;
  renderCoverageNote(m.coverage);
  document.getElementById("stat-provider-count").textContent = m.provider_count;
  document.getElementById("stat-floor-price").textContent = m.floor_price;
  // The floor and the table's price header name the workload MIX they are
  // computed at; refreshMixInfo() rewrites both when the visitor changes it.
  if (m.floor_price_label) document.getElementById("stat-floor-label").textContent = m.floor_price_label;
  window.AF.mixInfo = { short: null, table_header: m.table_price_header || null,
                        floor_label: m.floor_price_label || null };
  document.getElementById("stat-peak-quality").textContent = m.peak_quality;
  // The Budget floor slider ends at the catalogue's peak (rounded up), so
  // every position it offers can match a model; the HTML max is a fallback.
  const budgetSlider = document.getElementById("budget-min-intelligence");
  if (budgetSlider && Number(m.budget_slider_max) > 0) {
    budgetSlider.max = String(m.budget_slider_max);
    if (Number(budgetSlider.value) > Number(m.budget_slider_max)) budgetSlider.value = budgetSlider.max;
  }
  const sel = document.getElementById("filter-provider");
  m.provider_options.forEach(o => {
    const opt = document.createElement("option");
    opt.value = o.value; opt.textContent = o.label; sel.appendChild(opt);
  });
  // Populate radar-model-select from manifest
  const radarSel = document.getElementById("radar-model-select");
  if (radarSel && m.model_options) {
    chartedFirst(m.model_options, m.diverse5 || []).forEach(o => {
      const opt = document.createElement("option");
      opt.value = o.value; opt.textContent = o.label;
      if (m.diverse5 && m.diverse5.includes(o.value)) opt.selected = true;
      radarSel.appendChild(opt);
    });
  }
  // Populate image/video provider filters from manifest (dynamic, survives catalog refreshes)
  const imgProvSel = document.getElementById("image-provider-filter");
  if (imgProvSel && m.image_providers) {
    imgProvSel.innerHTML = "";
    m.image_providers.forEach(p => {
      const opt = document.createElement("option");
      opt.value = p; opt.textContent = p; imgProvSel.appendChild(opt);
    });
  }
  const vidProvSel = document.getElementById("video-provider-filter");
  if (vidProvSel && m.video_providers) {
    vidProvSel.innerHTML = "";
    m.video_providers.forEach(p => {
      const opt = document.createElement("option");
      opt.value = p; opt.textContent = p; vidProvSel.appendChild(opt);
    });
  }
  // Tag filters come from the manifest for the same reason the provider lists
  // do: a hardcoded option outlives the data. The image "Fast" tag matched zero
  // models for months and the UI blamed the user for it.
  // MIN SCORE options ride the manifest so the <select> can hold the exact
  // percentile a preset sets. Snapping 52.7 down to 50 made "Top 10%" return
  // 15.5% of the catalogue under a label that is a precise numeric claim.
  const qSel = document.getElementById("filter-quality");
  if (qSel && Array.isArray(m.quality_options) && m.quality_options.length) {
    const current = qSel.value;
    qSel.replaceChildren(...m.quality_options.map(o => {
      const opt = document.createElement("option");
      opt.value = String(o.value); opt.textContent = o.label;
      return opt;
    }));
    if (current) qSel.value = current;
  }
  const effSel = document.getElementById("filter-effort");
  if (effSel && Array.isArray(m.effort_options) && m.effort_options.length) {
    const current = effSel.value;
    effSel.replaceChildren(...m.effort_options.map(o => {
      const opt = document.createElement("option");
      opt.value = o.value; opt.textContent = o.label;
      return opt;
    }));
    if (current) effSel.value = current;
  }
  // WEIGHTS (All | Open | Closed) rides the manifest like EFFORT.
  const wSel = document.getElementById("filter-weights");
  if (wSel && Array.isArray(m.weights_options) && m.weights_options.length) {
    const current = wSel.value;
    wSel.replaceChildren(...m.weights_options.map(o => {
      const opt = document.createElement("option");
      opt.value = o.value; opt.textContent = o.label;
      return opt;
    }));
    if (current) wSel.value = current;
  }
  // MIX presets ride the manifest with their sources (data/workload_mix.py),
  // so a preset's numbers and its citation live in one place.
  const mixSel = document.getElementById("filter-mix");
  if (mixSel && Array.isArray(m.mix_options) && m.mix_options.length) {
    const current = mixSel.value;
    mixSel.replaceChildren(...m.mix_options.map(o => {
      const opt = document.createElement("option");
      opt.value = o.value; opt.textContent = o.label; opt.title = o.title || "";
      return opt;
    }));
    mixSel.value = current || m.default_mix || m.mix_options[0].value;
  }
  fillEconControls(m.econ_serve_options);
  fillEconComputeControls(m.econ_compute_options);
  fillTagSelect("image-tag-filter", m.image_tags);
  fillTagSelect("video-tag-filter", m.video_tags);
  // Video arenas come from the manifest for the same reason the tags do: a
  // hardcoded <option> outlives the data behind it.
  const vidModeSel = document.getElementById("video-mode-filter");
  if (vidModeSel && Array.isArray(m.video_modes) && m.video_modes.length) {
    vidModeSel.replaceChildren(...m.video_modes.map(o => {
      const opt = document.createElement("option");
      opt.value = o.value; opt.textContent = o.label;
      return opt;
    }));
  }
  renderCaptions(m.captions);
}

// Economics › Serve controls, every option and default from the manifest
// (data/serving_cost.serve_options): no number is declared here.
function fillEconControls(o) {
  if (!o) return;
  const gpu = document.getElementById("econ-serve-gpu");
  if (gpu && Array.isArray(o.gpus)) {
    const current = gpu.value;
    gpu.replaceChildren(...o.gpus.map(g => {
      const opt = document.createElement("option");
      opt.value = g.value; opt.textContent = g.label; opt.title = g.title || "";
      return opt;
    }));
    gpu.value = current || o.default_gpu;
    if (!gpu.value) gpu.value = o.default_gpu;
  }
  // InferenceX's marks are large-hyperscaler-volume figures; the titles say so.
  const bl = document.getElementById("econ-serve-basis-label");
  if (bl) bl.title = o.basis_title || "";
  (o.bases || []).forEach(b => {
    const inp = document.querySelector(`input[name="econ-serve-basis"][value="${b.value}"]`);
    if (inp && inp.parentElement) inp.parentElement.title = b.title || "";
  });
  if (!document.querySelector('input[name="econ-serve-basis"]:checked')) {
    const b = document.querySelector(`input[name="econ-serve-basis"][value="${o.default_basis}"]`);
    if (b) b.checked = true;
  }
  if (!document.querySelector('input[name="local-rate-basis"]:checked')) {
    const b = document.querySelector(`input[name="local-rate-basis"][value="${o.default_local_basis}"]`);
    if (b) b.checked = true;
  }
  const u = document.getElementById("econ-util");
  if (u) {
    u.min = String(o.util_min); u.max = String(o.util_max); u.step = String(o.util_step);
    if (!u.dataset.userSet) u.value = String(o.default_util_pct);
    u.title = o.util_title || "";
    const lbl = document.getElementById("econ-util-label");
    if (lbl) lbl.title = o.util_title || "";
    const out = document.getElementById("econ-util-value");
    if (out) out.textContent = u.value + "%";
  }
}

// Economics › Compute controls (data/gpu_tco.compute_options). The GPU and
// PRESET selects are filled here; the seven boxes stay EMPTY and show the
// resolved default as a placeholder, with its source / as-of / status as the
// tooltip, so the browser declares no default and sends null for an empty box.
function fillEconComputeControls(o) {
  if (!o) return;
  window.AF.econComputeOpts = o;
  const fill = (id, items, dflt) => {
    const sel = document.getElementById(id);
    if (!sel || !Array.isArray(items)) return;
    const current = sel.value;
    sel.replaceChildren(...items.map(g => {
      const opt = document.createElement("option");
      opt.value = g.value; opt.textContent = g.label; opt.title = g.title || "";
      return opt;
    }));
    sel.value = current || dflt;
    if (!sel.value) sel.value = dflt;
  };
  fill("econ-compute-gpu", o.gpus, o.default_gpu);
  fill("econ-compute-preset", o.presets, o.default_preset);
  // Each box's min/max are the bounds Python clamps a typed value to
  // (gpu_tco.*_RANGE via compute_options().bounds), so they cannot drift.
  const b = o.bounds || {};
  [["econ-compute-life", b.life], ["econ-compute-rate", b.rate_pct],
   ["econ-compute-capex", b.capex_k], ["econ-compute-kw", b.it_kw],
   ["econ-compute-pue", b.pue], ["econ-compute-kwh", b.usd_per_kwh],
   ["econ-compute-colo", b.colo]].forEach(([id, r]) => {
    const el = document.getElementById(id);
    if (!el || !Array.isArray(r) || r.length !== 2) return;
    el.min = String(r[0]); el.max = String(r[1]);
  });
  syncEconComputePlaceholders();
}

const ECON_COMPUTE_BOXES = ["econ-compute-life", "econ-compute-rate", "econ-compute-capex",
  "econ-compute-kw", "econ-compute-pue", "econ-compute-kwh", "econ-compute-colo"];

function syncEconComputePlaceholders() {
  const o = window.AF.econComputeOpts;
  if (!o) return;
  const gpu = document.getElementById("econ-compute-gpu")?.value || o.default_gpu;
  const preset = document.getElementById("econ-compute-preset")?.value || o.default_preset;
  const g = (o.defaults || {})[gpu] || {};
  const p = (o.preset_defaults || {})[preset] || {};
  const f = o.facility || {};
  const set = (id, value, title) => {
    const el = document.getElementById(id);
    if (!el) return;
    el.placeholder = value === null || value === undefined ? "—" : String(value);
    el.title = title || "";
    const lbl = document.getElementById(id + "-label");
    if (lbl) lbl.title = title || "";
  };
  set("econ-compute-life", p.life_years, p.life_title);
  set("econ-compute-rate", p.rate_pct, p.rate_title);
  set("econ-compute-capex", g.capex_k, g.capex_title);
  set("econ-compute-kw", g.it_kw, g.kw_title);
  set("econ-compute-pue", f.pue?.value, f.pue?.title);
  set("econ-compute-kwh", f.usd_per_kwh?.value, f.usd_per_kwh?.title);
  set("econ-compute-colo", f.colo_usd_kw_month?.value, f.colo_usd_kw_month?.title);
}

// Fill one caption element from the manifest: the short reading guide, then a
// closed "Method & sources" <details> with the method, sources and caveats
// (captions.py METHODS). Written as text nodes and <a> elements, never markup;
// the links were split out in Python (captions.link_segments).
function fillCaption(el, key) {
  const m = window.AF.manifest || {};
  const text = (m.captions || {})[key];
  if (!el || !text) return false;
  const lede = document.createElement("span");
  lede.className = "chart-caption__lede";
  lede.textContent = text;
  const kids = [lede];
  const paras = (m.caption_methods || {})[key];
  if (Array.isArray(paras) && paras.length) {
    const box = document.createElement("details");
    box.className = "caption-method";
    const sum = document.createElement("summary");
    sum.textContent = "Method & sources";
    box.appendChild(sum);
    paras.forEach(segs => {
      const p = document.createElement("p");
      (segs || []).forEach(seg => {
        if (typeof seg === "string") { p.appendChild(document.createTextNode(seg)); return; }
        if (!seg) return;
        if (/^https:\/\//.test(seg.href || "")) {
          const a = document.createElement("a");
          a.href = seg.href; a.textContent = seg.text;
          a.target = "_blank"; a.rel = "noopener noreferrer";
          p.appendChild(a);
        } else {
          p.appendChild(document.createTextNode(seg.text || ""));
        }
      });
      box.appendChild(p);
    });
    kids.push(box);
  }
  el.replaceChildren(...kids);
  el.dataset.caption = key;
  return true;
}

function renderCaptions(captions) {
  if (!captions) return;
  Object.entries(TAB_CAPTIONS).forEach(([tab, keys]) => {
    const panel = document.getElementById("panel-" + tab);
    if (!panel) return;
    keys.slice().reverse().forEach((key, revIdx) => {
      if (!captions[key]) return;
      // Overview already owns #overview-desc, which swaps with the x-axis radio.
      if (key === "overview_price" && document.getElementById("overview-desc")) return;
      const existing = panel.querySelector(`[data-caption="${key}"]`);
      const el = existing || document.createElement("div");
      el.className = "chart-caption";
      fillCaption(el, key);
      if (!existing) {
        const cards = panel.querySelectorAll(".chart-card");
        const anchor = cards[keys.length - 1 - revIdx];
        panel.insertBefore(el, anchor || panel.firstChild);
      }
    });
  });
}

function fillQuantSelect(selectId, options, defaultValue) {
  const sel = document.getElementById(selectId);
  if (!sel || !Array.isArray(options)) return;
  sel.replaceChildren(...options.map(o => {
    const opt = document.createElement("option");
    // o is {label, value}: the label carries the "(lossy)" marker for Q3/Q2,
    // the value is what the Python side keys QUANT_BYTES by.
    opt.value = o.value; opt.textContent = o.label;
    // o.default lets Python carry the default with the options (CONTEXT,
    // SESSIONS) instead of this file naming a number. defaultValue stays for
    // the quant selects, whose default is a string literal in one place.
    if (o.default === true || (defaultValue != null && o.value === defaultValue)) {
      opt.selected = true;
    }
    return opt;
  }));
}

function fillTagSelect(selectId, tags) {
  const sel = document.getElementById(selectId);
  if (!sel) return;
  if (!Array.isArray(tags) || !tags.length) {
    // The <select> ships empty, so a manifest without this key is not a
    // no-op — it is a permanently blank control with nothing to say so.
    // Loud in the console beats a filter that looks broken.
    console.warn(`${selectId}: manifest carries no tag vocabulary; ` +
                 `the control will be empty until build_static.py is re-run`);
    return;
  }
  sel.innerHTML = "";
  tags.forEach(t => {
    const opt = document.createElement("option");
    opt.value = t.value;
    opt.textContent = t.label;
    sel.appendChild(opt);
  });
}

// ---- Pyodide boot ----

// Pyodide runs in a worker (docs/pyworker.js). On the main thread its boot
// blocked the UI for ~3.8s of a 4.7s startup — single stalls up to 1.8s — while
// the pre-rendered charts were already interactive at ~450ms, so hovering a
// bubble during startup felt like the mouse had frozen.
function bootPyodide() {
  const statusEl = document.getElementById("py-status");
  const setStatus = (text, show = true) => {
    if (!statusEl) return;
    statusEl.style.display = show ? "block" : "none";
    if (text) statusEl.textContent = text;
  };
  setStatus("warming up interactivity…");

  let worker;
  try {
    worker = new Worker("pyworker.js");
  } catch (err) {
    console.error("Pyodide worker failed to start:", err);
    setStatus("interactivity unavailable: " + err.message);
    return;
  }

  const pending = new Map();
  let nextId = 1;

  const rpc = (fn, args) => new Promise((resolve, reject) => {
    if (!window.AF.pyReady) { reject(new Error("python not ready")); return; }
    const id = nextId++;
    pending.set(id, { resolve, reject });
    worker.postMessage({ type: "call", id, fn, args });
  });

  window.AF.callPy = async (fn, ...args) => JSON.parse(await rpc(fn, args));
  window.AF.callPyRaw = (fn, ...args) => rpc(fn, args);

  worker.onmessage = (ev) => {
    const msg = ev.data || {};
    if (msg.type === "status") { setStatus(msg.text); return; }

    if (msg.type === "ready") {
      window.AF.pyReady = true;
      setStatus("", false);
      // Boot now starts before the controls are wired (it only needs the
      // manifest version), so wait for init() to finish before touching them.
      (window.AF.uiReady || Promise.resolve())
        .then(() => { setExportPending(false); return populateDynamicSelects(); })
        .then(rerenderActiveFilterCharts)
        .catch((e) => console.error("post-boot refresh failed:", e));
      return;
    }

    if (msg.type === "bootError") {
      console.error("Pyodide boot failed:", msg.message);
      setStatus("interactivity unavailable: " + msg.message);
      for (const { reject } of pending.values()) reject(new Error(msg.message));
      pending.clear();
      return;
    }

    if (msg.type === "result") {
      const entry = pending.get(msg.id);
      if (!entry) return;
      pending.delete(msg.id);
      if (msg.ok) entry.resolve(msg.value);
      else entry.reject(new Error(msg.error));
    }
  };

  worker.onerror = (err) => {
    console.error("Pyodide worker error:", err.message || err);
    setStatus("interactivity unavailable: " + (err.message || "worker error"));
  };

  worker.postMessage({ type: "boot", version: window.AF.version || "",
                       codeVersion: window.AF.codeVersion || "" });
}

// Write a preset's VRAM into a box. `userChange` is true only for a preset the
// visitor picked; the boot default must not clobber a figure they typed.
function setVramFromPreset(inputId, hw, userChange) {
  const el = document.getElementById(inputId);
  if (!el || !hw || hw.vram_gb == null) return;
  if (!userChange && el.dataset.userTyped === "1") return;
  el.value = hw.vram_gb;
  delete el.dataset.userTyped;
  syncVramNote(inputId, hw);
}

// "usable of N GB" beside the box, from data/local_models.memory_note. Shown
// only while the box holds the preset's own figure — the same test Dash makes —
// because a typed number is no longer the one the rule produced.
function syncVramNote(inputId, hw) {
  const el = document.getElementById(inputId);
  const note = document.getElementById(inputId + "-note");
  if (!el || !note) return;
  const n = hw && hw.memory_note;
  const show = !!n && el.value !== "" && Number(el.value) === Number(hw.vram_gb);
  note.textContent = show ? n.text : "";
  note.title = show ? n.title : "";
}

// ---- Populate selects that need data from Python ----
async function populateDynamicSelects() {
  try {
    const gpuOptions = await window.AF.callPy("gpu_options");
    const quantLevels = await window.AF.callPy("quant_options");
    const DEFAULT_GPU = "NVIDIA RTX 5090";
    const DEFAULT_QUANT = "Q4";
    // Every option carries its preset's hardware. Both preset handlers resolve
    // a change from this table in the same tick; the old per-change
    // local_hw_for_gpu call queued behind a running update_local for 1.2 s+.
    window.AF.gpuMeta = {};
    gpuOptions.forEach(o => {
      window.AF.gpuMeta[o.value] = {
        vram_gb: o.vram_gb, bandwidth_gbps: o.bandwidth_gbps,
        hw_type: o.hw_type, fp16_tflops: o.fp16_tflops ?? null,
        memory_note: o.memory_note ?? null,
        // InferenceX $/GPU-hr marks, null on cards it does not price.
        rate_own: o.rate_own ?? null, rate_rent: o.rate_rent ?? null,
        rate_source: o.rate_source ?? null, rate_date: o.rate_date ?? null,
      };
    });

    // local-gpu-preset
    const localGpu = document.getElementById("local-gpu-preset");
    if (localGpu) {
      localGpu.innerHTML = "";
      gpuOptions.forEach(o => {
        const opt = document.createElement("option");
        opt.value = o.value; opt.textContent = o.label;
        if (o.value === DEFAULT_GPU) opt.selected = true;
        localGpu.appendChild(opt);
      });
    }
    // recommend-gpu-preset
    const recGpu = document.getElementById("recommend-gpu-preset");
    if (recGpu) {
      recGpu.innerHTML = "";
      gpuOptions.forEach(o => {
        const opt = document.createElement("option");
        opt.value = o.value; opt.textContent = o.label;
        if (o.value === DEFAULT_GPU) opt.selected = true;
        recGpu.appendChild(opt);
      });
    }
    // Both quant selects, filled by ONE function.
    //
    // They were two copies of the same loop. When quant_levels became
    // quant_options and started returning {label, value} so Q3/Q2 could be
    // marked lossy, only the local-quant copy was updated — recommend-quant
    // kept assigning the whole object, so its <option value> serialised to the
    // string "[object Object]". Agent Stack then sent that as the quantisation
    // to update_recommend, calc_vram_gb raised KeyError('[object Object]'), and
    // every workflow with a local tier silently kept the previous API cards
    // while the radio and the hardware row both moved. One function now, so a
    // third select cannot drift.
    fillQuantSelect("local-quant", quantLevels, DEFAULT_QUANT);
    fillQuantSelect("recommend-quant", quantLevels, DEFAULT_QUANT);

    // CONTEXT and SESSIONS, filled the same way and for the same reason: the
    // choices and their defaults live in data/local_models.py, so neither shell
    // declares a hardware default of its own.
    try {
      const ctxOpts = await window.AF.callPy("context_options");
      fillQuantSelect("local-context", ctxOpts, null);
      const speedOpts = await window.AF.callPy("speed_mode_options");
      fillQuantSelect("local-speed-mode", speedOpts, null);
    } catch (e) { console.warn("context/slo options:", e); }

    // Default local HW meta, from the same table. A VRAM figure the visitor
    // typed while Python was still loading is theirs: only an actual preset
    // change may overwrite it.
    const hw = window.AF.gpuMeta[DEFAULT_GPU];
    if (hw) {
      window.AF.localHwMeta = hw;
      setRateFromPreset(false);
      setVramFromPreset("local-vram", hw, false);
      // Same default preset feeds the Agent Stack tab's VRAM cap.
      setVramFromPreset("recommend-vram", hw, false);
    }
    // What each select holds now is its default: stateUrl writes a key only
    // when the control has moved off it. Then the link's own Run Local keys.
    ["local-gpu-preset", "local-quant", "local-context", "local-speed-mode"].forEach(markDefault);
    applyLocalUrlState();

  } catch (e) {
    console.error("populateDynamicSelects failed:", e);
  }
}

// ---- Debounce helper ----
function debounce(fn, ms) { let t; return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); }; }
// Settle time for the per-tab controls (Run Local, Image, Video, Agent Stack).
const LOCAL_DEBOUNCE_MS = 150;

// ---- Relative time + freshness badge ----
function relativeTime(iso) {
  if (!iso) return "";
  const then = new Date(iso).getTime();
  if (Number.isNaN(then)) return "";
  const secs = Math.max(0, Math.round((Date.now() - then) / 1000));
  if (secs < 60) return "just now";
  const mins = Math.round(secs / 60);
  if (mins < 60) return `${mins} min ago`;
  const hrs = Math.round(mins / 60);
  if (hrs < 24) return `${hrs} hr ago`;
  const days = Math.round(hrs / 24);
  return `${days} day${days === 1 ? "" : "s"} ago`;
}

// ---- Toast ----
let _toastTimer;
function toast(msg) {
  const el = document.getElementById("toast");
  if (!el) return;
  el.textContent = msg;
  el.classList.add("show");
  clearTimeout(_toastTimer);
  _toastTimer = setTimeout(() => el.classList.remove("show"), 2600);
}

// ---- Refresh: pull latest published snapshot ----
async function doRefresh() {
  const btn = document.getElementById("btn-refresh");
  btn.classList.add("is-loading");
  try {
    const m = await (await fetch("figures/manifest.json", { cache: "no-store" })).json();
    if (m.version && m.version !== window.AF.version) {
      const u = new URL(location.href);
      u.searchParams.set("v", m.version);
      location.replace(u.toString());   // fresh figures + bundles + Pyodide reboot
      return;                            // navigating away; leave spinner on
    }
    // The DATA's age, like the badge. generatedIso is the build time, which a
    // freshness heartbeat moves without any scrape — so the toast and the badge
    // beside it could name two different ages for the same snapshot.
    toast("Already up to date — updated " +
          relativeTime((window.AF.manifest || {}).data_fetched_iso || window.AF.generatedIso));
  } catch (e) {
    console.error("refresh failed:", e);
    location.reload();                   // safe fallback
    return;
  }
  btn.classList.remove("is-loading");
}

function renderFreshness() {
  const el = document.getElementById("data-freshness");
  if (!el) return;
  const m = window.AF.manifest || {};
  // The DATA's age, not the build's. generatedIso is when the site was built,
  // and the hourly job rebuilds whenever any one of three datasets moves — so
  // on CI run 31558618824 two scrapers failed, only the image arena refreshed,
  // and a 5h-stale catalogue published under a badge reading "just now".
  const iso = m.data_fetched_iso || window.AF.generatedIso;
  if (!iso) { el.textContent = ""; el.title = ""; return; }

  // Recompute staleness in the BROWSER, not just at build time. The manifest's
  // stale_datasets is a snapshot from the moment the site was built, so on a
  // page left open — or a day when the hourly job stops running entirely — the
  // relative time aged honestly while the warning never appeared. A dataset
  // that has not refreshed in STALE_AFTER_HOURS is stale no matter what the
  // build thought.
  // Shipped by build_static.py from data/scrape_status.STALE_AFTER_HOURS. It
  // was hardcoded as 3 here, against a cron that claims hourly but whose p90
  // gap is 6.9h — so the badge warned about GitHub's scheduler, not the data.
  const STALE_AFTER_HOURS = Number(m.stale_after_hours) || 12;
  const ds0 = m.datasets || {};
  const stale = Array.from(new Set([
    ...(Array.isArray(m.stale_datasets) ? m.stale_datasets : []),
    ...Object.keys(ds0).filter(k => {
      const e = ds0[k] || {};
      if (e.ok === false || e.ok === null || !e.fetched_at) return true;
      const age = (Date.now() - new Date(e.fetched_at).getTime()) / 3600000;
      return !(age < STALE_AFTER_HOURS);
    }),
  ]));
  el.textContent = "Updated " + relativeTime(iso) + (stale.length ? "  ·  ⚠" : "");
  el.style.color = stale.length ? "#fbbf24" : "";

  const lines = [];
  const ds = ds0;
  const LABELS = { hosted: "Hosted LLMs", local: "Open-weight models", image: "Image arena", video: "Video arena" };
  Object.keys(LABELS).forEach(k => {
    const e = ds[k] || {};
    const when = e.fetched_at ? new Date(e.fetched_at).toUTCString() : "never";
    // The scraper records why it refused (data/scrape_status.record detail), so
    // a failing dataset says what tripped rather than only that something did.
    const why = e.error ? `: ${String(e.error).slice(0, 240)}` : "";
    const flag = e.ok === false ? `  (last scrape FAILED${why})` : e.ok === null ? "  (unknown)" : "";
    lines.push(`${LABELS[k]}: ${when}${flag}`);
  });
  if (stale.length) {
    lines.unshift(`Stale or failing: ${stale.join(", ")}`, "");
  }
  lines.push("", "Badge shows the oldest successful fetch across all four.");
  el.title = lines.join("\n");
}

// The workload MIX as data/workload_mix.resolve_mix reads it:
// [key, ratio|null, cachePct|null], ratio = input tokens per output token.
// The numbers travel only for "custom", read from the three whole-number boxes
// (in : out, % cached) by readCustomMix.
function readMix() {
  const sel = document.getElementById("filter-mix");
  const key = (sel && sel.value) || (window.AF.manifest && window.AF.manifest.default_mix) || null;
  if (key !== "custom") return [key, null, null];
  const c = readCustomMix();
  return [key, c.ratio, c.cache];
}

// Custom MIX limits; Python clamps to the same (workload_mix.CUSTOM_RATIO_MAX).
const MIX_TOKEN_MAX = 1000;

// One box's whole number. An EMPTY box is not "use the default": it keeps the
// last value it held, which it shows as its placeholder, so clearing a box to
// retype it never silently re-prices every chart at 1:3. Returns null only
// when the box has never held anything (Python then owns the fallback).
function mixBoxValue(id, max) {
  const el = document.getElementById(id);
  if (!el) return null;
  const raw = String(el.value ?? "").trim();
  const held = el.placeholder !== "" && el.placeholder != null ? Number(el.placeholder) : null;
  if (raw === "") return Number.isFinite(held) ? held : null;
  const n = Number(raw);
  if (!Number.isFinite(n)) return Number.isFinite(held) ? held : null;
  return Math.min(max, Math.max(0, Math.round(n)));
}

// in : out -> {ratio, cache, inTok, outTok, valid}. A ratio needs output
// tokens: N:0 (and 0:0) is flagged on the boxes and the last valid ratio
// stands, which the floor label keeps naming. 0:N (output only) is valid.
function readCustomMix() {
  const inTok = mixBoxValue("mix-in", MIX_TOKEN_MAX);
  const outTok = mixBoxValue("mix-out", MIX_TOKEN_MAX);
  const cache = mixBoxValue("mix-cache", 100);
  let ratio = null, valid = true;
  if (inTok != null && outTok != null) {
    if (outTok > 0) ratio = inTok / outTok;
    else valid = false;
  }
  ["mix-in", "mix-out"].forEach(id => {
    const el = document.getElementById(id);
    if (el && el.setAttribute) el.setAttribute("aria-invalid", valid ? "false" : "true");
  });
  if (!valid) {
    const last = window.AF && window.AF.lastCustomRatio;
    ratio = last != null ? last : null;
  } else if (ratio != null && window.AF) {
    window.AF.lastCustomRatio = ratio;
  }
  return { ratio, cache, inTok, outTok, valid };
}

// A ratio (input per output token) as the smallest whole in:out pair that
// reproduces it: 0.3333 -> [1, 3], 300 -> [300, 1], 2.5 -> [5, 2].
// Old links carried mr as a decimal; presets carry it that way too.
function ratioToPair(r) {
  r = Number(r);
  if (!Number.isFinite(r) || r < 0) return null;
  if (r === 0) return [0, 1];
  // Exact first (0.001 -> 1:1000), then within 0.5% (a 4-digit 0.3333 -> 1:3).
  for (const tol of [1e-9, 0.005]) {
    for (let d = 1; d <= MIX_TOKEN_MAX; d++) {
      const n = Math.round(r * d);
      if (n >= 1 && n <= MIX_TOKEN_MAX && Math.abs(n / d - r) <= tol * r) return [n, d];
    }
  }
  return r >= 1 ? [Math.min(MIX_TOKEN_MAX, Math.round(r)), 1]
                : [1, Math.min(MIX_TOKEN_MAX, Math.max(1, Math.round(1 / r)))];
}

// Write a ratio + cache into the boxes as committed values (value and the
// placeholder an emptied box falls back to).
function setCustomBoxes(ratio, cache) {
  const pair = ratio == null ? null : ratioToPair(ratio);
  const put = (id, v) => {
    const el = document.getElementById(id);
    if (!el || v == null) return;
    el.value = String(v);
    el.placeholder = String(v);
  };
  if (pair) { put("mix-in", pair[0]); put("mix-out", pair[1]); }
  if (cache != null && Number.isFinite(Number(cache))) put("mix-cache", Math.round(Number(cache)));
  if (pair && window.AF) window.AF.lastCustomRatio = ratio;
}

// ---- Read current filter state ----
function readGlobalFilters() {
  const providers = Array.from(document.getElementById("filter-provider").selectedOptions).map(o => o.value);
  const minQuality = Number(document.getElementById("filter-quality").value);
  const search = document.getElementById("model-search").value;
  // "" means every variant, which is the default and the state the dashboard
  // has always shown. Anything else selects one row per model at that tier.
  const effort = document.getElementById("filter-effort")?.value || "";
  // MIX, then WEIGHTS, are appended LAST, here and in every callPy below:
  // pyworker.js spreads the list into static_api with no arity check.
  const mix = readMix();
  // "" = All (the default); "open" / "closed" (data/open_weights.py).
  const weights = document.getElementById("filter-weights")?.value || "";
  Object.assign(window.AF.state, { providers, minQuality, search, effort, mix, weights });
  return [providers, minQuality, search, effort, mix, weights];
}

async function renderJsonFig(divId, figObj) {
  window.AF.drawn[divId] = "py";
  const host = document.getElementById(divId);
  const shown = narrowFigure(figObj, host ? host.clientWidth : 0);
  pinFigureHeight(divId, shown.layout);
  return Plotly.react(divId, shown.data, shown.layout, PLOT_CONFIG);
}

// ---- Coalescing refresher: one per tab ----
//
// Every control change used to post its own worker call, and the single
// Pyodide worker ran them strictly first-in-first-out. Five GPU presets picked
// 150 ms apart gave ten renders and settled 6.3 s after the last click, showing
// cards that were no longer selected for 3.5 s of it; a tab switch behind three
// queued QUANT changes waited 8.6 s.
//
// makeRefresher(name, readArgs, call, draw) returns refresh(), which:
//   - keeps at most ONE call in flight for its tab;
//   - when the inputs moved while the call ran, drops the answer unrendered
//     and runs once more with the LATEST inputs read from the DOM — never the
//     intermediate ones. It compares the DOM, not a request count: every
//     control reaches refresh() through a 150 ms debounce, so the inputs can
//     move before a newer request is counted;
//   - remembers the arguments of its last successful render and does nothing
//     when asked again with the same ones, so a tab switch with unchanged
//     inputs skips both Python and Plotly.react (Run Local: 1.3-3.4 s).
// readArgs() reads the controls and returns a JSON-able list; call(...args)
// asks Python and resolves to its answer; draw(out, args) puts it on screen.
// refresh.invalidate() forgets the memo.
function makeRefresher(name, readArgs, call, draw) {
  let busy = false;          // a loop is running
  let again = false;         // a request arrived while it ran
  let lastKey = null;        // JSON of the args last rendered
  let current = Promise.resolve();

  async function loop() {
    try {
      do {
        again = false;
        const args = readArgs();
        const key = JSON.stringify(args);
        if (key === lastKey) continue;
        let out;
        try {
          out = await call(...args);
        } catch (e) { console.error(`${name} failed:`, e); continue; }
        // Superseded: the inputs are no longer the ones this answer was
        // computed for, whether or not the debounced refresh() has fired yet.
        // Rendering it would flash a state the user has already left; when
        // that refresh() does fire it finds the loop busy or hits the memo.
        if (JSON.stringify(readArgs()) !== key) {
          again = true;
          continue;
        }
        try {
          await draw(out, args);
          lastKey = key;
        } catch (e) { console.error(`${name} render failed:`, e); }
      } while (again);
    } finally {
      busy = false;
    }
  }

  const refresh = () => {
    if (!window.AF.pyReady) return Promise.resolve();
    if (busy) { again = true; return current; }
    busy = true;
    current = loop();
    return current;
  };
  refresh.invalidate = () => { lastKey = null; };
  return refresh;
}

// ---- Helper: read multiselect values ----
function multiVals(id) {
  const el = document.getElementById(id);
  if (!el) return [];
  return Array.from(el.selectedOptions).map(o => o.value);
}

// ---- Per-tab refresh functions ----

// Args of the last successful Compare render, for the tab-switch memo.
let lastCompareKey = null;

// The Compare listbox shows five rows; the charted models lead it (in chart
// order) so all of them are visible without scrolling, the rest keep their
// catalogue order below. Not applied while the reader is clicking in the box:
// options jumping under the pointer would be worse.
function chartedFirst(options, values) {
  const rank = new Map(values.map((v, i) => [v, i]));
  return options.filter(o => rank.has(o.value))
    .sort((a, b) => rank.get(a.value) - rank.get(b.value))
    .concat(options.filter(o => !rank.has(o.value)));
}

// `wanted`, when given, is the selection to chart even if some of it has no
// <option> yet: "Add to Compare" can name a model the list dropped under an
// earlier, narrower filter, and reading only the DOM silently lost it.
async function refreshCompare(triggered, wanted) {
  if (!window.AF.pyReady) return;
  const [p, q, s, e, m, w] = readGlobalFilters();
  const sel = document.getElementById("radar-model-select");
  const inDom = Array.from(sel.selectedOptions).map(o => o.value);
  // Prefer the recency order the onchange handler maintains; fall back to
  // document order for the paths that set .selected programmatically.
  const tracked = (window.AF.compareOrder || []).filter(v => inDom.includes(v));
  let selected = Array.isArray(wanted) ? wanted.slice()
    : tracked.concat(inDom.filter(v => !tracked.includes(v)));
  // A tab switch with the same filters and picks as the last render has
  // nothing new to draw; skip Python and Plotly.react.
  const key = JSON.stringify([p, q, s, e, m, w, selected]);
  if (triggered === "tab-switch" && key === lastCompareKey) return;
  if (selected.length > COMPARE_MAX) {
    // Shift-selecting 9 left 8 highlighted while 5 were charted, and the
    // <select> was never corrected — the control disagreed with the chart.
    selected = selected.slice(-COMPARE_MAX);
    Array.from(sel.options).forEach(o => { o.selected = selected.includes(o.value); });
  }
  window.AF.compareOrder = selected;
  try {
    const out = await window.AF.callPy("update_compare", p, q, s, selected, triggered || "", e, m, w);
    renderJsonFig("chart-radar", out.figure);
    document.getElementById("compare-raw-table").innerHTML = out.raw_table_html;
    // Sync select options/value only when not triggered by the select itself
    if (triggered !== "radar-model-select") {
      // Built with createElement so scraped labels can never be parsed as markup,
      // and so option.value keeps the exact raw string the selection match needs.
      // Mirrors how this same select is populated at boot.
      sel.replaceChildren(...chartedFirst(out.options, out.value).map(o => {
        const opt = document.createElement("option");
        opt.value = o.value; opt.textContent = o.label;
        return opt;
      }));
      Array.from(sel.options).forEach(o => { o.selected = out.value.includes(o.value); });
    }
    window.AF.compareOrder = out.value.slice();
    lastCompareKey = JSON.stringify([p, q, s, e, m, w, out.value]);
  } catch (e) { console.error("refreshCompare failed:", e); }
}

// The Budget tab answers one question: what is the cheapest model smarter than X.
// Python decides the winner (same frame the chart is built from) and this renders
// it; nothing here re-derives it from the figure.
function renderBudgetAnswer(best, floor, basis) {
  const host = document.getElementById("budget-answer");
  if (!host) return;
  host.replaceChildren();
  if (!floor) { host.style.display = "none"; return; }
  // A late answer must not appear over another tab; showTabControls re-shows
  // the card when Budget is opened again.
  host.style.display = window.AF.state.tab === "budget" ? "block" : "none";

  const card = document.createElement("div");
  card.className = "budget-answer-card";     // side margins track .chart-card
  card.style.cssText =
    "padding:12px 16px;border:1px solid var(--border);" +
    "border-left:2px solid #00d4ff;border-radius:4px;background:var(--bg-card);" +
    "font-family:Inter,sans-serif;";

  const label = document.createElement("div");
  label.style.cssText =
    "font-size:9px;letter-spacing:0.1em;color:#555;font-weight:600;margin-bottom:5px;";
  label.textContent = `CHEAPEST MODEL SCORING ${floor}+`;
  card.appendChild(label);

  if (!best) {
    const none = document.createElement("div");
    none.style.cssText = "font-size:13px;color:#999;";
    none.textContent = "No model in the current filters reaches that score.";
    card.appendChild(none);
    host.appendChild(card);
    return;
  }

  const line = document.createElement("div");
  line.style.cssText = "display:flex;align-items:baseline;gap:10px;flex-wrap:wrap;";

  const name = document.createElement("span");
  name.style.cssText = "font-size:15px;color:#f2f2f2;";
  name.textContent = best.model;                    // textContent: never markup

  const prov = document.createElement("span");
  prov.style.cssText =
    "font-size:11px;color:" + (PROVIDER_COLORS[best.provider] || DEFAULT_PROVIDER_COLOR) + ";";
  prov.textContent = best.provider;

  const cost = document.createElement("span");
  cost.style.cssText = "font-size:15px;color:#00d4ff;margin-left:auto;";
  // fmtPrice, not toFixed(3): at the agentic mix and 0.1M tokens the answer
  // is $0.0004, which toFixed(3) printed as "$0.000 / mo".
  const mark = best.cache_price_filled ? "*" : "";
  cost.textContent = fmtPrice(best.monthly_cost) + mark + " / mo";

  const meta = document.createElement("span");
  meta.style.cssText = "font-size:11px;color:#777;";
  // `basis` names the workload MIX the price is at (update_cost_calc returns
  // it with the answer, so it can never belong to a different render).
  meta.textContent =
    `${best.quality.toFixed(1)} pts · ${fmtPrice(best.price)}${mark}/M tok` +
    (basis ? ` at ${basis}` : "") + " · " +
    `${best.n_qualifying} model famil${best.n_qualifying === 1 ? "y qualifies" : "ies qualify"}` +
    (best.cache_price_filled && best.fill_key ? ` · ${best.fill_key}` : "");

  line.append(name, prov, cost);
  card.append(line, meta);
  host.appendChild(card);
}

async function refreshBudget() { return refreshers.budget(); }

async function refreshTable() { return refreshers.table(); }

// Send a blank box through as null and let Python apply the shared default
// (data/local_models.DEFAULT_VRAM_GB). The old `Number(el.value || 32)` did not
// itself swallow a typed 0 — `.value` is a string and "0" is truthy — but it
// hardcoded a fallback that the Python behind it also hardcoded, *differently*:
// 32 here, 8 in static_api. One cleared box, two answers to "which models fit?".
// One default, in Python, is the fix; this function's only job is to say
// "blank" without inventing a number.
function numOrNull(id) {
  const el = document.getElementById(id);
  const raw = el ? el.value : "";
  if (raw === "" || raw === null || raw === undefined) return null;
  const n = Number(raw);
  return Number.isFinite(n) ? n : null;
}

// The Run Local hardware, in static_helpers.LOCAL_ARG_NAMES order. One
// builder feeds both update_local and the tab's ↓CSV, so the export describes
// the hardware on screen rather than the default card.
function localArgs() {
  // Same rule as the numeric boxes: send nothing and let Python own the
  // fallback (DEFAULT_BANDWIDTH_GBPS / "nvidia"). A literal bandwidth figure
  // here is a second copy of a constant that lives in data/local_models.py.
  const hw = window.AF.localHwMeta || {};
  const vram = numOrNull("local-vram");
  const gpus = numOrNull("local-num-gpus");
  const quant = document.getElementById("local-quant")?.value || "Q4";
  // numOrNull, never `|| 8192`: a literal numeric fallback on a local-* box is
  // a second copy of a constant that lives in data/local_models.py, and
  // test_neither_rendering_declares_its_own_hardware_default greps for exactly
  // that shape.
  const ctx = numOrNull("local-context");
  const tags = multiVals("local-tags");
  // $/GPU-HR rides LAST (LOCAL_ARG_NAMES' gpu_rate): blank is null.
  const rate = numOrNull("local-gpu-rate");
  return [vram, gpus, quant, hw.bandwidth_gbps ?? null, hw.hw_type ?? null,
    tags.length ? tags : null, ctx, hw.fp16_tflops ?? null, rate];
}

// Fill $/GPU-HR from the preset's InferenceX mark at the chosen basis. A
// consumer card has none: the box clears, OWN / RENT disable, and the hover
// shows no $/M. A typed figure survives until the preset or basis changes
// (`userChange`), the same rule as the VRAM box.
function setRateFromPreset(userChange) {
  const el = document.getElementById("local-gpu-rate");
  if (!el) return;
  if (!userChange && el.dataset.userTyped === "1") return;
  const hw = window.AF.localHwMeta || {};
  const basis = document.querySelector('input[name="local-rate-basis"]:checked')?.value || "rent";
  const has = hw.rate_own != null || hw.rate_rent != null;
  document.querySelectorAll('input[name="local-rate-basis"]').forEach(r => { r.disabled = !has; });
  const v = basis === "own" ? hw.rate_own : hw.rate_rent;
  el.value = v == null ? "" : String(v);
  el.title = has && hw.rate_source
    ? `${hw.rate_source}, observed ${hw.rate_date}: own $${hw.rate_own}/GPU-hr, rent $${hw.rate_rent}/GPU-hr`
    : "No published hourly rate for this card: type your own to price it.";
  delete el.dataset.userTyped;
}

async function refreshLocal() { return refreshers.local(); }
async function refreshImage() { return refreshers.image(); }
async function refreshVideo() { return refreshers.video(); }
async function refreshRecommend() { return refreshers.recommend(); }

// One coalescing refresher per tab (see makeRefresher). Compare is not here:
// its trigger decides how Python treats the selection, so it keeps its own
// function with a tab-switch memo.
const refreshers = {
  overview: makeRefresher("overview",
    () => {
      const [p, q, s, e, m, w] = readGlobalFilters();
      const x = document.querySelector('input[name="overview-xaxis"]:checked')?.value || "price";
      return [p, q, s, x, e, m, w];
    },
    (p, q, s, x, e, m, w) => window.AF.callPy("update_overview", p, q, s, x, e, m, w),
    async (fig) => { await renderJsonFig("chart-pareto", fig); attachParetoClickHandler(); }),

  landscape: makeRefresher("landscape",
    () => readGlobalFilters(),
    async (p, q, s, e, m, w) => ({
      treemap: await window.AF.callPy("update_treemap", p, q, s, e, m, w),
      leaderboard: await window.AF.callPy("update_provider_leaderboard", p, q, s, e, m, w),
    }),
    (out) => {
      renderJsonFig("chart-treemap", out.treemap);
      return renderJsonFig("chart-provider_leaderboard", out.leaderboard);
    }),

  rankings: makeRefresher("rankings",
    () => {
      const [p, q, s, e, m, w] = readGlobalFilters();
      const sort = document.querySelector('input[name="rankings-sort"]:checked')?.value || "intelligence";
      return [p, q, s, sort, e, m, w];
    },
    // Value Leaders follows the same global filters (Dash's update_value_leaders);
    // the sort toggle does not touch it, but both share one coalesced refresh.
    async (p, q, s, sort, e, m, w) => ({
      rankings: await window.AF.callPy("update_rankings", p, q, s, sort, e, m, w),
      leaders: await window.AF.callPy("update_value_leaders", p, q, s, e, m, w),
    }),
    (out) => {
      renderJsonFig("chart-value_leaders", out.leaders);
      return renderJsonFig("chart-rankings", out.rankings);
    }),

  budget: makeRefresher("budget",
    () => {
      const [p, q, s, e, m, w] = readGlobalFilters();
      const tok = Number(document.getElementById("budget-tokens")?.value || 1);
      const floor = Number(document.getElementById("budget-min-intelligence")?.value || 0);
      return [tok, p, q, s, floor, e, m, w];
    },
    (tok, p, q, s, floor, e, m, w) => window.AF.callPy("update_cost_calc", tok, p, q, s, floor, e, m, w),
    (out) => {
      renderBudgetAnswer(out.best, out.floor, out.basis);
      return renderJsonFig("chart-cost_calc", out.figure);
    }),

  table: makeRefresher("table",
    () => {
      const [p, q, s, e, m, w] = readGlobalFilters();
      const col = document.getElementById("table-sort-col").value;
      const dir = document.getElementById("table-sort-dir").value;
      return [p, q, s, col, dir, e, m, w];
    },
    (p, q, s, col, dir, e, m, w) => window.AF.callPy("update_table", p, q, s, col, dir, e, m, w),
    (rows) => renderTableRows(rows)),

  local: makeRefresher("refreshLocal",
    () => [...localArgs(), document.getElementById("local-speed-mode")?.value || null],
    // update_local's late arguments were APPENDED (ctx, speed mode, fp16).
    // pyworker.js spreads this list straight into the Python function with no
    // arity check, so an argument inserted mid-list shifts every one after it
    // and fails silently.
    // gpu_rate came later still, so it rides after fp16 in the call.
    (vram, gpus, quant, bw, hwType, tags, ctx, fp16, rate, speedMode) =>
      window.AF.callPy("update_local", vram, gpus, quant, bw, hwType, tags, ctx, speedMode, fp16, rate),
    (out) => {
      renderJsonFig("chart-local_scatter", out.scatter);
      return renderJsonFig("chart-local_compat", out.compat);
    }),

  image: makeRefresher("refreshImage",
    () => {
      const providers = multiVals("image-provider-filter");
      const tags = multiVals("image-tag-filter");
      return [providers.length ? providers : null, tags.length ? tags : null];
    },
    (providers, tags) => window.AF.callPy("update_image", providers, tags),
    (fig) => renderJsonFig("chart-image_faceted", fig)),

  video: makeRefresher("refreshVideo",
    () => {
      const providers = multiVals("video-provider-filter");
      const tags = multiVals("video-tag-filter");
      const modeSel = document.getElementById("video-mode-filter");
      return [providers.length ? providers : null, tags.length ? tags : null,
        modeSel && modeSel.value ? modeSel.value : null];
    },
    (providers, tags, mode) => window.AF.callPy("update_video", providers, tags, mode),
    (out) => {
      renderJsonFig("chart-video_rankings", out.rankings);
      return renderJsonFig("chart-video_scatter", out.scatter);
    }),

  // Economics: one refresher per VIEW (ECON_REFRESHERS). A view with no live
  // render (Labs is pre-render only) resolves to a no-op.
  economics: () => (ECON_REFRESHERS[currentEconView()] || (() => Promise.resolve()))(),

  recommend: makeRefresher("refreshRecommend",
    () => {
      const mode = document.querySelector('input[name="recommend-mode"]:checked')?.value || "api";
      const providers = Array.from(document.querySelectorAll('input[name="recommend-providers"]:checked')).map(c => c.value);
      const gpu = document.getElementById("recommend-gpu-preset")?.value || "NVIDIA RTX 5090";
      const vram = numOrNull("recommend-vram");
      const gpus = numOrNull("recommend-num-gpus");
      const quant = document.getElementById("recommend-quant")?.value || "Q4";
      return [providers, mode, gpu, vram, gpus, quant];
    },
    (providers, mode, gpu, vram, gpus, quant) =>
      window.AF.callPy("update_recommend", providers, mode, gpu, vram, gpus, quant),
    (out) => {
      document.getElementById("recommend-cards").innerHTML = out.cards_html;
      // Only while Agent Stack is showing: a late answer must not reveal its
      // rows over another tab.
      if (window.AF.state.tab !== "recommend") return;
      const provRow = document.getElementById("recommend-providers-row");
      const hwRow = document.getElementById("recommend-hw-row");
      if (provRow) provRow.style.display = out.show_providers ? "flex" : "none";
      if (hwRow) hwRow.style.display = out.show_hw ? "flex" : "none";
    }),
};

// Serve's control values: null where the control is unset, so Python owns
// every default (data/serving_cost).
function econServeArgs() {
  const gpu = document.getElementById("econ-serve-gpu")?.value || null;
  const basis = document.querySelector('input[name="econ-serve-basis"]:checked')?.value || null;
  const util = numOrNull("econ-util");
  return [gpu, basis, util];
}

// Compute's control values in update_econ_compute's order: gpu, preset, use,
// life, rate, capex (USD; the box is $K), kW, PUE, $/kWh, colo. An empty box
// is null, so Python owns every default (data/gpu_tco).
function econComputeArgs() {
  const gpu = document.getElementById("econ-compute-gpu")?.value || null;
  const preset = document.getElementById("econ-compute-preset")?.value || null;
  const capexK = numOrNull("econ-compute-capex");
  return [gpu, preset, numOrNull("econ-util"), numOrNull("econ-compute-life"),
    numOrNull("econ-compute-rate"), capexK === null ? null : capexK * 1000,
    numOrNull("econ-compute-kw"), numOrNull("econ-compute-pue"),
    numOrNull("econ-compute-kwh"), numOrNull("econ-compute-colo")];
}

const ECON_REFRESHERS = {
  serve: makeRefresher("economics-serve",
    () => econServeArgs(),
    (g, b, u) => window.AF.callPy("update_econ_serve", g, b, u),
    async (fig) => { await renderJsonFig("chart-econ_serve", fig); attachEconServeClick(); }),
  compute: makeRefresher("economics-compute",
    () => econComputeArgs(),
    (g, p, u, life, rate, capex, kw, pue, kwh, colo) =>
      window.AF.callPy("update_econ_compute", g, p, u, life, rate, capex, kw, pue, kwh, colo),
    async (out) => {
      await renderJsonFig("chart-econ_tco", out.tco);
      await renderJsonFig("chart-econ_ladder", out.ladder);
      await renderJsonFig("chart-econ_rental_series", out.series);
    }),
};

// ---- Build model-table HTML from records ----
function renderTableRows(records) {
  const thead = document.getElementById("model-table-head");
  const tbody = document.getElementById("model-table-body");
  if (!thead || !tbody) return;

  // Styles live in assets/style.css (.model-table): the header row sticks to
  // the top of the scroll box and the Model column to its left edge, so a
  // ~5,500px table and a phone's sideways scroll both keep their labels.
  if (!thead.hasChildNodes()) {
    thead.innerHTML = `<tr>
      <th>Model</th>
      <th>Provider</th>
      <th class="num">Intelligence</th>
      <th class="num">Value (score/$)</th>
      <th id="table-price-th" class="num"></th>
      <th class="num">Speed (tok/s)</th>
      <th class="num">Latency (s)</th>
      <th class="num">Context</th>
    </tr>`;
  }
  // Built once, so the price header is (re)written here and by
  // refreshMixInfo: it names the MIX the column is priced at.
  syncTablePriceHeader();

  const rows = records.map(r => {
    // Provider colour is a dot, not the text colour: several brand colours
    // (Z AI #1e710d, Inception) sit near 3:1 on the card as text.
    const pc = PROVIDER_COLORS[r.provider] || DEFAULT_PROVIDER_COLOR;
    const pcolor = /^#[0-9a-f]{3,8}$/i.test(pc) ? pc : DEFAULT_PROVIDER_COLOR;
    const qual = r.quality != null ? r.quality.toFixed(1) : "—";
    const val  = r.value  != null && r.value > 0  ? r.value.toFixed(2) : "—";
    // '*' = no AA cache price at this mix (cache hits billed at full input),
    // the same mark as the floor stat and every chart hover.
    const price = r.price != null && r.price > 0
      ? fmtPrice(r.price) + (r.cache_price_filled ? "*" : "") : "—";
    const priceTitle = r.cache_price_filled
      ? ` title="${escapeHtml((window.AF.mixInfo && window.AF.mixInfo.fill_key) || "* no AA cache price")}"` : "";
    // "en-US", not the visitor's locale: a bare toLocaleString renders 1560 as
    // "1.560" in de-DE — a 1000x ambiguity in a column sitting next to $0.1580.
    const speed = r.speed != null && r.speed > 0
      ? Math.round(r.speed).toLocaleString("en-US") : "—";
    const lat   = r.latency != null && r.latency > 0 ? r.latency.toFixed(2) + "s" : "—";
    // "1m" read as one minute; the detail panel already says "1M tokens".
    const ctx   = r.context != null ? escapeHtml(String(r.context).toUpperCase()) : "—";
    // AA's ", Default Fallback" sits on every Claude tier and says nothing;
    // the charts already drop it (constants._NAME_SUBS). The title keeps it.
    const name  = escapeHtml(r.model);
    const shown = escapeHtml(String(r.model).replace(/,\s*Default\s+Fallback\s*\)/i, ")"));

    return `<tr>
      <td class="model" title="${name}">${shown}</td>
      <td class="provider"><span class="prov-dot" style="background:${pcolor}"></span>${escapeHtml(r.provider)}</td>
      <td class="num score">${qual}</td>
      <td class="num value">${val}</td>
      <td class="num"${priceTitle}>${price}</td>
      <td class="num">${speed}</td>
      <td class="num">${lat}</td>
      <td class="num">${ctx}</td>
    </tr>`;
  });
  tbody.innerHTML = rows.join("");
}

// Called by the three global filter controls so the Compare tab can tell a
// real filter change from an incidental re-render.
function rerenderAfterFilterChange(which) {
  window.AF._compareTrigger = which || "filter-provider";
  return rerenderActiveFilterCharts();
}

// Same display rule as data/workload_mix.fmt_price: a sub-cent agentic price
// must never print as "$0.00".
function fmtPrice(v) {
  if (v == null || !Number.isFinite(Number(v))) return "—";
  v = Number(v);
  if (v >= 1) return "$" + v.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
  if (v >= 0.01) return "$" + v.toFixed(3);
  if (v === 0) return "$0.00";
  return "$" + Number(v.toPrecision(4)).toString();
}

// Show the ratio / cache boxes only for Custom.
function syncMixCustom() {
  const box = document.getElementById("mix-custom");
  const sel = document.getElementById("filter-mix");
  if (box) box.style.display = sel && sel.value === "custom" ? "inline-flex" : "none";
}

// Custom starts from the numbers of the preset that was showing. The boxes are
// hidden while a preset is selected, so whatever they still hold from an
// earlier Custom session is overwritten: custom -> agentic -> custom starts at
// 300 / 90, not at the old typed numbers the page was no longer showing.
function prefillCustomMix(fromKey) {
  const opts = (window.AF.manifest && window.AF.manifest.mix_options) || [];
  const o = opts.find(x => x.value === fromKey);
  if (!o || o.ratio == null) return;
  setCustomBoxes(o.ratio, o.cache_pct ?? 0);
}

// The previous MIX value lives on the element, not in a closure: applyUrlState
// and Reset set the select programmatically (no change event), and a closure
// captured at wiring time then pre-filled Custom from a preset that was not
// showing (?m=agentic -> Custom filled 1:3 / 0%).
function rememberMix() {
  const el = document.getElementById("filter-mix");
  if (el) el.dataset.prev = el.value;
}

// Python clamps the custom numbers (workload_mix.custom_mix: ratio 0-1000,
// cache 0-100). Make the boxes show what it actually used, so 5:0 reads
// 1000:1 and a never-filled box shows the default it was priced at. A box the
// visitor emptied keeps its emptiness while focused (they are retyping) and
// shows the number in force as its placeholder.
function syncCustomBoxes(args) {
  if (!Array.isArray(args) || args[0] !== "custom") return;
  let changed = false;
  const typed = readCustomMix();
  const used = Number(args[1]);
  // An invalid pair stays as typed (flagged) — rewriting the other box while
  // the visitor is mid-edit would fight them; the label names the ratio used.
  if (Number.isFinite(used) && typed.valid) {
    const pair = ratioToPair(used);
    const off = typed.ratio == null ||
      Math.abs(typed.ratio - used) > 1e-6 * Math.max(1, used);
    if (pair && off) {
      [["mix-in", pair[0]], ["mix-out", pair[1]]].forEach(([id, v]) => showMixBox(id, v));
      if (window.AF) window.AF.lastCustomRatio = used;
      changed = true;
    }
  }
  const cache = Number(args[2]);
  const cEl = document.getElementById("mix-cache");
  if (cEl && Number.isFinite(cache)) {
    const v = Math.round(cache);
    if (cEl.value === "" || Number(cEl.value) !== v) {
      if (cEl.value !== "") changed = true;
      showMixBox("mix-cache", v);
    }
  }
  if (changed) {
    readGlobalFilters();
    syncUrl();
    lastMixInfoKey = JSON.stringify(readMix());
  }
}

// Show the number in force: always as the placeholder (what an emptied box
// falls back to), and as the value unless the visitor is typing in that box.
function showMixBox(id, v) {
  const el = document.getElementById(id);
  if (!el) return;
  el.placeholder = String(v);
  const focused = typeof document !== "undefined" && document.activeElement === el;
  if (!focused) el.value = String(v);
}

// Leaving a box commits it: an empty one shows the value still in force, and
// a typed one becomes what a later emptying falls back to.
function commitMixBox(el) {
  if (!el) return;
  if (el.value === "") { el.value = el.placeholder; return; }
  const max = el.id === "mix-cache" ? 100 : MIX_TOKEN_MAX;
  const n = Number(el.value);
  if (!Number.isFinite(n)) { el.value = el.placeholder; return; }
  const v = String(Math.min(max, Math.max(0, Math.round(n))));
  el.value = v;
  // N:0 is never committed, so the fallback stays a ratio that means something.
  const c = readCustomMix();
  if (c.valid) {
    ["mix-in", "mix-out", "mix-cache"].forEach(id => {
      const b = document.getElementById(id);
      if (b && b.value !== "") b.placeholder = b.value;
    });
  }
}

function syncTablePriceHeader() {
  const th = document.getElementById("table-price-th");
  const info = window.AF.mixInfo || {};
  if (!th) return;
  th.textContent = info.table_header || "Price ($/M)";
  th.title = info.title || "";
}

// The header stat, its label and the table's price header for the current MIX.
// One worker call per distinct mix; the floor is market-wide (unfiltered), as
// it always was, so it does not depend on the other filters.
let lastMixInfoKey = null;
async function refreshMixInfo() {
  const mix = readMix();
  const key = JSON.stringify(mix);
  if (key === lastMixInfoKey) return;
  try {
    const info = await window.AF.callPy("mix_info", mix);
    if (JSON.stringify(readMix()) !== key) return;    // superseded
    lastMixInfoKey = key;
    window.AF.mixInfo = info;
    const v = document.getElementById("stat-floor-price");
    const l = document.getElementById("stat-floor-label");
    if (v) {
      v.textContent = info.floor_price + (info.floor_filled ? "*" : "");
      v.title = (info.floor_model ? `${info.floor_model}` : "") +
        (info.floor_filled ? ` · ${info.fill_key}` : "");
    }
    // The '*' key is VISIBLE in the label, not only in a title: a touch
    // screen has no hover. Same text as Dash's _floor_stat.
    if (l) {
      l.textContent = info.floor_label + (info.floor_filled ? ` · ${info.fill_key}` : "");
      // One line, ellipsised (assets/style.css): the full label leads the title.
      l.title = l.textContent + (info.title ? "\n" + info.title : "");
    }
    syncTablePriceHeader();
    syncCustomBoxes(info.args);
  } catch (e) { console.error("mix_info failed:", e); }
}

// ---- Re-render active tab's filter-driven charts ----
async function rerenderActiveFilterCharts() {
  // Read the controls BEFORE the guard. readGlobalFilters is what populates
  // window.AF.state, and it sat one line below this return — so pre-boot the
  // state said {providers: [], minQuality: 0} while the DOM said Anthropic /
  // >= 40, and Share copied a filter-less link AND rewrote the address bar
  // with it. Pyodide is CDN-loaded, so a cold cache widens that window.
  readGlobalFilters();
  // Every tab switch and filter change lands here, so this is where the
  // address bar follows the state — pre-boot included.
  syncUrl();
  if (!window.AF.pyReady) return;
  refreshMixInfo();   // the header stat follows MIX on every tab
  refreshDetailPanel();   // an open panel follows MIX too
  const tab = window.AF.state.tab;
  if (tab === "compare") {
    // "tab-switch", not "filter-provider": this path runs on every tab change,
    // and passing a filter trigger made Python discard the user's picks and
    // substitute the diverse-5 defaults. Go to Table and back and a curated
    // comparison was gone. Dash has no tabs input on this callback and never
    // did this — the static site drifted.
    const trigger = window.AF._compareTrigger || "tab-switch";
    const wanted = window.AF._compareWanted;
    window.AF._compareTrigger = null;
    window.AF._compareWanted = null;
    await refreshCompare(trigger, wanted || undefined);
  } else if (refreshers[tab]) {
    await refreshers[tab]();
  }
}

// ---- Preset helper ----
// `providers === null` means "leave the provider selection alone".
// "Top 25%" and "Top 10%" are labelled purely in quality terms and sit in the
// same bar as the PROVIDER dropdown, so clearing it made them answer a
// different question than the one asked: PROVIDER=Anthropic + Top 10% silently
// became "top 10% of everything".
function setPreset(minQ, providers, clearSearch) {
  const sel = document.getElementById("filter-quality");
  ensureQualityOption(sel, minQ);
  sel.value = String(minQ);
  if (providers !== null) {
    const pSel = document.getElementById("filter-provider");
    Array.from(pSel.options).forEach(o => { o.selected = providers.includes(o.value); });
    syncMultiPicker(pSel);
  }
  if (clearSearch) document.getElementById("model-search").value = "";
  rerenderAfterFilterChange("filter-quality");
}

// A <select> silently refuses a value it has no option for: assigning 42.1
// left selectedIndex -1 and value "", which Number() read as 0 — the filter
// dropped with nothing to say so. Insert the option instead of snapping.
function ensureQualityOption(sel, value) {
  if (!sel || !Number.isFinite(Number(value))) return;
  const v = Number(value);
  if (Array.from(sel.options).some(o => Number(o.value) === v)) return;
  const opt = document.createElement("option");
  opt.value = String(v);
  opt.textContent = `\u2265 ${v}`;
  const after = Array.from(sel.options).find(o => Number(o.value) > v);
  sel.insertBefore(opt, after || null);
}

// ↓CSV and Share need Python. Say so instead of doing nothing: the export
// button returned silently — no download, no message, no console line — and
// Pyodide is CDN-loaded, so on a cold cache or a blocked jsDelivr that window
// stays open indefinitely.
function setExportPending(pending) {
  const btn = document.getElementById("btn-export");
  if (!btn) return;
  btn.title = pending
    ? "Preparing… the CSV needs the in-browser Python runtime, which is still loading."
    : "Download the data on screen as CSV";
  btn.textContent = pending ? "↓ CSV  ·  loading…" : "↓ CSV";
  btn.disabled = !!pending;
  btn.style.opacity = pending ? "0.5" : "";
}

// ---- Wire all global controls ----
function wireGlobalControls() {
  // Each control names itself, so the Compare tab can tell a real filter change
  // from an incidental re-render and stop discarding the user's picks.
  const onFilter = id => debounce(() => rerenderAfterFilterChange(id), 200);
  document.getElementById("filter-provider").onchange = onFilter("filter-provider");
  document.getElementById("filter-quality").onchange = onFilter("filter-quality");
  const effEl = document.getElementById("filter-effort");
  if (effEl) effEl.onchange = onFilter("filter-effort");
  const wEl = document.getElementById("filter-weights");
  if (wEl) wEl.onchange = onFilter("filter-weights");
  const mixEl = document.getElementById("filter-mix");
  if (mixEl) {
    const mixChanged = onFilter("filter-mix");
    rememberMix();
    mixEl.onchange = () => {
      // Custom starts from the preset that was showing, so the boxes never
      // hold a number nobody chose.
      const prev = mixEl.dataset.prev;
      if (mixEl.value === "custom" && prev !== "custom") prefillCustomMix(prev);
      rememberMix();
      syncMixCustom();
      mixChanged();
    };
    // Typing is debounced longer than a select change: "300" passes through
    // "3" and "30" on its way.
    const typed = debounce(() => rerenderAfterFilterChange("filter-mix"), 300);
    ["mix-in", "mix-out", "mix-cache"].forEach(id => {
      const el = document.getElementById(id);
      if (!el) return;
      el.oninput = typed;
      el.onchange = () => { commitMixBox(el); typed(); };
    });
  }
  document.getElementById("model-search").oninput = onFilter("model-search");
  // "Reset filters" clears everything; the two quality presets touch quality only.
  document.getElementById("preset-all").onclick = () => {
    // "Reset filters" means all of them, MIX, WEIGHTS and EFFORT included.
    const ws = document.getElementById("filter-weights");
    if (ws) ws.value = "";
    const ms = document.getElementById("filter-mix");
    if (ms && window.AF.manifest && window.AF.manifest.default_mix) ms.value = window.AF.manifest.default_mix;
    ["mix-in", "mix-out", "mix-cache"].forEach(id => {
      const el = document.getElementById(id);
      if (el) { el.value = ""; el.placeholder = ""; el.setAttribute("aria-invalid", "false"); }
    });
    window.AF.lastCustomRatio = null;
    rememberMix();
    syncMixCustom();
    const es = document.getElementById("filter-effort");
    if (es && window.AF.manifest && window.AF.manifest.default_effort != null) {
      es.value = window.AF.manifest.default_effort;
    }
    setPreset(0, [], true);
  };
  document.getElementById("preset-strong").onclick = () => setPreset(window.AF.manifest.p75, null, false);
  document.getElementById("preset-elite").onclick = () => setPreset(window.AF.manifest.p90, null, false);

  // CSV export — get filtered CSV text from Python, trigger download.
  document.getElementById("btn-export").onclick = async () => {
    if (!window.AF.pyReady) {
      // Returned silently: no download, no message, no console output.
      setExportPending(true);
      return;
    }
    const [p, q, s, e, m, w] = readGlobalFilters();
    try {
      // Export what is on screen. This always sent the hosted-LLM catalogue
      // through the global filters, so ↓CSV on Image Gen handed back the LLM
      // header and seven text models — a different dataset from the chart.
      // EFFORT and the Run Local hardware ride along too: the effort was read
      // and dropped (113 rows on screen, 195 in the file), and Run Local
      // exported "fits" for the default 32 GB card whatever was selected.
      const tab = window.AF.state.tab;
      const local = tab === "local" ? localArgs() : null;
      // Economics exports the VIEW on screen at its control values (9th).
      const econ = tab === "economics" ? econExportArgs() : null;
      const csv = await window.AF.callPyRaw("export_csv", p, q, s, tab, e, local, m, w, econ);
      const name = await window.AF.callPyRaw("export_csv_filename", tab, econ);
      const blob = new Blob([csv], { type: "text/csv" });
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob); a.download = name || "ai_frontier_export.csv"; a.click();
    } catch (e) { console.error("export_csv failed:", e); }
  };

  // Share — copy the current state's URL (?tab=&p=&q=&e=)
  document.getElementById("btn-share").onclick = () => {
    readGlobalFilters();
    const url = syncUrl();
    navigator.clipboard?.writeText(url);
  };

  document.getElementById("btn-refresh").onclick = doRefresh;

  // The per-tab controls (Run Local, Economics, Image, Video) refresh through
  // their own coalescing refreshers, which never touched the address bar. Any
  // edit anywhere now settles into the URL, so a reload keeps the view.
  const urlFollow = debounce(() => { readGlobalFilters(); syncUrl(); }, 250);
  document.addEventListener("change", urlFollow);
  document.addEventListener("input", urlFollow);
}

// [view, *view_args] for the ↓CSV; F and G add their views' arguments.
function econExportArgs() {
  const view = currentEconView();
  if (view === "serve") return [view, ...econServeArgs()];
  if (view === "compute") return [view, ...econComputeArgs()];
  return [view];
}

// ---- Keep the URL in step with the state ----
// Mirrors Dash's url-sync clientside callback for tab, p, q and e, and adds
// the per-tab controls so a reload or a shared link lands on the same view.
// Every key is written only when it differs from the control's default, so
// an untouched page keeps the URL it always had and links stay short.
// Parameters this function does not own (the ⟳ cache-buster `v`) are kept.
//
//   global    tab p q e w m mr(in:out) mh s
//   overview  x
//   economics ev eg eb eu cg cp cx(7 boxes, comma-joined)
//   run local lg ln lq lc ls lv lr lb lt
//   image     ip it        video  vm vp vt
// Run Local's selects are filled by Python after boot, so its keys wait in
// window.AF.pendingLocalUrl until applyLocalUrlState and ride through
// stateUrl untouched until then.
const LOCAL_URL_KEYS = ["lg", "ln", "lq", "lc", "ls", "lv", "lr", "lb"];

// Drop every key this page owns (and so is about to rewrite); keep the rest.
function clearStateParams(params) {
  const pending = window.AF.pendingLocalUrl;
  ["tab", "p", "q", "e", "w", "m", "mr", "mh", "s", "x",
   "ev", "eg", "eb", "eu", "cg", "cp", "cx",
   "lg", "ln", "lq", "lc", "ls", "lv", "lr", "lb", "lt",
   "ip", "it", "vm", "vp", "vt"].forEach(k => {
    if (!(pending && Object.prototype.hasOwnProperty.call(pending, k))) params.delete(k);
  });
}

const _val = id => document.getElementById(id)?.value ?? "";
const _radio = name => document.querySelector(`input[name="${name}"]:checked`)?.value || "";
// A select's default is whatever it held when it was filled (dataset.default).
const _changed = id => {
  const el = document.getElementById(id);
  return !!el && el.value !== "" && el.dataset.default !== undefined && el.value !== el.dataset.default;
};
function markDefault(id) {
  const el = document.getElementById(id);
  if (el && el.dataset.default === undefined) el.dataset.default = el.value;
}

function stateUrl() {
  const { tab, providers, minQuality, effort, mix, weights, search } = window.AF.state;
  const params = new URLSearchParams(location.search);
  clearStateParams(params);
  if (tab) params.set("tab", tab);
  if (providers && providers.length) params.set("p", providers.join(","));
  if (minQuality > 0) params.set("q", minQuality);
  // EFFORT opens on manifest.default_effort ("best"); "All variants" is the
  // empty value, so it rides the URL as ?e=all.
  const defEffort = (window.AF.manifest && window.AF.manifest.default_effort) || "best";
  if (effort !== defEffort) params.set("e", effort || "all");
  if (weights) params.set("w", weights);
  // MIX: the numbers ride only with "custom", as in:out like every label.
  const defMix = (window.AF.manifest && window.AF.manifest.default_mix) || "ours";
  if (Array.isArray(mix) && mix[0] && mix[0] !== defMix) {
    params.set("m", mix[0]);
    if (mix[0] === "custom") {
      const pair = mix[1] != null ? ratioToPair(mix[1]) : null;
      if (pair) params.set("mr", pair.join(":"));
      if (mix[2] != null) params.set("mh", Math.round(mix[2]));
    }
  }
  if (search && search.trim()) params.set("s", search.trim());
  writeTabParams(params);
  const qs = params.toString();
  return location.origin + location.pathname + (qs ? "?" + qs : "");
}

// The per-tab controls' keys, each only when off its default.
function writeTabParams(params) {
  const pending = window.AF.pendingLocalUrl;
  const x = currentOverviewX();
  if (x !== "price") params.set("x", x);

  // Economics: the view and its main controls.
  const so = (window.AF.manifest && window.AF.manifest.econ_serve_options) || {};
  const co = (window.AF.manifest && window.AF.manifest.econ_compute_options) || {};
  const ev = currentEconView();
  if (ev !== ECON_VIEWS[0].view) params.set("ev", ev);
  const eg = _val("econ-serve-gpu");
  if (eg && so.default_gpu && eg !== so.default_gpu) params.set("eg", eg);
  const eb = _radio("econ-serve-basis");
  if (eb && so.default_basis && eb !== so.default_basis) params.set("eb", eb);
  const eu = document.getElementById("econ-util");
  if (eu && eu.dataset.userSet && Number(eu.value) !== Number(so.default_util_pct)) params.set("eu", eu.value);
  const cg = _val("econ-compute-gpu");
  if (cg && co.default_gpu && cg !== co.default_gpu) params.set("cg", cg);
  const cp = _val("econ-compute-preset");
  if (cp && co.default_preset && cp !== co.default_preset) params.set("cp", cp);
  const cx = ECON_COMPUTE_BOXES.map(id => _val(id).trim());
  if (cx.some(v => v !== "")) params.set("cx", cx.join(",").replace(/,+$/, ""));

  // Run Local (once its selects exist; until then the incoming keys stand).
  if (!pending) {
    if (_changed("local-gpu-preset")) params.set("lg", _val("local-gpu-preset"));
    if (_changed("local-num-gpus")) params.set("ln", _val("local-num-gpus"));
    if (_changed("local-quant")) params.set("lq", _val("local-quant"));
    if (_changed("local-context")) params.set("lc", _val("local-context"));
    if (_changed("local-speed-mode")) params.set("ls", _val("local-speed-mode"));
    const lv = document.getElementById("local-vram");
    if (lv && lv.dataset.userTyped === "1" && lv.value !== "") params.set("lv", lv.value);
    const lr = document.getElementById("local-gpu-rate");
    if (lr && lr.dataset.userTyped === "1" && lr.value !== "") params.set("lr", lr.value);
    const lb = _radio("local-rate-basis");
    if (lb && so.default_local_basis && lb !== so.default_local_basis) params.set("lb", lb);
  }
  const lists = [["lt", "local-tags"], ["ip", "image-provider-filter"], ["it", "image-tag-filter"],
    ["vp", "video-provider-filter"], ["vt", "video-tag-filter"]];
  lists.forEach(([k, id]) => { const v = multiVals(id); if (v.length) params.set(k, v.join(",")); });
  if (_changed("video-mode-filter")) params.set("vm", _val("video-mode-filter"));
}

function syncUrl() {
  const url = stateUrl();
  if (url !== location.href) {
    try { history.replaceState(null, "", url); } catch (e) { console.warn("url sync:", e); }
  }
  return url;
}

// A URL is user input: a value is applied only when the control offers it.
function setSelectIfOffered(id, value) {
  const el = document.getElementById(id);
  if (!el || value == null) return false;
  if (!Array.from(el.options).some(o => o.value === value)) return false;
  el.value = value;
  return true;
}
function setRadioIfOffered(name, value) {
  const r = document.querySelector(`input[name="${name}"][value="${CSS.escape(String(value))}"]`);
  if (!r || r.disabled) return false;
  r.checked = true;
  return true;
}
function setMultiFromList(id, csv, aliases) {
  const el = document.getElementById(id);
  if (!el || csv == null) return;
  const want = new Set(csv.split(",").map(v => (aliases && aliases[v]) || v));
  Array.from(el.options).forEach(o => { o.selected = want.has(o.value); });
  syncMultiPicker(el);
}
const _finite = v => v !== null && v !== "" && Number.isFinite(Number(v));

// ---- Restore state from URL on page load ----
function applyUrlState() {
  const u = new URLSearchParams(location.search);
  // Defaults are what the controls hold before the URL touches them.
  ["video-mode-filter", "local-num-gpus"].forEach(markDefault);
  if (u.get("q")) {
    const qEl = document.getElementById("filter-quality");
    const q = Number(u.get("q"));
    if (qEl && Number.isFinite(q)) {
      ensureQualityOption(qEl, q);   // ?q=42.1 used to select nothing at all
      qEl.value = String(q);
    }
  }
  if (u.get("p")) {
    // Resolve retired provider spellings before matching. A ?p=xAI link shared
    // before Artificial Analysis renamed the provider selected no option at
    // all, and an empty selection means "all providers" — so the link silently
    // showed the whole catalogue instead of the one provider it named. The
    // alias map rides the manifest so it stays derived from PROVIDER_ALIASES
    // rather than hand-copied here.
    const aliases = (window.AF.manifest && window.AF.manifest.provider_aliases) || {};
    setMultiFromList("filter-provider", u.get("p"), aliases);
  }
  if (u.has("e")) {
    // A URL is user input: only an effort the control offers is applied
    // ("all" names "All variants", whose value is empty), and anything else
    // falls back to the default — the same rule as Dash's init_from_url.
    const effEl = document.getElementById("filter-effort");
    const valid = ((window.AF.manifest && window.AF.manifest.effort_options) || []).map(o => o.value);
    const want = u.get("e") === "all" ? "" : u.get("e");
    const defEffort = (window.AF.manifest && window.AF.manifest.default_effort) || "best";
    if (effEl) effEl.value = valid.includes(want) ? want : defEffort;
  }
  if (u.has("w")) {
    // Same rule as EFFORT: only a value the control offers, else All.
    const wEl = document.getElementById("filter-weights");
    const valid = ((window.AF.manifest && window.AF.manifest.weights_options) || []).map(o => o.value);
    const want = u.get("w");
    if (wEl) wEl.value = valid.includes(want) ? want : "";
  }
  if (u.has("m")) {
    // Same rule as EFFORT: only a mix the control offers; anything else is the
    // default. mr / mh are clamped by Python (workload_mix.custom_mix). mr is
    // in:out ("1:3"); links from before the boxes were whole numbers carry a
    // decimal ratio (0.3333), which ratioToPair turns into the same pair.
    const mixEl = document.getElementById("filter-mix");
    const opts = (window.AF.manifest && window.AF.manifest.mix_options) || [];
    const want = u.get("m");
    if (mixEl) mixEl.value = opts.some(o => o.value === want) ? want
      : ((window.AF.manifest && window.AF.manifest.default_mix) || "ours");
    if (want === "custom") {
      const mr = u.get("mr");
      let ratio = null;
      if (mr && mr.includes(":")) {
        const [a, b] = mr.split(":").map(Number);
        if (_finite(a) && _finite(b) && a >= 0 && b > 0) ratio = a / b;
      } else if (_finite(mr)) {
        ratio = Number(mr);
      }
      const mh = _finite(u.get("mh")) ? Number(u.get("mh")) : null;
      if (ratio != null) setCustomBoxes(Math.min(MIX_TOKEN_MAX, Math.max(0, ratio)), mh ?? 0);
      else if (mh != null) setCustomBoxes(null, mh);
    }
    rememberMix();
    syncMixCustom();
  }
  if (u.get("s")) {
    const sEl = document.getElementById("model-search");
    if (sEl) sEl.value = u.get("s").slice(0, 120);
  }
  if (u.has("x") && setRadioIfOffered("overview-xaxis", u.get("x"))) updateOverviewCaption();

  // Economics. The selects were filled from the manifest in loadManifest.
  if (u.has("ev")) setRadioIfOffered("econ-view", u.get("ev"));
  if (u.has("eg")) setSelectIfOffered("econ-serve-gpu", u.get("eg"));
  if (u.has("eb")) setRadioIfOffered("econ-serve-basis", u.get("eb"));
  if (_finite(u.get("eu"))) {
    const el = document.getElementById("econ-util");
    if (el) {
      const v = Math.min(Number(el.max || 100), Math.max(Number(el.min || 0), Number(u.get("eu"))));
      el.value = String(v);
      el.dataset.userSet = "1";
      const out = document.getElementById("econ-util-value");
      if (out) out.textContent = el.value + "%";
    }
  }
  if (u.has("cg")) setSelectIfOffered("econ-compute-gpu", u.get("cg"));
  if (u.has("cp")) setSelectIfOffered("econ-compute-preset", u.get("cp"));
  if (u.has("cx")) {
    // Python clamps each box to compute_options().bounds.
    u.get("cx").split(",").slice(0, ECON_COMPUTE_BOXES.length).forEach((v, i) => {
      const el = document.getElementById(ECON_COMPUTE_BOXES[i]);
      if (el) el.value = _finite(v) ? String(Number(v)) : "";
    });
  }
  syncEconComputePlaceholders();

  // Image / video, and Run Local's static TAGS list.
  if (u.has("lt")) setMultiFromList("local-tags", u.get("lt"));
  if (u.has("ip")) setMultiFromList("image-provider-filter", u.get("ip"));
  if (u.has("it")) setMultiFromList("image-tag-filter", u.get("it"));
  if (u.has("vp")) setMultiFromList("video-provider-filter", u.get("vp"));
  if (u.has("vt")) setMultiFromList("video-tag-filter", u.get("vt"));
  if (u.has("vm")) setSelectIfOffered("video-mode-filter", u.get("vm"));

  // Run Local's selects arrive with Python; hold its keys until then.
  const local = {};
  LOCAL_URL_KEYS.forEach(k => { if (u.has(k)) local[k] = u.get(k); });
  window.AF.pendingLocalUrl = Object.keys(local).length ? local : null;

  syncMultiPickers();
  readGlobalFilters();
  if (u.get("tab")) switchTab(u.get("tab"));   // switchTab validates
}

// Run Local's part of the URL, once populateDynamicSelects has filled the
// selects (and recorded their defaults). Same rules: offered values only.
function applyLocalUrlState() {
  const want = window.AF.pendingLocalUrl;
  window.AF.pendingLocalUrl = null;
  if (!want) return;
  if (want.lg && setSelectIfOffered("local-gpu-preset", want.lg)) {
    const hw = window.AF.gpuMeta && window.AF.gpuMeta[want.lg];
    if (hw) {
      window.AF.localHwMeta = hw;
      setVramFromPreset("local-vram", hw, true);
    }
  }
  if (want.lb) setRadioIfOffered("local-rate-basis", want.lb);
  setRateFromPreset(true);
  if (want.ln) setSelectIfOffered("local-num-gpus", want.ln);
  if (want.lq) setSelectIfOffered("local-quant", want.lq);
  if (want.lc) setSelectIfOffered("local-context", want.lc);
  if (want.ls) setSelectIfOffered("local-speed-mode", want.ls);
  if (_finite(want.lv) && Number(want.lv) > 0) {
    const el = document.getElementById("local-vram");
    if (el) {
      el.value = String(Number(want.lv));
      el.dataset.userTyped = "1";
      syncVramNote("local-vram", window.AF.localHwMeta);
    }
  }
  if (_finite(want.lr) && Number(want.lr) >= 0) {
    const el = document.getElementById("local-gpu-rate");
    if (el) { el.value = String(Number(want.lr)); el.dataset.userTyped = "1"; }
  }
  syncUrl();
}

// ---- Detail panel — Plotly click on pareto → model_detail HTML ----
function wireDetailPanel() {
  document.getElementById("detail-close").onclick = () => {
    document.getElementById("detail-panel").className = "detail-panel";
    highlightPoint(null);
  };
  document.getElementById("detail-add-compare").onclick = async () => {
    const m = window.AF.detailModel; if (!m) return;
    const sel = document.getElementById("radar-model-select");
    const chosen = Array.from(sel.selectedOptions).map(o => o.value);
    const ordered = (window.AF.compareOrder || []).filter(v => chosen.includes(v));
    const base = ordered.length ? ordered : chosen;
    // Evict the oldest pick rather than refusing the new one. Both renderings
    // default to exactly 5 models, so on a fresh page load this button — the
    // detail panel's only call to action — was a silent no-op that still
    // switched tabs.
    const keep = base.includes(m) ? base : base.slice(-(COMPARE_MAX - 1)).concat([m]);
    window.AF.compareOrder = keep;
    // Hand the selection over explicitly and go through switchTab. Only
    // setting .selected did nothing when the option list was stale (built
    // under a narrower filter, so `m` had no <option>) while still evicting a
    // pick; and toggling panels by hand skipped switchTab's resize, leaving
    // the radar at 700 px with the detail panel still open over it. The
    // tab-switch trigger re-syncs the options from the current filters.
    window.AF._compareWanted = keep;
    switchTab("compare");
  };
  attachParetoClickHandler();
}

// Ring the mark whose details the panel is showing, so the reader can see
// which bubble they clicked once the hover is gone. One extra trace, tagged by
// meta; null removes it. A Python re-render (Plotly.react) drops it too.
function highlightPoint(pt) {
  const div = document.getElementById("chart-pareto");
  if (!div || !Array.isArray(div.data) || typeof Plotly === "undefined") return;
  const idx = div.data.findIndex(t => t.meta === "af-selected");
  try {
    if (idx >= 0) Plotly.deleteTraces(div, idx);
    if (!pt || pt.x == null || pt.y == null) return;
    const size = Number(pt["marker.size"]) || (pt.data && pt.data.marker
      && Number(Array.isArray(pt.data.marker.size) ? pt.data.marker.size[pt.pointIndex]
                                                     : pt.data.marker.size)) || 14;
    Plotly.addTraces(div, {
      type: "scatter", mode: "markers", x: [pt.x], y: [pt.y], meta: "af-selected",
      showlegend: false, hoverinfo: "skip", zorder: 10,
      marker: { symbol: "circle-open", size: size + 12, color: "#00d4ff",
                line: { width: 2, color: "#00d4ff" } },
    });
  } catch (e) { console.warn("highlight:", e); }
}

// Attach (or re-attach) plotly_click on the Pareto chart.
// Must be called after every Plotly.react on that div because react() clears handlers.
function attachParetoClickHandler() {
  const div = document.getElementById("chart-pareto");
  if (!div || !div.on) return;
  div.removeAllListeners && div.removeAllListeners("plotly_click");
  div.on("plotly_click", async (ev) => {
    if (!window.AF.pyReady) return;
    const cd = ev.points?.[0]?.customdata;
    if (!cd) return;
    // cd[0]/cd[1] are HTML-escaped for the hover template; the raw model and
    // provider ride at cd[5]/cd[6], and model_detail looks up by the raw name
    // ("A&B" escaped to "A&amp;B" matches nothing). Older figures lack them.
    const model = Array.isArray(cd) ? (cd[5] ?? cd[0]) : cd;
    const provider = Array.isArray(cd) ? (cd[6] ?? cd[1]) : "";
    try {
      const mix = readMix();
      const html = await window.AF.callPyRaw("model_detail", model, provider, mix);
      if (!html) return;
      document.getElementById("detail-panel-body").innerHTML = html;
      document.getElementById("detail-panel").className = "detail-panel open";
      highlightPoint(ev.points[0]);
      window.AF.detailModel = model;
      window.AF.detailProvider = provider;
      window.AF.detailMix = JSON.stringify(mix);
    } catch (e) { console.error("model_detail failed:", e); }
  });
}

// The panel states a price at a MIX. When MIX changes with the panel open,
// every chart behind it re-prices, so the panel is re-requested at the new mix
// rather than left quoting the old one beside them.
async function refreshDetailPanel() {
  const panel = document.getElementById("detail-panel");
  const model = window.AF.detailModel;
  if (!panel || !model || !panel.classList.contains("open")) return;
  const mix = readMix();
  const key = JSON.stringify(mix);
  if (key === window.AF.detailMix) return;
  try {
    const html = await window.AF.callPyRaw("model_detail", model,
                                            window.AF.detailProvider || "", mix);
    // Superseded by another click or another mix change: drop this answer.
    if (window.AF.detailModel !== model || JSON.stringify(readMix()) !== key) return;
    if (!html) { panel.className = "detail-panel"; window.AF.detailModel = null; return; }
    document.getElementById("detail-panel-body").innerHTML = html;
    window.AF.detailMix = key;
  } catch (e) { console.error("model_detail failed:", e); }
}

// ---- Overview caption: one captions.py key per x axis ----
const OVERVIEW_CAPTION_KEYS = { price: "overview_price", speed: "overview_speed", task: "overview_task" };
function updateOverviewCaption() {
  const x = document.querySelector('input[name="overview-xaxis"]:checked')?.value || "price";
  const el = document.getElementById("overview-desc");
  if (el && !fillCaption(el, OVERVIEW_CAPTION_KEYS[x] || "overview_price")) {
    fillCaption(el, "overview_price");
  }
}

// Pre-rendered figure per Overview x axis (docs/figures/<id>.json).
const OVERVIEW_FIGURES = { price: "pareto", speed: "quadrant", task: "pareto_task" };

function currentOverviewX() {
  return document.querySelector('input[name="overview-xaxis"]:checked')?.value || "price";
}

// ---- Wire per-tab controls ----
function wireTabControls() {
  // Overview X-axis
  document.querySelectorAll('input[name="overview-xaxis"]').forEach(r => {
    r.onchange = async () => {
      // Pre-boot, rerenderActiveFilterCharts returns early — so the caption
      // flipped to "Bubble size = affordability (larger = cheaper)" over a
      // chart whose x-axis still read "Price (USD / 1M tokens)": an exactly
      // inverted reading of the same picture. The Speed view has a pre-built
      // figure (docs/figures/quadrant.json) that was never fetched; use it, and
      // only then move the caption.
      const x = document.querySelector('input[name="overview-xaxis"]:checked')?.value || "price";
      if (!window.AF.pyReady) {
        try {
          await renderFigure("chart-pareto", OVERVIEW_FIGURES[x] || "pareto");
        } catch (e) { console.error("pre-boot overview render failed:", e); }
      }
      updateOverviewCaption();
      rerenderActiveFilterCharts();
    };
  });

  // Rankings sort
  document.querySelectorAll('input[name="rankings-sort"]').forEach(r => {
    r.onchange = () => rerenderActiveFilterCharts();
  });

  // Compare model select
  const radarSel = document.getElementById("radar-model-select");
  if (radarSel) {
    radarSel.onchange = () => {
      // Track WHEN each model was picked, not where it sits in the list.
      // selectedOptions is document order, so `opts[opts.length - 1]` was the
      // bottom-most option, not the newest: picking a 6th model below the
      // current five silently deselected the one just clicked (a no-op), and
      // picking one above it made an unrelated model vanish instead.
      const now = Array.from(radarSel.selectedOptions).map(o => o.value);
      const previous = (window.AF.compareOrder || []).filter(v => now.includes(v));
      const added = now.filter(v => !previous.includes(v));
      let order = previous.concat(added);
      if (order.length > COMPARE_MAX) order = order.slice(-COMPARE_MAX);
      window.AF.compareOrder = order;
      Array.from(radarSel.options).forEach(o => { o.selected = order.includes(o.value); });
      refreshCompare("radar-model-select");
    };
  }

  // Budget tokens
  const budgetInput = document.getElementById("budget-tokens");
  if (budgetInput) {
    budgetInput.oninput = debounce(() => rerenderActiveFilterCharts(), 300);
  }

  // Budget minimum intelligence. The readout tracks the drag immediately; the
  // re-render is debounced so dragging does not queue a call per pixel.
  const minIntel = document.getElementById("budget-min-intelligence");
  const minIntelOut = document.getElementById("budget-min-intelligence-value");
  if (minIntel) {
    const debouncedBudget = debounce(() => rerenderActiveFilterCharts(), 200);
    minIntel.oninput = () => {
      if (minIntelOut) minIntelOut.textContent = minIntel.value;
      debouncedBudget();
    };
  }

  // Table sort controls
  const tableSortCol = document.getElementById("table-sort-col");
  const tableSortDir = document.getElementById("table-sort-dir");
  if (tableSortCol) tableSortCol.onchange = () => refreshTable();
  if (tableSortDir) tableSortDir.onchange = () => refreshTable();

  // Every Run Local control goes through ONE 150 ms debounce into the
  // coalescing refresher, so arrowing through a select or ctrl-clicking three
  // tags is one update_local, not one per change.
  const scheduleLocal = debounce(() => refreshLocal(), LOCAL_DEBOUNCE_MS);

  // Local GPU preset — resolved from the table gpu_options shipped at boot, in
  // this tick: localHwMeta and the VRAM box change together with the dropdown,
  // before any refresh can read them. This is a real preset change, so it is
  // the one place allowed to overwrite a typed VRAM figure.
  const localGpu = document.getElementById("local-gpu-preset");
  if (localGpu) {
    localGpu.onchange = () => {
      const hw = window.AF.gpuMeta[localGpu.value];
      if (hw) {
        window.AF.localHwMeta = hw;
        setVramFromPreset("local-vram", hw, true);
        setRateFromPreset(true);
      }
      scheduleLocal();
    };
  }
  // $/GPU-HR: typing marks the box as the visitor's own figure; OWN / RENT
  // re-fill it from the preset.
  const localRate = document.getElementById("local-gpu-rate");
  if (localRate) {
    localRate.oninput = () => { localRate.dataset.userTyped = "1"; scheduleLocal(); };
  }
  document.querySelectorAll('input[name="local-rate-basis"]').forEach(r => {
    r.onchange = () => { setRateFromPreset(true); scheduleLocal(); };
  });

  // Economics: VIEW switches containers and controls at once (pre-boot too,
  // from the pre-rendered figures); the Serve controls go through a debounce
  // into the view's coalescing refresher.
  document.querySelectorAll('input[name="econ-view"]').forEach(r => {
    r.onchange = () => {
      showEconView(currentEconView());
      rerenderActiveFilterCharts();
    };
  });
  const scheduleEcon = debounce(() => refreshers.economics(), LOCAL_DEBOUNCE_MS);
  const econGpu = document.getElementById("econ-serve-gpu");
  if (econGpu) econGpu.onchange = scheduleEcon;
  document.querySelectorAll('input[name="econ-serve-basis"]').forEach(r => {
    r.onchange = scheduleEcon;
  });
  // Compute: a GPU change clears the per-GPU boxes (CAPEX, kW) and a preset
  // change the financing boxes (LIFE, RATE), so a typed value never silently
  // carries over to a part or preset it was not typed for; placeholders and
  // tooltips follow in the same tick.
  const compGpu = document.getElementById("econ-compute-gpu");
  if (compGpu) compGpu.onchange = () => {
    ["econ-compute-capex", "econ-compute-kw"].forEach(id => {
      const el = document.getElementById(id); if (el) el.value = "";
    });
    syncEconComputePlaceholders();
    scheduleEcon();
  };
  const compPreset = document.getElementById("econ-compute-preset");
  if (compPreset) compPreset.onchange = () => {
    ["econ-compute-life", "econ-compute-rate"].forEach(id => {
      const el = document.getElementById(id); if (el) el.value = "";
    });
    syncEconComputePlaceholders();
    scheduleEcon();
  };
  ECON_COMPUTE_BOXES.forEach(id => {
    const el = document.getElementById(id);
    if (el) el.oninput = scheduleEcon;
  });
  const econUtil = document.getElementById("econ-util");
  const econUtilOut = document.getElementById("econ-util-value");
  if (econUtil) {
    const debouncedUtil = debounce(() => refreshers.economics(), 200);
    econUtil.oninput = () => {
      econUtil.dataset.userSet = "1";
      if (econUtilOut) econUtilOut.textContent = econUtil.value + "%";
      debouncedUtil();
    };
  }
  // Local VRAM, num GPUs, quant, context, speed, tags
  const localVram = document.getElementById("local-vram");
  if (localVram) {
    localVram.oninput = () => {
      localVram.dataset.userTyped = "1";
      syncVramNote("local-vram", window.AF.localHwMeta);
      scheduleLocal();
    };
  }
  ["local-num-gpus", "local-quant", "local-context", "local-speed-mode", "local-tags"]
    .forEach(id => {
      const el = document.getElementById(id);
      if (el) el.onchange = scheduleLocal;
    });

  // Image Gen filters
  const scheduleImage = debounce(() => refreshImage(), LOCAL_DEBOUNCE_MS);
  ["image-provider-filter", "image-tag-filter"].forEach(id => {
    const el = document.getElementById(id);
    if (el) el.onchange = scheduleImage;
  });

  // Video Gen filters
  const scheduleVideo = debounce(() => refreshVideo(), LOCAL_DEBOUNCE_MS);
  ["video-mode-filter", "video-provider-filter", "video-tag-filter"].forEach(id => {
    const el = document.getElementById(id);
    if (el) el.onchange = scheduleVideo;
  });

  // Agent Stack mode radios — update row visibility immediately (pre-boot), then refresh data
  const scheduleRecommend = debounce(() => refreshRecommend(), LOCAL_DEBOUNCE_MS);
  document.querySelectorAll('input[name="recommend-mode"]').forEach(r => {
    r.onchange = () => { showTabControls("recommend"); scheduleRecommend(); };
  });
  // Agent Stack providers checkboxes
  document.querySelectorAll('input[name="recommend-providers"]').forEach(c => {
    c.onchange = scheduleRecommend;
  });
  // Agent Stack hardware controls
  const recGpu = document.getElementById("recommend-gpu-preset");
  const recVram = document.getElementById("recommend-vram");
  const recNumGpus = document.getElementById("recommend-num-gpus");
  const recQuant = document.getElementById("recommend-quant");
  if (recGpu) recGpu.onchange = () => {
    // Sync VRAM to the selected preset so the 'fits' filter uses the real
    // hardware capacity (mirrors the Local tab + Dash update_recommend_hw).
    // Same in-tick table lookup as the Local preset.
    setVramFromPreset("recommend-vram", window.AF.gpuMeta[recGpu.value], true);
    scheduleRecommend();
  };
  if (recVram) {
    recVram.oninput = () => {
      recVram.dataset.userTyped = "1";
      syncVramNote("recommend-vram", recGpu && window.AF.gpuMeta[recGpu.value]);
      scheduleRecommend();
    };
  }
  if (recNumGpus) recNumGpus.onchange = scheduleRecommend;
  if (recQuant) recQuant.onchange = scheduleRecommend;
}

async function init() {
  buildTabsAndPanels();
  // Inject overview caption just above the chart-pareto card (matches Dash app layout)
  const overviewPanel = document.getElementById("panel-overview");
  if (overviewPanel) {
    const cap = document.createElement("div");  // holds a <details>: not a <p>
    cap.id = "overview-desc";
    cap.className = "chart-caption";
    overviewPanel.insertBefore(cap, overviewPanel.firstChild);
  }
  await loadManifest();
  document.querySelectorAll("select[data-picker]").forEach(enhanceMultiSelect);
  // Pyodide first: its boot only needs the manifest version, and it used to
  // wait for all twelve figures to be fetched and drawn. The worker's "ready"
  // handler waits on uiReady before touching any control.
  let markUiReady;
  window.AF.uiReady = new Promise(r => { markUiReady = r; });
  bootPyodide();      // fire-and-forget; pyReady gate protects filter calls
  try {
    renderFreshness();
    setInterval(renderFreshness, 60000);
    // Show controls for the initial tab
    showTabControls("overview");
    wireGlobalControls();
    setExportPending(!window.AF.pyReady);
    wireTabControls();
    updateOverviewCaption();  // set caption for initial price x-axis
    wireDetailPanel();  // wires close/add-compare immediately; pareto click re-attached after each render
    applyUrlState();    // restore tab + filters from URL params (pure JS, no Pyodide needed)
  } finally {
    markUiReady();      // never strand the worker's ready handler
  }
  // Only the visible tab's pre-rendered figures; the rest load on first visit
  // (switchTab), into a panel that is visible and so measured correctly.
  await loadStaticFigures(window.AF.state.tab);
}
init().catch(err => {
  const s = document.getElementById("py-status");
  if (s) { s.style.display = "block"; s.textContent = "Failed to load: " + err.message; }
});
