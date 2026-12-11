"use strict";
const $ = (sel, root = document) => root.querySelector(sel);
const main = $("#main");
const state = { docs: [], doc: null, status: {}, chats: {}, filters: { q: "", label: "", aspect: "" }, focus: null, evaluation: null };

/* Every piece of document text goes through esc() before it reaches innerHTML. */
const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const pct = (v) => Math.round(v * 100) + "%";
const cap = (v) => v.charAt(0).toUpperCase() + v.slice(1);
const signed = (n) => (n > 0 ? "+" : "") + n;
const tone = (n) => (n > 0.15 ? "positive" : n < -0.15 ? "negative" : "neutral");

async function api(path, options = {}) {
  options.headers = { "X-FinDocAI": "1", ...(options.headers || {}) };
  if (options.json) {
    options.body = JSON.stringify(options.json);
    options.headers["Content-Type"] = "application/json";
    options.method = options.method || "POST";
  }
  let res;
  try { res = await fetch(path, options); } catch { throw new Error("Cannot reach the server. Is run.py still running?"); }
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || "Request failed (" + res.status + ")");
  return data;
}

let toastTimer;
function toast(message) {
  const el = $("#toast");
  el.textContent = message;
  el.classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.remove("show"), 4500);
}
const guard = (fn) => async (...args) => { try { await fn(...args); } catch (e) { toast(e.message); } };

/* ---------- library ---------- */
async function refresh(selectId) {
  state.docs = await api("/api/documents");
  const wanted = selectId ?? state.doc?.id ?? state.docs.at(-1)?.id;
  const found = state.docs.find((d) => d.id === wanted) || state.docs.at(-1);
  state.doc = found ? await api("/api/documents/" + found.id) : null;
  renderLibrary();
  render();
}
function renderLibrary() {
  $("#docList").innerHTML = state.docs.length ? state.docs.map((d) => `
    <li class="${d.id === state.doc?.id ? "active" : ""}">
      <button class="pick" data-open="${d.id}" title="${esc(d.name)}">${esc(d.name)}</button>
      <button class="del" data-delete="${d.id}" aria-label="Delete ${esc(d.name)}">✕</button>
    </li>`).join("") : `<li class="muted">None yet</li>`;
}
const upload = guard(async (files) => {
  if (!files.length) return;
  const form = new FormData();
  [...files].forEach((f) => form.append("file", f));
  toast("Analysing " + files.length + (files.length > 1 ? " documents…" : " document…"));
  const { ids } = await api("/api/documents", { method: "POST", body: form });
  location.hash = "overview";
  await refresh(ids.at(-1));
  toast("Analysis ready");
});
const loadSamples = guard(async () => {
  const { ids } = await api("/api/samples", { method: "POST" });
  await refresh(ids.at(-1));
  toast("Two sample quarterly reports loaded");
});

/* ---------- views ---------- */
function header(title, extra = "") {
  const d = state.doc;
  return `<div class="head"><div><h1>${esc(title)}</h1><p class="muted">${esc(d.name)}</p></div><div class="actions">${extra}</div></div>`;
}

function welcome() {
  main.innerHTML = `
    <div class="hero">
      <h1>Find what a financial report is really saying.</h1>
      <p>Upload an annual report, quarterly result or earnings call transcript. Get tone by topic, passages that need a second look, and answers that point to the exact page.</p>
      <div class="actions">
        <label class="button primary" for="fileInput">Upload documents</label>
        <button class="button" id="samplesBtn">Try the sample reports</button>
      </div>
      <p class="muted">PDF, DOCX, TXT or MD. You can also drag files onto this window.</p>
    </div>
    ${tryBox()}`;
}

function tryBox() {
  return `<section class="sheet try"><h2>Test a sentence</h2>
    <form id="tryForm">
      <label class="sr-only" for="tryText">Sentence to analyse</label>
      <textarea id="tryText" maxlength="2000">Despite higher revenue, net debt rose sharply and the company breached a loan covenant.</textarea>
      <button class="button">Analyse sentence</button>
    </form><div id="tryOut" aria-live="polite"></div></section>`;
}

function highlight(text, phrases) {
  let html = esc(text);
  [...new Set(phrases)].sort((a, b) => b.length - a.length).forEach((p) => {
    const safe = esc(p).replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    html = html.replace(new RegExp(safe, "i"), (m) => "<mark>" + m + "</mark>");
  });
  return html;
}

function overview() {
  const d = state.doc, s = d.stats, total = s.sentences;
  const biggest = Math.max(...d.sentences.map((x) => Math.abs(x.polarity)), 0.01);
  main.innerHTML = header("Overview",
    `<a class="button" href="/api/documents/${d.id}/report.pdf">Download PDF report</a>
     <a class="button" href="/api/documents/${d.id}/sentences.csv">Export CSV</a>`) + `
    <section class="sheet tape-wrap">
      <h2>Signal tape</h2>
      <p class="muted">Every sentence in reading order. Bars above the line are positive, below are negative. Select one to read it.</p>
      <div class="tape">${d.sentences.map((x) => `<button class="${x.label}" data-tape="${x.id}" aria-label="Sentence ${x.id + 1}, ${x.label}"><i style="${x.label === "neutral" ? "" : "height:" + Math.max(6, Math.abs(x.polarity) / biggest * 48) + "%"}"></i></button>`).join("")}</div>
      <div class="tape-read muted" id="tapeRead">Select a bar to read its sentence.</div>
    </section>
    <div class="figures">
      <div class="figure"><b class="${s.net_tone > 0 ? "positive-text" : s.net_tone < 0 ? "negative-text" : ""}">${signed(s.net_tone)}</b><span>Net tone, from −100 to +100</span></div>
      <div class="figure"><b>${s.flags}</b><span>Risk flags, ${s.high_flags} high</span></div>
      <div class="figure"><b>${s.sentences}</b><span>Sentences read</span></div>
      <div class="figure"><b>${s.pages}</b><span>Pages</span></div>
      <div class="figure"><b>${s.seconds}s</b><span>Analysis time</span></div>
    </div>
    <div class="grid two">
      <section class="sheet"><h2>Tone by topic</h2>
        ${d.aspects.map((a) => `<button class="aspect" data-aspect="${esc(a.aspect)}">
          <span>${esc(a.aspect)}</span>
          <span class="diverge"><i class="bg-${a.score >= 0 ? "positive" : "negative"}" style="${a.score >= 0 ? "left:50%" : "right:50%"};width:${Math.min(50, Math.abs(a.score) * 50)}%"></i></span>
          <span class="verdict">${a.verdict}<small>${a.mentions} mention${a.mentions === 1 ? "" : "s"}</small></span></button>`).join("")}
        <h3 style="margin:20px 0 10px">Sentiment mix</h3>
        <div class="mix">${["positive", "neutral", "negative"].map((l) => `<i class="bg-${l}" style="width:${100 * s.counts[l] / total}%"></i>`).join("")}</div>
        <div class="legend">${["positive", "neutral", "negative"].map((l) => `<span><i class="bg-${l}"></i>${cap(l)} ${s.counts[l]} (${pct(s.counts[l] / total)})</span>`).join("")}</div>
      </section>
      <section class="sheet"><h2>Key sentences</h2>
        <ul class="summary">${d.summary.map((x) => `<li class="${x.label}">${esc(x.text)} <button class="link cite" data-goto="${x.sentence_id}">page ${x.page}</button></li>`).join("")}</ul>
        ${state.status.llm ? `<button class="button" id="llmBtn">Write summary with ${esc(state.status.llm)}</button><p id="llmOut" style="white-space:pre-wrap;margin-top:12px"></p>` : ""}
      </section>
    </div>
    <section class="sheet" style="margin-top:18px"><h2>Recurring themes</h2>
      <div class="themes">${d.themes.map((t) => `<button class="theme ${tone(t.polarity)}" data-theme-term="${esc(t.term)}">${esc(t.term)} <span class="muted">${t.count}</span></button>`).join("") || `<span class="muted">The document is too short to find repeated themes.</span>`}</div>
    </section>
    ${tryBox()}`;
}

function evidence() {
  const d = state.doc, f = state.filters;
  main.innerHTML = header("Evidence") + `
    <div class="filters">
      <input class="grow" type="search" id="fq" placeholder="Search the text" aria-label="Search the text" value="${esc(f.q)}">
      <select id="fl" aria-label="Sentiment"><option value="">All sentiment</option>${["positive", "neutral", "negative"].map((l) => `<option value="${l}" ${f.label === l ? "selected" : ""}>${cap(l)}</option>`).join("")}</select>
      <select id="fa" aria-label="Topic"><option value="">All topics</option>${d.aspects.map((a) => `<option ${f.aspect === a.aspect ? "selected" : ""}>${esc(a.aspect)}</option>`).join("")}</select>
    </div><div id="rows"></div>`;
  drawRows();
  if (state.focus !== null) {
    const el = $("#s" + state.focus);
    if (el) { el.scrollIntoView({ block: "center" }); el.classList.add("flash"); }
    state.focus = null;
  }
}
function drawRows() {
  const f = state.filters, q = f.q.toLowerCase();
  const rows = state.doc.sentences.filter((s) => (!f.label || s.label === f.label) && (!f.aspect || s.aspects.includes(f.aspect)) && (!q || s.text.toLowerCase().includes(q)));
  const limit = state.focus !== null ? Math.max(300, rows.findIndex((r) => r.id === state.focus) + 20) : 300;
  $("#rows").innerHTML = (rows.length ? `<p class="muted" style="margin-bottom:10px">${rows.length} sentence${rows.length === 1 ? "" : "s"}${rows.length > limit ? ", showing the first " + limit : ""}. Highlighted words drove the score.</p>` : `<p>No sentences match. Clear a filter to see more.</p>`) +
    rows.slice(0, limit).map((s) => `<article class="passage ${s.label}" id="s${s.id}">
      <p>${highlight(s.text, s.cues.map((c) => c.phrase))}</p>
      <div class="meta"><b>${cap(s.label)}</b><span>Model score ${pct(s.confidence)}</span><span>Page ${s.page}</span><span>${esc(s.section)}</span>${s.aspects.length ? `<span>${s.aspects.map(esc).join(", ")}</span>` : ""}</div></article>`).join("");
}

function risks() {
  const flags = state.doc.risks;
  const groups = {};
  flags.forEach((f) => (groups[f.category] ||= []).push(f));
  main.innerHTML = header("Risk flags") + `
    <p class="muted" style="margin-bottom:18px;max-width:70ch">These are prompts for a person to review, found by language patterns. They are not verified risk ratings.</p>` +
    (flags.length ? Object.entries(groups).map(([name, items]) => `
      <section style="margin-bottom:24px"><h2>${esc(name)}</h2><p class="muted" style="margin-bottom:10px">${esc(items[0].why)}</p>
      ${items.map((f) => `<article class="passage ${f.level === "high" ? "negative" : ""}"><p>${highlight(f.text, [f.match])}</p>
        <div class="meta"><span class="level ${f.level}">${cap(f.level)} attention</span><span>Page ${f.page}</span><span>${esc(f.section)}</span>
        <button class="link" data-goto="${f.sentence_id}">Show in evidence</button></div></article>`).join("")}</section>`).join("")
      : `<p>No risk-related language was matched in this document.</p>`);
}

const SUGGESTIONS = ["What does management say about next quarter?", "What happened to revenue?", "How did net debt change?", "What pressured margins?", "Are there legal or tax issues?"];
function ask() {
  const chat = state.chats[state.doc.id] || [];
  main.innerHTML = header("Ask the document") + `
    <form id="askForm" class="ask-row"><input class="grow" type="text" id="question" maxlength="500" placeholder="Ask about revenue, debt, outlook…" aria-label="Your question" autocomplete="off"><button class="button primary">Ask</button></form>
    <div class="chips">${SUGGESTIONS.map((s) => `<button class="button" data-suggest="${esc(s)}">${esc(s)}</button>`).join("")}</div>
    <div id="chat" aria-live="polite">${chat.map((turn, t) => {
      const a = turn.a;
      const body = esc(a.answer).replace(/\[(\d+)\]/g, (m, n) => `<sup><a href="#" data-source="${t}-${n}">${n}</a></sup>`);
      return `<section class="sheet turn"><h3>${esc(turn.q)}</h3><p class="answer">${body}</p>
        <p class="meta">${a.supported ? (a.mode === "llm" ? "Written by a language model from the passages below. Check them." : "Quoted directly from the document.") : "No answer given rather than a guess."}</p>
        ${a.sources.length ? `<details id="src${t}"><summary>Source passages (${a.sources.length})</summary>${a.sources.map((s) => `<article class="passage" id="p${t}-${s.n}"><p>${esc(s.text)}</p><div class="meta"><span>[${s.n}]</span><span>Page ${s.page}</span><span>${esc(s.section)}</span></div></article>`).join("")}</details>` : ""}</section>`;
    }).reverse().join("")}</div>`;
}
const submitQuestion = guard(async (q) => {
  if (!q.trim()) return;
  const id = state.doc.id;
  const a = await api(`/api/documents/${id}/ask`, { json: { question: q } });
  (state.chats[id] ||= []).push({ q, a });
  if (location.hash === "#ask" && state.doc.id === id) ask();
});

function compare() {
  const docs = state.docs;
  if (docs.length < 2) {
    main.innerHTML = header("Compare reports") + `<p>Upload a second report to compare periods or companies.</p><div class="actions" style="margin-top:14px"><label class="button primary" for="fileInput">Upload documents</label><button class="button" id="samplesBtn">Load the sample reports</button></div>`;
    return;
  }
  const pick = state.pair && state.pair.every((id) => docs.some((d) => d.id === id)) ? state.pair : [docs.at(-2).id, docs.at(-1).id];
  state.pair = pick;
  const [a, b] = pick.map((id) => docs.find((d) => d.id === id));
  const options = (sel) => docs.map((d) => `<option value="${d.id}" ${d.id === sel ? "selected" : ""}>${esc(d.name)}</option>`).join("");
  const change = (x, y, goodUp = true, digits = 0) => {
    const diff = +(y - x).toFixed(digits);
    return `<b class="${diff === 0 ? "" : (diff > 0) === goodUp ? "positive-text" : "negative-text"}">${signed(diff)}</b>`;
  };
  const row = (label, x, y, goodUp, digits) => `<tr><th scope="row">${label}</th><td>${x}</td><td>${y}</td><td>${change(x, y, goodUp, digits)}</td></tr>`;
  const share = (d, l) => Math.round(100 * d.stats.counts[l] / d.stats.sentences);
  main.innerHTML = `<div class="head"><h1>Compare reports</h1></div>
    <div class="filters"><label>Earlier <select id="cmpA">${options(a.id)}</select></label><label>Later <select id="cmpB">${options(b.id)}</select></label></div>
    <section class="sheet scroll"><table>
      <thead><tr><th>Measure</th><th>${esc(a.name)}</th><th>${esc(b.name)}</th><th>Change</th></tr></thead>
      <tbody>
        ${row("Net tone", a.stats.net_tone, b.stats.net_tone)}
        ${row("Positive sentences (%)", share(a, "positive"), share(b, "positive"))}
        ${row("Negative sentences (%)", share(a, "negative"), share(b, "negative"), false)}
        ${row("Risk flags", a.stats.flags, b.stats.flags, false)}
        ${row("High-attention flags", a.stats.high_flags, b.stats.high_flags, false)}
        ${a.aspects.map((x, i) => row(esc(x.aspect) + " tone", +x.score.toFixed(2), +b.aspects[i].score.toFixed(2), true, 2)).join("")}
      </tbody></table></section>
    ${a.engine !== b.engine ? `<p class="negative-text">These were analysed with different engines, so treat the change with care.</p>` : ""}
    <section class="sheet" style="margin-top:18px"><h2>Net tone across all documents</h2>${toneChart(docs)}</section>`;
}
function toneChart(docs) {
  return docs.map((d) => `<div class="aspect" style="grid-template-columns:minmax(90px,230px) 1fr 50px;cursor:default">
    <span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap" title="${esc(d.name)}">${esc(d.name)}</span>
    <span class="diverge"><i class="bg-${d.stats.net_tone >= 0 ? "positive" : "negative"}" style="${d.stats.net_tone >= 0 ? "left:50%" : "right:50%"};width:${Math.abs(d.stats.net_tone) / 2}%"></i></span>
    <span class="verdict num">${signed(d.stats.net_tone)}</span></div>`).join("");
}

const suiteHtml = (suite) => {
  if (!suite || !suite.length) return `<section class="sheet"><h2>Real-data results</h2><p>Not run yet. Run <code>python prepare_datasets.py</code>, then <code>python -m backend.evaluate --suite</code> (add <code>--llm</code> for the language model) and reload this page.</p></section>`;
  return `<h2 style="margin:6px 0">Real-data results</h2>` + suite.map((e) => `<section class="sheet scroll" style="margin-bottom:14px"><h2>${esc(e.title)}</h2>
    <p class="muted">${esc(e.dataset)}. ${e.train_size} training, ${e.test_size} test sentences.</p>
    <table><thead><tr><th>Model</th><th>Type</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1</th><th>ms / sentence</th></tr></thead>
    <tbody>${e.results.map((m) => `<tr><th scope="row">${esc(m.model)}</th><td>${esc(m.family || "")}</td><td>${pct(m.accuracy)}</td><td>${pct(m.precision)}</td><td>${pct(m.recall)}</td><td>${pct(m.f1)}</td><td>${m.ms_per_sentence}</td></tr>`).join("")}</tbody></table>
    ${(e.notes || []).map((n) => `<p class="muted">${esc(n)}</p>`).join("")}</section>`).join("");
};

const lab = guard(async () => {
  main.innerHTML = `<div class="head"><h1>Model lab</h1></div><p>Running the evaluation…</p>`;
  state.evaluation ||= await api("/api/evaluation");
  if (location.hash !== "#lab") return;
  const { sentiment: s, retrieval: r } = state.evaluation;
  const matrix = (m) => {
    const max = Math.max(...m.flat(), 1);
    return `<table class="matrix"><tr><th>Actual / predicted</th>${s.labels.map((l) => `<th>${cap(l)}</th>`).join("")}</tr>` +
      m.map((row, i) => `<tr><th>${cap(s.labels[i])}</th>${row.map((v) => `<td style="background:color-mix(in srgb,#E5B800 ${Math.round(v / max * 60)}%,transparent)">${v}</td>`).join("")}</tr>`).join("") + "</table>";
  };
  main.innerHTML = `<div class="head"><div><h1>Model lab</h1><p class="muted">${esc(s.dataset)}. ${s.train_size} training and ${s.test_size} test sentences.</p></div></div>
    ${suiteHtml(state.evaluation.suite)}
    <h2 style="margin:22px 0 6px">Quick demo set</h2>
    <p style="max-width:75ch;margin-bottom:18px">This small bundled set only shows that the evaluation works; it does not predict accuracy on real filings. For reportable results run <code>python prepare_datasets.py</code> then <code>python -m backend.evaluate --suite</code>.</p>
    <section class="sheet scroll"><table><thead><tr><th>Model</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1</th></tr></thead>
      <tbody>${s.results.map((m) => `<tr><th scope="row">${esc(m.model)}</th><td>${pct(m.accuracy)}</td><td>${pct(m.precision)}</td><td>${pct(m.recall)}</td><td>${pct(m.f1)}</td></tr>`).join("")}</tbody></table></section>
    <div class="grid two">${s.results.map((m) => `<section class="sheet scroll"><h2>${esc(m.model)}</h2>${matrix(m.confusion)}
      <details><summary>Per-class results and errors</summary><table><tr><th>Class</th><th>Precision</th><th>Recall</th><th>F1</th></tr>${s.labels.map((l) => `<tr><th>${cap(l)}</th><td>${pct(m.per_class[l].precision)}</td><td>${pct(m.per_class[l].recall)}</td><td>${pct(m.per_class[l]["f1-score"])}</td></tr>`).join("")}</table>
      ${m.errors.map((e) => `<p style="margin-top:8px">${esc(e.text)} <span class="cite">expected ${e.expected}, got ${e.predicted}</span></p>`).join("")}</details></section>`).join("")}</div>
    <section class="sheet" style="margin-top:18px"><h2>Question retrieval</h2>
      <p>The right passage was in the top ${r.k} for <b>${pct(r.hit_rate)}</b> of ${r.questions} questions about the sample reports (mean reciprocal rank ${r.mrr.toFixed(2)}).</p>
      <details><summary>See each question</summary><table>${r.rows.map((x) => `<tr><td>${esc(x.question)}</td><td>${x.found ? "Found at rank " + x.rank : "Missed"}</td></tr>`).join("")}</table></details></section>`;
});

const views = { overview, evidence, risks, ask, compare, lab };
function render() {
  const name = views[location.hash.slice(1)] ? location.hash.slice(1) : "overview";
  document.querySelectorAll("#nav a").forEach((a) => a.toggleAttribute("aria-current", false));
  $(`#nav a[href="#${name}"]`).setAttribute("aria-current", "page");
  if (!state.doc && name !== "lab") return welcome();
  views[name]();
}

/* ---------- events ---------- */
function goTo(id) {
  state.filters = { q: "", label: "", aspect: "" };
  state.focus = +id;
  if (location.hash === "#evidence") evidence(); else location.hash = "evidence";
}
document.addEventListener("click", guard(async (e) => {
  const t = e.target.closest("[data-open],[data-delete],[data-tape],[data-aspect],[data-goto],[data-theme-term],[data-suggest],[data-source],#samplesBtn,#llmBtn,#themeBtn");
  if (!t) return;
  const d = t.dataset;
  if (d.open) { state.filters = { q: "", label: "", aspect: "" }; await refresh(+d.open); }
  else if (d.delete) {
    if (!confirm("Delete this document and its analysis?")) return;
    await api("/api/documents/" + d.delete, { method: "DELETE" });
    if (state.doc?.id === +d.delete) state.doc = null;
    await refresh();
  } else if (d.tape !== undefined) {
    document.querySelectorAll(".tape .sel").forEach((x) => x.classList.remove("sel"));
    t.classList.add("sel");
    const s = state.doc.sentences[+d.tape];
    const read = $("#tapeRead");
    read.classList.remove("muted");
    read.innerHTML = `${highlight(s.text, s.cues.map((c) => c.phrase))} <span class="cite">${cap(s.label)}, ${pct(s.confidence)}, page ${s.page}</span> <button class="link cite" data-goto="${s.id}">Open in evidence</button>`;
  } else if (d.aspect) { state.filters = { q: "", label: "", aspect: d.aspect }; location.hash = "evidence"; }
  else if (d.themeTerm) { state.filters = { q: d.themeTerm, label: "", aspect: "" }; location.hash = "evidence"; }
  else if (d.goto !== undefined) goTo(d.goto);
  else if (d.suggest) await submitQuestion(d.suggest);
  else if (d.source) {
    e.preventDefault();
    const turn = d.source.split("-")[0];
    $("#src" + turn).open = true;
    const el = $("#p" + d.source);
    el.scrollIntoView({ block: "center" });
    el.classList.remove("flash"); void el.offsetWidth; el.classList.add("flash");
  } else if (t.id === "samplesBtn") await loadSamples();
  else if (t.id === "llmBtn") {
    t.disabled = true;
    $("#llmOut").textContent = "Writing…";
    try { $("#llmOut").textContent = (await api(`/api/documents/${state.doc.id}/llm-summary`, { method: "POST" })).summary; }
    catch (err) { $("#llmOut").textContent = ""; throw err; }
    finally { t.disabled = false; }
  } else if (t.id === "themeBtn") setTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark");
}));
document.addEventListener("submit", guard(async (e) => {
  e.preventDefault();
  if (e.target.id === "askForm") {
    const input = $("#question"), q = input.value;
    input.value = "";
    await submitQuestion(q);
  } else if (e.target.id === "tryForm") {
    const text = $("#tryText").value;
    const r = await api("/api/analyse-text", { json: { text } });
    $("#tryOut").innerHTML = `<article class="passage ${r.label}" style="margin-top:14px"><p>${highlight(text, r.cues.map((c) => c.phrase))}</p>
      <div class="meta"><b>${cap(r.label)}</b>${Object.entries(r.probs).map(([k, v]) => `<span>${k} ${pct(v)}</span>`).join("")}</div>
      <div class="meta"><span>Topics: ${r.aspects.map(esc).join(", ") || "none"}</span><span>Flags: ${r.flags.map((f) => esc(f.category)).join(", ") || "none"}</span></div></article>`;
  }
}));
document.addEventListener("input", (e) => {
  const key = { fq: "q", fl: "label", fa: "aspect" }[e.target.id];
  if (key) { state.filters[key] = e.target.value; drawRows(); }
});
document.addEventListener("change", (e) => {
  if (e.target.id === "fileInput") { upload(e.target.files).then(() => (e.target.value = "")); }
  if (e.target.id === "cmpA" || e.target.id === "cmpB") { state.pair = [+$("#cmpA").value, +$("#cmpB").value]; compare(); }
});
let dragDepth = 0;
const hasFiles = (e) => [...(e.dataTransfer?.types || [])].includes("Files");
addEventListener("dragenter", (e) => { if (hasFiles(e)) { e.preventDefault(); dragDepth++; $("#drop").classList.add("on"); } });
addEventListener("dragleave", (e) => { if (hasFiles(e) && --dragDepth <= 0) $("#drop").classList.remove("on"); });
addEventListener("dragover", (e) => { if (hasFiles(e)) e.preventDefault(); });
addEventListener("drop", (e) => { if (hasFiles(e)) { e.preventDefault(); dragDepth = 0; $("#drop").classList.remove("on"); upload(e.dataTransfer.files); } });
addEventListener("hashchange", () => { render(); if (state.focus === null) scrollTo(0, 0); });

function setTheme(name) {
  document.documentElement.dataset.theme = name;
  try { localStorage.setItem("theme", name); } catch { /* storage can be blocked */ }
}
(guard(async () => {
  let saved;
  try { saved = localStorage.getItem("theme"); } catch { /* ignore */ }
  setTheme(saved || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light"));
  state.status = await api("/api/status");
  $("#engine").textContent = "Engine: " + state.status.engine + (state.status.llm ? ". LLM: " + state.status.llm : ". Runs on this computer.");
  await refresh();
}))();
