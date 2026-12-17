// Silent Speak, training page: record prompted sentences, test, watch progress.
import { $, badge, createCapture } from "./capture.js";

let pid = localStorage.getItem("silentspeak.profile") || "";
let profile = null;            // server view of the profile
let tab = "rec";               // rec | test | prog
let prompt = "", testPrompt = "";
let lastSaved = null;          // id of the last training recording, for undo
let session = { n: 0, cer: 0, wer: 0, right: 0 };
let poll = null;

const cap = createCapture({
  onClip,
  autoPurpose: () => (profile ? (tab === "test" ? "test" : tab === "rec" ? "train" : null) : null),
  onRecording: (p) => $("talk").classList.toggle("rec", !!p),
});

// ------------------------------------------------------------------ api

async function api(url, opts = {}) {
  const r = await fetch(url, { headers: { "Content-Type": "application/json" }, ...opts });
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(data.detail || "Request failed");
  return data;
}
const P = (path = "") => `api/profiles/${pid}${path}`;

// ------------------------------------------------------------------ profiles

async function loadProfiles() {
  const { profiles } = await api("api/profiles");
  const sel = $("profile");
  sel.replaceChildren();
  for (const p of profiles) {
    const o = document.createElement("option");
    o.value = p.id;
    o.textContent = `${p.name} (${p.lang === "he" ? "Hebrew" : "English"})`;
    sel.append(o);
  }
  if (!profiles.length) {
    $("new-form").classList.remove("hidden");
    $("new-name").focus();
    badge("Create a profile to start", "");
    return;
  }
  if (!profiles.some((p) => p.id === pid)) pid = profiles[0].id;
  sel.value = pid;
  await selectProfile(pid);
}

async function selectProfile(id) {
  pid = id;
  localStorage.setItem("silentspeak.profile", pid);
  session = { n: 0, cer: 0, wer: 0, right: 0 };
  $("test-session").textContent = "";
  $("test-result").classList.add("hidden");
  lastSaved = null;
  $("undo").disabled = true;
  $("rec-log").replaceChildren();
  await refresh();
  await nextPrompt();
  await nextTestPrompt();
  badge("Ready", "");
}

$("profile").onchange = (e) => selectProfile(e.target.value);
$("new-profile").onclick = () => { $("new-form").classList.toggle("hidden"); $("new-name").focus(); };
$("new-form").onsubmit = async (e) => {
  e.preventDefault();
  try {
    const p = await api("api/profiles", { method: "POST", body: JSON.stringify({ name: $("new-name").value, lang: $("new-lang").value }) });
    pid = p.id;
    $("new-form").classList.add("hidden");
    $("new-name").value = "";
    await loadProfiles();
  } catch (err) { badge(err.message, ""); }
};
$("delete-profile").onclick = async () => {
  if (!profile) return;
  if (!confirm(`Delete "${profile.name}" with all ${profile.train + profile.test} recordings and models? This cannot be undone.`)) return;
  try {
    await api(P(), { method: "DELETE" });
    pid = "";
    profile = null;
    await loadProfiles();
  } catch (err) { badge(err.message, ""); }
};

// ------------------------------------------------------------------ state

async function refresh() {
  profile = await api(P());
  render();
}

function render() {
  if (!profile) return;
  $("n-train").textContent = profile.train;
  $("n-min").textContent = profile.train_minutes;
  $("n-new").textContent = profile.new_since_training;
  const st = profile.status || {};
  const m = profile.model;
  if (st.state === "training") {
    $("train-status").textContent = `Training… epoch ${st.epoch || 0} of ${st.epochs || "?"}`;
    $("train-bar").style.width = st.epochs ? `${(100 * st.epoch) / st.epochs}%` : "3%";
    $("train-now").disabled = true;
    if (!poll) poll = setInterval(async () => {
      await refresh();
      if ((profile.status || {}).state !== "training") { clearInterval(poll); poll = null; renderProgress(); }
    }, 2000);
  } else {
    $("train-bar").style.width = "0";
    $("train-now").disabled = profile.train < 20;
    if (st.state === "failed") $("train-status").textContent = "Training failed; see the server log.";
    else if (!m) $("train-status").textContent = `The first model is trained after 20 recordings (${Math.max(0, 20 - profile.train)} to go).`;
    else $("train-status").textContent = `Model v${m.version} from ${m.n_train} recordings${describe(m)}. Retrains every 20 new recordings.`;
  }
  $("talk").disabled = false;
  if (tab === "prog") renderProgress();
}

function describe(m) {
  const t = m.test && m.test.n ? m.test : null;
  if (!t) return "";
  return ` · on new sentences: ${pct(t.sentence_acc)} right sentence, ${pct(1 - t.cer, true)} letters right`;
}
const pct = (v, clamp) => `${Math.round(100 * (clamp ? Math.max(0, v) : v))}%`;

// ------------------------------------------------------------------ prompts

async function nextPrompt(skip = "") {
  prompt = (await api(P(`/prompt?split=train&skip=${encodeURIComponent(skip)}`))).text;
  $("prompt").textContent = prompt;
}

async function nextTestPrompt(skip = "") {
  testPrompt = (await api(P(`/prompt?split=test&skip=${encodeURIComponent(skip)}`))).text;
  $("test-prompt").textContent = testMode() === "free" ? "Mouth anything you like" : testPrompt;
}

const testMode = () => document.querySelector('input[name="tmode"]:checked').value;
for (const r of document.querySelectorAll('input[name="tmode"]')) {
  r.onchange = () => {
    $("test-hint").textContent = testMode() === "free"
      ? "Free mode: nothing is saved. Shows what the model reads and the closest sentence it knows."
      : "These sentences are kept out of training, so this measures real reading. Results are saved and every new model is scored on them again.";
    $("test-skip").classList.toggle("hidden", testMode() === "free");
    nextTestPrompt();
  };
}

$("skip").onclick = () => nextPrompt(prompt);
$("test-skip").onclick = () => nextTestPrompt(testPrompt);
$("own").onclick = () => { $("own-text").classList.toggle("hidden"); $("own-text").focus(); };
$("own-text").addEventListener("keydown", (e) => { if (e.key === "Enter") $("own-text").blur(); });
$("own-text").addEventListener("input", () => { $("prompt").textContent = $("own-text").value || prompt; });

$("undo").onclick = async () => {
  if (!lastSaved) return;
  try {
    profile = await api(P(`/recordings/${lastSaved}`), { method: "DELETE" });
    render();
    const li = $("rec-log").firstElementChild;
    if (li) li.remove();
    lastSaved = null;
    $("undo").disabled = true;
    badge("Removed the last recording", "");
  } catch (err) { badge(err.message, ""); }
};

$("train-now").onclick = async () => {
  try {
    const out = await api(P("/train"), { method: "POST" });
    profile = out.profile;
    render();
  } catch (err) { badge(err.message, ""); }
};

// ------------------------------------------------------------------ clips

async function onClip(clip, purpose) {
  if (!profile) return badge("Create a profile first", "");
  badge("Saving…", "busy");
  try {
    if (purpose === "train") await saveTraining(clip);
    else if (testMode() === "free") await freeRead(clip);
    else await saveTest(clip);
  } catch (err) {
    badge(err.message, "");
  }
}

async function saveTraining(clip) {
  const own = $("own-text").value.trim();
  const text = own || prompt;
  const out = await api(P("/recordings"), { method: "POST", body: JSON.stringify({ ...clip, text, split: "train" }) });
  lastSaved = out.recording.id;
  $("undo").disabled = false;
  profile = out.profile;
  render();
  const li = document.createElement("li");
  li.dir = "auto";
  li.textContent = text;
  const meta = document.createElement("span");
  meta.className = "meta";
  meta.textContent = `${(out.recording.frames / 25).toFixed(1)} s`;
  li.append(meta);
  $("rec-log").prepend(li);
  if (own) { $("own-text").value = ""; $("own-text").classList.add("hidden"); }
  badge(`Saved #${profile.train} ✓`, "");
  await nextPrompt(text);
}

async function saveTest(clip) {
  const out = await api(P("/recordings"), { method: "POST", body: JSON.stringify({ ...clip, text: testPrompt, split: "test" }) });
  profile = out.profile;
  render();
  const r = out.result;
  if (!r || !r.ready) {
    showResult([["You said", testPrompt]], "Saved for testing. There is no model yet to read it: record 20 sentences first.");
  } else {
    session.n++; session.cer += r.cer; session.wer += r.wer; session.right += r.closest_right ? 1 : 0;
    const best = r.closest[0];
    showResult([
      ["You said", testPrompt],
      ["Free reading", r.text || "(nothing)", r.cer <= 0.25 ? "good" : "bad", `${pct(1 - r.cer, true)} letters right · ${pct(1 - r.wer, true)} words right`],
      ["Closest known sentence", best ? best.text : "–", r.closest_right ? "good" : "bad", best ? (r.closest_right ? "right" : "wrong") : ""],
      ...r.closest.slice(1).map((c, i) => [i ? "" : "Next closest", c.text, "", ""]),
    ]);
    $("test-session").textContent = `This session: ${session.n} test${session.n === 1 ? "" : "s"} · right sentence ${pct(session.right / session.n)} · letters right ${pct(1 - session.cer / session.n, true)} · words right ${pct(1 - session.wer / session.n, true)}`;
  }
  badge("Ready", "");
  await nextTestPrompt(testPrompt);
}

async function freeRead(clip) {
  const r = await api(P("/read"), { method: "POST", body: JSON.stringify(clip) });
  if (!r.ready) showResult([], "There is no model yet: record 20 sentences first.");
  else showResult([
    ["Free reading", r.text || "(nothing)"],
    ...r.closest.map((c, i) => [i ? "" : "Closest known sentences (best first)", c.text, i ? "" : "good", ""]),
  ]);
  badge("Ready", "");
}

function showResult(rows, note = "") {
  const box = $("test-result");
  box.replaceChildren();
  for (const [k, v, cls, meta] of rows) {
    if (k) { const d = document.createElement("div"); d.className = "k"; d.textContent = k; box.append(d); }
    const d = document.createElement("div");
    d.className = "v " + (cls || "");
    d.dir = "auto";
    d.textContent = v;
    if (meta) { const s = document.createElement("span"); s.className = "meta"; s.textContent = meta; d.append(s); }
    box.append(d);
  }
  if (note) { const d = document.createElement("div"); d.className = "k"; d.textContent = note; box.append(d); }
  box.classList.remove("hidden");
}

// ------------------------------------------------------------------ progress

const SERIES = [
  { cls: "s1", name: "Right sentence, new sentences", get: (m) => m.test && m.test.n ? m.test.sentence_acc : null },
  { cls: "s2", name: "Letters right, new sentences", get: (m) => m.test && m.test.n ? Math.max(0, 1 - m.test.cer) : null },
  { cls: "s3", name: "Right sentence, known sentences", get: (m) => m.dev && m.dev.n ? m.dev.sentence_acc : null },
];

async function renderProgress() {
  if (!profile) return;
  const ms = profile.metrics || [];
  $("prog-empty").classList.toggle("hidden", ms.length > 0);
  $("chart-wrap").classList.toggle("hidden", ms.length === 0);
  if (ms.length) drawChart(ms);
  renderTable(ms);
  const { recordings } = await api(P("/recordings?limit=200"));
  const ul = $("recs");
  ul.replaceChildren();
  for (const r of recordings) {
    const li = document.createElement("li");
    const t = document.createElement("span"); t.dir = "auto"; t.textContent = r.text;
    const meta = document.createElement("span"); meta.className = "meta";
    meta.textContent = `${r.split === "test" ? "test" : "train"} · ${new Date(r.created * 1000).toLocaleDateString()}` +
      (r.result ? ` · read: ${r.result.text}` : "");
    const del = document.createElement("button"); del.textContent = "Delete"; del.className = "mini";
    del.onclick = async () => { profile = await api(P(`/recordings/${r.id}`), { method: "DELETE" }); render(); renderProgress(); };
    li.append(t, meta, " ", del);
    ul.append(li);
  }
}

function renderTable(ms) {
  const t = $("versions");
  t.replaceChildren();
  if (!ms.length) return;
  const head = t.insertRow();
  for (const h of ["Model", "Recordings", "Minutes", "New: right sentence", "New: letters right", "New: tests", "Known: right sentence", "Known: letters right"]) {
    const th = document.createElement("th"); th.textContent = h; head.append(th);
  }
  for (const m of [...ms].reverse()) {
    const row = t.insertRow();
    const f = (v, clamp) => (v == null ? "–" : pct(v, clamp));
    const cells = [`v${m.version}`, m.n_train, m.train_minutes,
      f(m.test && m.test.n ? m.test.sentence_acc : null), f(m.test && m.test.n ? 1 - m.test.cer : null, true), (m.test && m.test.n) || 0,
      f(m.dev && m.dev.n ? m.dev.sentence_acc : null), f(m.dev && m.dev.n ? 1 - m.dev.cer : null, true)];
    for (const c of cells) row.insertCell().textContent = c;
  }
}

function drawChart(ms) {
  const svg = $("chart"), NS = "http://www.w3.org/2000/svg";
  const W = svg.clientWidth || 520, H = 220, L = 36, R = 92, T = 10, B = 26;
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg.replaceChildren();
  const xs = ms.map((m) => m.n_train);
  const x0 = Math.min(...xs), x1 = Math.max(...xs);
  const X = (v) => (x1 === x0 ? (L + W - R) / 2 : L + ((v - x0) / (x1 - x0)) * (W - L - R));
  const Y = (v) => T + (1 - v) * (H - T - B);
  const el = (tag, attrs, text) => {
    const e = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
    if (text != null) e.textContent = text;
    svg.append(e);
    return e;
  };
  for (const v of [0, 0.25, 0.5, 0.75, 1]) {
    el("line", { class: "grid", x1: L, x2: W - R, y1: Y(v), y2: Y(v) });
    el("text", { class: "axis", x: L - 6, y: Y(v) + 4, "text-anchor": "end" }, `${v * 100}%`);
  }
  for (const v of [...new Set(xs)]) el("text", { class: "axis", x: X(v), y: H - 8, "text-anchor": "middle" }, v);
  const legend = $("legend");
  legend.replaceChildren();
  const ends = [];
  for (const s of SERIES) {
    const pts = ms.map((m) => [m.n_train, s.get(m)]).filter(([, v]) => v != null);
    if (!pts.length) continue;
    const g = document.createElementNS(NS, "g"); g.setAttribute("class", s.cls); svg.append(g);
    const path = document.createElementNS(NS, "path");
    path.setAttribute("class", "line");
    path.setAttribute("d", pts.map(([x, y], i) => `${i ? "L" : "M"}${X(x)},${Y(y)}`).join(""));
    g.append(path);
    for (const [x, y] of pts) {
      const c = document.createElementNS(NS, "circle");
      c.setAttribute("class", "dot"); c.setAttribute("cx", X(x)); c.setAttribute("cy", Y(y)); c.setAttribute("r", 4);
      g.append(c);
    }
    const [lx, ly] = pts[pts.length - 1];
    ends.push({ y: Y(ly), text: pct(ly), x: X(lx) });
    const item = document.createElement("span"); item.className = s.cls;
    const key = document.createElement("i"); item.append(key, s.name);
    legend.append(item);
  }
  // Direct end labels, nudged apart so they never overlap.
  ends.sort((a, b) => a.y - b.y);
  for (let i = 1; i < ends.length; i++) if (ends[i].y - ends[i - 1].y < 13) ends[i].y = ends[i - 1].y + 13;
  for (const e of ends) el("text", { class: "end", x: e.x + 8, y: e.y + 4 }, e.text);
  // Hover: a hairline snaps to the nearest model; the tooltip lists every series.
  const hair = el("line", { class: "hair", y1: T, y2: H - B, x1: -10, x2: -10 });
  const hit = el("rect", { x: L, y: T, width: W - L - R, height: H - T - B, fill: "transparent" });
  const tip = $("tip");
  hit.onpointermove = (e) => {
    const box = svg.getBoundingClientRect();
    const px = ((e.clientX - box.left) / box.width) * W;
    let m = ms[0];
    for (const c of ms) if (Math.abs(X(c.n_train) - px) < Math.abs(X(m.n_train) - px)) m = c;
    hair.setAttribute("x1", X(m.n_train)); hair.setAttribute("x2", X(m.n_train));
    tip.replaceChildren();
    const h = document.createElement("div"); h.className = "row";
    const hs = document.createElement("span"); hs.textContent = `Model v${m.version} · ${m.n_train} recordings`; h.append(hs);
    tip.append(h);
    for (const s of SERIES) {
      const v = s.get(m);
      if (v == null) continue;
      const row = document.createElement("div"); row.className = `row ${s.cls}`;
      const key = document.createElement("i");
      const b = document.createElement("b"); b.textContent = pct(v);
      const n = document.createElement("span"); n.textContent = s.name;
      row.append(key, b, n);
      tip.append(row);
    }
    tip.classList.remove("hidden");
    const left = (X(m.n_train) / W) * box.width;
    tip.style.left = Math.min(left + 12, box.width - tip.offsetWidth) + "px";
    tip.style.top = "8px";
  };
  hit.onpointerleave = () => { tip.classList.add("hidden"); hair.setAttribute("x1", -10); hair.setAttribute("x2", -10); };
}

// ------------------------------------------------------------------ controls

function setTab(t) {
  tab = t;
  for (const [id, name] of [["rec", "rec"], ["test", "test"], ["prog", "prog"]]) {
    $(`tab-${id}`).classList.toggle("active", t === name);
    $(`pane-${id}`).classList.toggle("hidden", t !== name);
  }
  $("talk").firstChild.textContent = t === "test" ? "Hold to test " : "Hold to record ";
  if (t === "prog") renderProgress();
}
$("tab-rec").onclick = () => setTab("rec");
$("tab-test").onclick = () => setTab("test");
$("tab-prog").onclick = () => setTab("prog");

const purpose = () => (tab === "test" ? "test" : "train");
const talk = $("talk");
talk.addEventListener("pointerdown", (e) => { e.preventDefault(); if (tab !== "prog" && profile) cap.start(purpose()); });
talk.addEventListener("pointerup", () => cap.stop());
talk.addEventListener("pointerleave", () => cap.recording && cap.stop());
const typing = () => {
  const a = document.activeElement;
  return !!a && (a.tagName === "SELECT" || (a.tagName === "INPUT" && !["radio", "checkbox"].includes(a.type)));
};
addEventListener("keydown", (e) => {
  if (e.code !== "Space" || e.repeat || typing() || tab === "prog" || !profile) return;
  e.preventDefault();
  cap.start(purpose());
});
addEventListener("keyup", (e) => {
  if (e.code !== "Space" || typing()) return;
  e.preventDefault();
  cap.stop();
});

(async () => {
  if (!(await cap.ready)) return;
  try { await loadProfiles(); } catch { badge("Server not reachable: is silentspeak.server running?", ""); }
})();
