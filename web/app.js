// Silent Speak, reading page: English sentences and the personal phrase book.
import { $, badge, createCapture } from "./capture.js";

let mode = "en";               // "en" | "ph"
let phrases = [];

const cap = createCapture({
  onClip: (clip, purpose) => (purpose === "enroll" ? enroll(clip) : read(clip, purpose === "match")),
  autoPurpose: () => (mode === "ph" ? "match" : "read"),
  onRecording: (purpose) => {
    $("talk").classList.toggle("rec", !!purpose);
    $("enroll-btn").classList.toggle("rec", purpose === "enroll");
    $("enroll-btn").textContent = purpose === "enroll" ? "Stop" : "Record a sample";
  },
});

async function init() {
  if (!(await cap.ready)) return;
  await refreshStatus();
  $("talk").disabled = false;
  $("enroll-btn").disabled = false;
}

async function refreshStatus() {
  try {
    const r = await fetch("api/status");
    if (!r.ok) throw new Error();
    phrases = (await r.json()).phrases;
    renderPhrases();
  } catch {
    badge("Server not reachable: is silentspeak.server running?", "");
  }
}

async function post(url, body) {
  badge("Thinking…", "busy");
  const r = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(data.detail || "Request failed");
  return data;
}

async function read(clip, matchPhrases) {
  try {
    const out = await post("api/read", { ...clip, nbest: 3, phrases: matchPhrases });
    addResult(out, matchPhrases);
    badge(`Ready · ${(out.ms / 1000).toFixed(1)} s`, "");
  } catch (e) {
    addLine(e.message, "err");
    badge("Ready", "");
  }
}

async function enroll(clip) {
  const label = $("label").value.trim();
  if (!label) return badge("Type the phrase first", "");
  try {
    const out = await post("api/phrases", { ...clip, label });
    phrases = out.phrases;
    renderPhrases();
    badge(`Saved sample ${out.samples} of “${out.label}”`, "");
  } catch (e) {
    addLine(e.message, "err");
    badge("Ready", "");
  }
}

// ------------------------------------------------------------------ output

function addResult(out, matchPhrases) {
  const li = document.createElement("li");
  const main = document.createElement("div");
  main.className = "main";
  main.dir = "auto";
  const best = out.phrases && out.phrases[0];
  if (matchPhrases && best) {
    // A clear winner has a gap to the runner-up; with one phrase there is no gap to judge.
    const clear = best.margin === undefined ? best.distance < 0.25 : best.margin >= 0.015;
    main.textContent = best.label;
    main.classList.add(clear ? "match" : "weak");
    const alt = document.createElement("div");
    alt.className = "alt";
    alt.dir = "auto";
    alt.textContent = (clear ? "" : "Unsure. ") + out.phrases.map((p) => `${p.label} (${p.distance.toFixed(3)})`).join(" · ");
    li.append(main, alt);
  } else {
    main.textContent = out.text[0] || "(nothing recognised)";
    li.append(main);
  }
  out.text = out.text.filter(Boolean);
  if (out.text.length > 1 || (matchPhrases && best)) {
    const alt = document.createElement("div");
    alt.className = "alt";
    alt.textContent = (matchPhrases ? "English model heard: " : "Also: ") + out.text.slice(matchPhrases ? 0 : 1).join(" · ");
    li.append(alt);
  }
  $("log").prepend(li);
}

function addLine(text, cls) {
  const li = document.createElement("li");
  li.className = cls;
  li.textContent = text;
  $("log").prepend(li);
}

function renderPhrases() {
  const ul = $("phrases");
  ul.replaceChildren();
  for (const p of phrases) {
    const li = document.createElement("li");
    const name = document.createElement("span"); name.className = "name"; name.dir = "auto"; name.textContent = p.label;
    const count = document.createElement("span"); count.className = "count"; count.textContent = `${p.samples} sample${p.samples === 1 ? "" : "s"}`;
    const use = document.createElement("button"); use.textContent = "Add sample"; use.onclick = () => { $("label").value = p.label; cap.start("enroll"); };
    const del = document.createElement("button"); del.textContent = "Delete";
    del.onclick = async () => {
      const r = await fetch("api/phrases/" + encodeURIComponent(p.label), { method: "DELETE" });
      if (r.ok) { phrases = (await r.json()).phrases; renderPhrases(); }
    };
    li.append(name, count, use, del);
    ul.append(li);
  }
}

// ------------------------------------------------------------------ controls

const purpose = () => (mode === "ph" ? "match" : "read");
const talk = $("talk");
talk.addEventListener("pointerdown", (e) => { e.preventDefault(); cap.start(purpose()); });
talk.addEventListener("pointerup", () => cap.stop());
talk.addEventListener("pointerleave", () => { if (cap.recording && cap.recording !== "enroll") cap.stop(); });

const typing = () => document.activeElement && document.activeElement.tagName === "INPUT" && document.activeElement.type === "text";
addEventListener("keydown", (e) => {
  if (e.code !== "Space" || e.repeat || typing()) return;
  e.preventDefault();
  cap.start(purpose());
});
addEventListener("keyup", (e) => {
  if (e.code !== "Space" || typing()) return;
  e.preventDefault();
  if (cap.recording && cap.recording !== "enroll") cap.stop();
});

$("enroll-btn").addEventListener("click", () => {
  if (cap.recording === "enroll") return cap.stop();
  if (!$("label").value.trim()) { $("label").focus(); return badge("Type the phrase first", ""); }
  $("label").blur();
  cap.start("enroll");
});

function setMode(m) {
  mode = m;
  $("tab-en").classList.toggle("active", m === "en");
  $("tab-ph").classList.toggle("active", m === "ph");
  $("tab-en").setAttribute("aria-selected", m === "en");
  $("tab-ph").setAttribute("aria-selected", m === "ph");
  $("pane-en").classList.toggle("hidden", m !== "en");
  $("pane-ph").classList.toggle("hidden", m !== "ph");
}
$("tab-en").onclick = () => setMode("en");
$("tab-ph").onclick = () => setMode("ph");

$("copy").onclick = () => {
  const lines = [...$("log").querySelectorAll("li .main")].reverse().map((d) => d.textContent);
  navigator.clipboard.writeText(lines.join("\n"));
};
$("clear").onclick = () => $("log").replaceChildren();

init();
