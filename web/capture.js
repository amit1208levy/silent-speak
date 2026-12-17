// Shared camera capture: face tracking in a worker, 25 fps clips, auto start/stop.
// Used by the reading page (app.js) and the training page (train.js).
//
//   const cap = createCapture({ onClip, autoPurpose, onRecording });
//   cap.start("read")  /  cap.stop()   -> onClip({frames, points}, purpose)

// MediaPipe face-mesh indices for the four alignment points. Keep in step with
// silentspeak/landmarks.py. "Right" is the speaker's right (image left).
const FACE_POINTS = [
  [33, 133, 159, 145],               // right eye
  [362, 263, 386, 374],              // left eye
  [2, 98, 327, 97, 326],             // nose base
  [0, 17, 61, 291, 13, 14, 78, 308], // mouth
];
const LIPS = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185, 61];
const FPS = 25, CROP = 256;
const MIN_MS = 600, MAX_MS = 15000, PREROLL_MS = 500, TAIL_MS = 800;
const PREROLL_FRAMES = 20;

export const $ = (id) => document.getElementById(id);

export function badge(text, cls) {
  const b = $("badge");
  b.textContent = text;
  b.className = "badge " + (cls || "");
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const round1 = (v) => Math.round(v * 10) / 10;

export function createCapture({ onClip, autoPurpose = () => null, onRecording = () => {} }) {
  const video = $("video"), overlay = $("overlay"), octx = overlay.getContext("2d");
  const mouthCv = $("mouth"), mctx = mouthCv.getContext("2d");
  const cropCv = document.createElement("canvas"); cropCv.width = cropCv.height = CROP;
  const cctx = cropCv.getContext("2d");
  const autoBox = $("auto");

  const tracker = new Worker("tracker.js", { type: "module" });
  let trackerReady = false, trackerBusy = false, nextId = 0;
  const pending = new Map();     // detection id -> captured frame waiting for its points
  let box = null;                // crop square {x0, y0, side}; moves only when the head does
  let faceSeenAt = 0;
  let rec = null;                // {purpose, auto, box, frames, started}
  let preroll = [];              // recent frames for auto mode
  let busy = false;
  let motion = 0, lastShape = null, quietSince = 0, loudFrames = 0;
  const autoOn = () => !!(autoBox && autoBox.checked && autoPurpose());
  if (autoBox) autoBox.onchange = () => { preroll = []; loudFrames = 0; };

  async function init() {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 30 }, facingMode: "user" },
        audio: false,
      });
      video.srcObject = stream;
      await video.play();
    } catch {
      badge("Camera blocked: allow camera access and reload", "");
      return false;
    }
    badge("Loading face tracker…", "busy");
    const ok = await new Promise((resolve) => {
      tracker.onmessage = (e) => { if (e.data.error) console.error("tracker:", e.data.error); resolve(e.data.type === "ready"); };
      tracker.onerror = () => resolve(false);
      tracker.postMessage({ type: "init" });
    });
    if (!ok) { badge("Face tracker failed to load", ""); return false; }
    tracker.onmessage = onTracked;
    trackerReady = true;
    badge("Ready", "");
    loop();
    return true;
  }

  // ------------------------------------------------------------------ frame loop

  function loop() {
    const next = () => (video.requestVideoFrameCallback ? video.requestVideoFrameCallback(step) : requestAnimationFrame(step));
    const step = () => { onFrame(performance.now()); next(); };
    next();
  }

  // Every camera frame is captured; face points come from the worker when it is free.
  // Frames it skipped are sent without points and the server interpolates them.
  function onFrame(t) {
    if (!trackerReady || video.readyState < 2) return;
    const capturing = rec || autoOn();
    const frame = capturing ? captureFrame(t) : { t, box: box || fullBox() };
    if (rec) {
      rec.frames.push(frame);
      if (t - rec.started > MAX_MS) stopRec();
    } else if (capturing) {
      preroll.push(frame);
      if (preroll.length > PREROLL_FRAMES) preroll.shift();
    }
    if (!trackerBusy) {
      trackerBusy = true;
      const id = nextId++;
      pending.set(id, frame);
      createImageBitmap(video)
        .then((bitmap) => tracker.postMessage({ id, bitmap, t }, [bitmap]))
        .catch(() => { pending.delete(id); trackerBusy = false; });
    }
    if (autoOn() && !busy) autoSegment(t, performance.now() - faceSeenAt < 400);
  }

  function onTracked(e) {
    const { id, mesh } = e.data;
    const frame = pending.get(id);
    pending.delete(id);
    trackerBusy = false;
    const w = video.videoWidth, h = video.videoHeight;
    if (overlay.width !== w) { overlay.width = w; overlay.height = h; }
    octx.clearRect(0, 0, w, h);
    if (!mesh) { lastShape = null; return; }
    const xy = [];
    for (let i = 0; i < mesh.length; i += 2) xy.push([mesh[i], mesh[i + 1]]);
    const pts = FACE_POINTS.map((idx) => mean(idx.map((i) => xy[i])));
    if (frame && frame.jpeg) {
      const s = CROP / frame.box.side;
      frame.pts = pts.map(([x, y]) => [round1((x - frame.box.x0) * s), round1((y - frame.box.y0) * s)]);
    }
    faceSeenAt = performance.now();
    updateBox(xy);
    drawLips(xy);
    drawMouthPreview(pts);
    updateMotion(xy);
  }

  function mean(list) {
    let x = 0, y = 0;
    for (const p of list) { x += p[0]; y += p[1]; }
    return [x / list.length, y / list.length];
  }

  function fullBox() {
    const side = Math.min(video.videoWidth, video.videoHeight);
    return { x0: (video.videoWidth - side) / 2, y0: (video.videoHeight - side) / 2, side };
  }

  // A square of 1.5x the face. It is kept still unless the head moves or turns
  // noticeably, so points interpolated between tracked frames stay valid.
  function updateBox(xy) {
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    for (const [x, y] of xy) { minX = Math.min(minX, x); maxX = Math.max(maxX, x); minY = Math.min(minY, y); maxY = Math.max(maxY, y); }
    const side = 1.5 * Math.max(maxX - minX, maxY - minY);
    const cx = (minX + maxX) / 2, cy = (minY + maxY) / 2;
    const moved = !box || Math.abs(cx - (box.x0 + box.side / 2)) > 0.12 * box.side ||
      Math.abs(cy - (box.y0 + box.side / 2)) > 0.12 * box.side || Math.abs(side / box.side - 1) > 0.15;
    if (moved && !rec) box = { x0: cx - side / 2, y0: cy - side / 2, side };
  }

  function captureFrame(t) {
    const b = rec ? rec.box : box || fullBox();
    cctx.fillStyle = "#000"; cctx.fillRect(0, 0, CROP, CROP);
    cctx.drawImage(video, b.x0, b.y0, b.side, b.side, 0, 0, CROP, CROP);
    return { t, box: b, jpeg: cropCv.toDataURL("image/jpeg", 0.9), pts: null };
  }

  function drawLips(xy) {
    octx.strokeStyle = rec ? "#ff5470" : "#3ecf8e";
    octx.lineWidth = 2;
    octx.beginPath();
    LIPS.forEach((i, k) => (k ? octx.lineTo(...xy[i]) : octx.moveTo(...xy[i])));
    octx.stroke();
  }

  function drawMouthPreview(pts) {
    const eye = Math.hypot(pts[0][0] - pts[1][0], pts[0][1] - pts[1][1]);
    const size = eye * 1.4, [mx, my] = pts[3];
    mctx.filter = "grayscale(1)";
    mctx.drawImage(video, mx - size / 2, my - size / 2, size, size, 0, 0, 96, 96);
  }

  function updateMotion(xy) {
    const d = (a, b) => Math.hypot(xy[a][0] - xy[b][0], xy[a][1] - xy[b][1]);
    const eye = d(33, 263) || 1;
    const shape = [d(13, 14) / eye, d(61, 291) / eye, d(0, 17) / eye];
    if (lastShape) {
      const delta = Math.abs(shape[0] - lastShape[0]) + 0.5 * Math.abs(shape[1] - lastShape[1]) + Math.abs(shape[2] - lastShape[2]);
      motion = 0.6 * motion + 0.4 * delta;
    }
    lastShape = shape;
    $("motion").style.width = Math.min(100, motion * 1000) + "%";
  }

  // ------------------------------------------------------------------ recording

  function autoSegment(t, face) {
    const moving = face && motion > 0.012;
    if (!rec) {
      loudFrames = moving ? loudFrames + 1 : 0;
      if (loudFrames >= 3) startRec(autoPurpose(), true);
    } else if (rec.auto) {
      if (moving) quietSince = 0;
      else if (!quietSince) quietSince = t;
      else if (t - quietSince > TAIL_MS) stopRec();
    }
  }

  function startRec(purpose, auto = false) {
    if (rec || busy || !trackerReady) return;
    const b = box || fullBox();
    const keep = preroll.filter((f) => performance.now() - f.t < PREROLL_MS && f.box === b);
    rec = { purpose, auto, box: b, frames: auto ? keep : [], started: performance.now() };
    preroll = [];
    quietSince = 0;
    onRecording(purpose);
    badge(purpose === "read" || purpose === "match" ? "Reading your lips…" : "Recording…", "rec");
  }

  async function stopRec() {
    if (!rec) return;
    const r = rec; rec = null;
    // Let the tracker finish the frame it is on, so its points are in the clip.
    for (let i = 0; i < 20 && [...pending.values()].some((f) => r.frames.includes(f)); i++) await sleep(25);
    onRecording(null);
    const frames = r.frames;
    const ms = frames.length ? frames[frames.length - 1].t - frames[0].t : 0;
    if (ms < MIN_MS) return badge("Too short: hold longer", "");
    if (!frames.some((f) => f.pts)) return badge("No face found: face the camera", "");
    busy = true;
    try {
      await onClip(resample(frames), r.purpose);
    } finally {
      busy = false;
      loudFrames = 0;
    }
  }

  // The model expects exactly 25 fps: pick the nearest captured frame for each 40 ms step.
  function resample(frames) {
    const t0 = frames[0].t, n = Math.floor((frames[frames.length - 1].t - t0) / (1000 / FPS)) + 1;
    const out = { frames: [], points: [] };
    let k = 0;
    for (let i = 0; i < n; i++) {
      const target = t0 + (i * 1000) / FPS;
      while (k + 1 < frames.length && Math.abs(frames[k + 1].t - target) <= Math.abs(frames[k].t - target)) k++;
      out.frames.push(frames[k].jpeg);
      out.points.push(frames[k].pts);
    }
    return out;
  }


  const ready = init();
  return {
    ready,
    start: (purpose) => startRec(purpose),
    stop: () => stopRec(),
    get recording() { return rec && rec.purpose; },
  };
}
