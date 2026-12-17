// Face tracking off the main thread, so a slow tracker never drops camera frames.
import { FaceLandmarker, FilesetResolver } from "./vendor/vision_bundle.mjs";

let landmarker = null;

async function init() {
  const files = await FilesetResolver.forVisionTasks(new URL("vendor/wasm", self.location.href).href, true);
  const opts = (delegate) => ({
    baseOptions: { modelAssetPath: new URL("vendor/face_landmarker.task", self.location.href).href, delegate },
    runningMode: "VIDEO", numFaces: 1,
  });
  try {
    landmarker = await FaceLandmarker.createFromOptions(files, opts("GPU"));
  } catch {
    landmarker = await FaceLandmarker.createFromOptions(files, opts("CPU"));
  }
}

self.onmessage = async (e) => {
  const msg = e.data;
  if (msg.type === "init") {
    try {
      await init();
      self.postMessage({ type: "ready" });
    } catch (err) {
      self.postMessage({ type: "failed", error: String(err) });
    }
    return;
  }
  const { id, bitmap, t } = msg;
  let mesh = null;
  try {
    const res = landmarker.detectForVideo(bitmap, t);
    const face = res.faceLandmarks && res.faceLandmarks[0];
    if (face) {
      mesh = new Float32Array(face.length * 2);
      face.forEach((p, i) => { mesh[2 * i] = p.x * bitmap.width; mesh[2 * i + 1] = p.y * bitmap.height; });
    }
  } finally {
    bitmap.close();
  }
  self.postMessage({ type: "result", id, mesh }, mesh ? [mesh.buffer] : []);
};
