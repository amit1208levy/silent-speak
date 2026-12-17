"""Face points for video files (the browser finds them itself, with the same indices).

Uses MediaPipe's Face Landmarker (478 points) and reduces it to the four points
the lip-reading model aligns on. Keep FACE_POINTS in step with web/app.js.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TASK = ROOT / "web" / "vendor" / "face_landmarker.task"

# MediaPipe face-mesh indices; "right" is the speaker's right (image left).
FACE_POINTS = [
    [33, 133, 159, 145],               # right eye
    [362, 263, 386, 374],              # left eye
    [2, 98, 327, 97, 326],             # nose base
    [0, 17, 61, 291, 13, 14, 78, 308],  # mouth
]


def four_points(mesh_xy: np.ndarray) -> np.ndarray:
    """(478, 2) pixel coordinates -> (4, 2)."""
    return np.stack([mesh_xy[idx].mean(0) for idx in FACE_POINTS]).astype(np.float32)


def read_video(path: str, fps: int = 25) -> list[np.ndarray]:
    """Read a video as RGB frames resampled to `fps`."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError("cannot open video")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or fps
    frames = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    if abs(src_fps - fps) > 0.5 and frames:
        n = int(round(len(frames) * fps / src_fps))
        idx = np.linspace(0, len(frames) - 1, max(n, 1)).round().astype(int)
        frames = [frames[i] for i in idx]
    return frames


class FacePoints:
    def __init__(self):
        from mediapipe.tasks.python import BaseOptions
        from mediapipe.tasks.python.vision import FaceLandmarker, FaceLandmarkerOptions, RunningMode

        opts = FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(TASK)),
            running_mode=RunningMode.VIDEO, num_faces=1,
        )
        self._lm = FaceLandmarker.create_from_options(opts)
        self._t = 0

    def __call__(self, frames: list[np.ndarray], fps: int = 25) -> list[np.ndarray | None]:
        import mediapipe as mp

        out = []
        for f in frames:
            self._t += int(1000 / fps)
            res = self._lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(f)), self._t)
            if not res.face_landmarks:
                out.append(None)
                continue
            h, w = f.shape[:2]
            xy = np.array([[p.x * w, p.y * h] for p in res.face_landmarks[0]], dtype=np.float32)
            out.append(four_points(xy))
        return out

    def close(self):
        self._lm.close()
