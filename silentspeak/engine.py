"""Lip-reading engine: mouth crop -> Auto-AVSR visual model -> text or features.

The visual model is Auto-AVSR (Ma et al., ICASSP 2023), trained on English
(LRS3 and more, 19.1% WER on LRS3 test). Its weights are fetched once from the
authors' Hugging Face space on first use.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
AVSR_DIR = ROOT / "third_party" / "auto_avsr"
ASSETS = AVSR_DIR / "assets"
sys.path.insert(0, str(AVSR_DIR))

from espnet.asr.asr_utils import add_results_to_json  # noqa: E402
from espnet.nets.batch_beam_search import BatchBeamSearch  # noqa: E402
from espnet.nets.pytorch_backend.e2e_asr_transformer import E2E  # noqa: E402
from espnet.nets.scorers.length_bonus import LengthBonus  # noqa: E402

FPS = 25  # the model was trained on 25 fps video
MODEL_REPO = "mpc001/auto_avsr"
MODEL_FILE = "benchmarks/LRS3/models/LRS3_V_WER19.1/model.pth"
MIN_FRAMES = 8
MAX_FRAMES = FPS * 20  # 20 seconds per utterance at most


def model_path() -> Path:
    """Return the local weights file, downloading it (about 1 GB) the first time."""
    local = os.environ.get("SILENTSPEAK_MODEL")
    if local:
        return Path(local)
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(MODEL_REPO, MODEL_FILE, repo_type="space"))


# ---------------------------------------------------------------- preprocessing
#
# The model expects 96x96 grey mouth crops from faces aligned to a mean face,
# using four points: right eye, left eye, nose, mouth centre (in that order,
# "right" being the speaker's right). This mirrors the authors' VideoProcess,
# without its dependency on the removed mediapipe.solutions API.

_REF = np.load(ASSETS / "20words_mean_face.npy")
STABLE_REF = np.vstack([
    _REF[36:42].mean(0),  # right eye
    _REF[42:48].mean(0),  # left eye
    _REF[31:36].mean(0),  # nose (base)
    _REF[48:68].mean(0),  # mouth
]).astype(np.float32)
MOUTH_REF = STABLE_REF[3]


def _fill_missing(points: list) -> list[np.ndarray] | None:
    idx = [i for i, p in enumerate(points) if p is not None]
    if not idx:
        return None
    out = list(points)
    for a, b in zip(idx, idx[1:]):
        for k in range(a + 1, b):
            t = (k - a) / (b - a)
            out[k] = out[a] + t * (out[b] - out[a])
    for k in range(idx[0]):
        out[k] = out[idx[0]]
    for k in range(idx[-1] + 1, len(out)):
        out[k] = out[idx[-1]]
    return [np.asarray(p, dtype=np.float32) for p in out]


def mouth_crops(frames: list[np.ndarray], points: list, smooth: int = 12) -> np.ndarray:
    """frames: RGB uint8 HxWx3; points: per frame a 4x2 array or None -> (T, 96, 96) uint8."""
    if len(frames) != len(points):
        raise ValueError("frames and points differ in length")
    pts = _fill_missing(points)
    if pts is None:
        raise ValueError("no face found")
    half = smooth // 2
    crops = []
    for i, frame in enumerate(frames):
        m = min(half, i, len(pts) - 1 - i)
        sm = np.mean(pts[i - m:i + m + 1], axis=0)
        sm += pts[i].mean(0) - sm.mean(0)
        tf, _ = cv2.estimateAffinePartial2D(sm, STABLE_REF, method=cv2.LMEDS)
        if tf is None:
            raise ValueError("could not align the face")
        grey = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        warped = cv2.warpAffine(grey, tf, (256, 256), flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        mouth = tf[:, :2] @ sm[3] + tf[:, 2]
        cx, cy = int(round(mouth[0])), int(round(mouth[1]))
        y0, x0 = np.clip(cy - 48, 0, 256 - 96), np.clip(cx - 48, 0, 256 - 96)
        crops.append(warped[y0:y0 + 96, x0:x0 + 96])
    return np.stack(crops)


def to_tensor(crops: np.ndarray) -> torch.Tensor:
    """(T, 96, 96) uint8 -> (1, T, 88, 88) normalised, as in training."""
    x = torch.from_numpy(crops).float().div(255.0)[:, 4:92, 4:92]
    x = (x - 0.421) / 0.165
    return x.unsqueeze(0)


# ---------------------------------------------------------------------- model

def network(outputs: int) -> E2E:
    """The authors' network, not trained yet."""
    conf = json.loads((ASSETS / "model.json").read_text())
    return E2E(outputs, argparse.Namespace(**(conf if isinstance(conf, dict) else conf[2])))


class LipReader:
    def __init__(self, device: str = "cpu", beam_size: int = 20, threads: int | None = None):
        if threads:
            torch.set_num_threads(threads)
        units = (ASSETS / "unigram5000_units.txt").read_text().splitlines()
        self.tokens = ["<blank>"] + [u.split()[0] for u in units] + ["<eos>"]
        self.device = device
        self.model = network(len(self.tokens))
        state = torch.load(model_path(), map_location="cpu", weights_only=True)
        self.model.load_state_dict(state)
        self.model.to(device).eval()
        self.beam_size = beam_size
        self._beam = self._make_beam(beam_size)
        self._lock = threading.Lock()  # one inference at a time

    def _make_beam(self, beam_size: int, ctc_weight: float = 0.1) -> BatchBeamSearch:
        scorers = self.model.scorers()
        scorers["length_bonus"] = LengthBonus(len(self.tokens))
        eos = len(self.tokens) - 1
        bs = BatchBeamSearch(
            beam_size=beam_size, vocab_size=len(self.tokens),
            weights={"decoder": 1.0 - ctc_weight, "ctc": ctc_weight, "length_bonus": 0.0},
            scorers=scorers, sos=eos, eos=eos, token_list=self.tokens, pre_beam_score_key="decoder",
        )
        return bs.to(self.device).eval()

    @torch.no_grad()
    def encode(self, crops: np.ndarray) -> torch.Tensor:
        """(T, 96, 96) -> encoder states (T, 768)."""
        if not MIN_FRAMES <= len(crops) <= MAX_FRAMES:
            raise ValueError("clip length out of range")
        with self._lock:
            return self.model.encode(to_tensor(crops).to(self.device))

    @torch.no_grad()
    def transcribe(self, crops: np.ndarray, nbest: int = 1) -> list[str]:
        enc = self.encode(crops)
        with self._lock:
            hyps = self._beam(enc)
        out = []
        for h in hyps[:nbest]:
            text = add_results_to_json([h.asdict()], self.tokens)
            out.append(text.replace("▁", " ").replace("<eos>", "").strip())
        return out

    def features(self, crops: np.ndarray) -> np.ndarray:
        """Per-frame visual features for matching enrolled phrases (any language)."""
        f = self.encode(crops).cpu().numpy().astype(np.float32)
        f -= f.mean(0, keepdims=True)  # remove per-clip offset (lighting, speaker)
        f /= np.linalg.norm(f, axis=1, keepdims=True) + 1e-6
        return f
