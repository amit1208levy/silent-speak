"""Local web server: the page captures the camera, this reads the lips.

Run:  python -m silentspeak.server   then open http://127.0.0.1:8790

Nothing leaves the machine: frames go from the browser to this process only.
The server listens on 127.0.0.1, refuses other Host headers (DNS rebinding),
sends no CORS headers (other sites cannot call it) and caps request sizes.
"""

from __future__ import annotations

import argparse
import base64
import logging
import os
import time
from pathlib import Path

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from .coach import Coach, is_test_sentence
from .engine import FPS, MAX_FRAMES, MIN_FRAMES, LipReader, mouth_crops
from .phrasebook import PhraseBook, clean_label
from .store import Profiles, Vault, load_key
from .textnorm import normalize

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "web"
DATA = Path(os.environ.get("SILENTSPEAK_DATA", ROOT / "data"))
MAX_BODY = 40 * 1024 * 1024
MAX_SIDE = 1024

log = logging.getLogger("silentspeak")


class Clip(BaseModel):
    """A clip at 25 fps: JPEG frames (base64) and four face points per frame."""

    frames: list[str] = Field(min_length=MIN_FRAMES, max_length=MAX_FRAMES)
    points: list[list[list[float]] | None]

    @field_validator("points")
    @classmethod
    def _points(cls, v):
        for p in v:
            if p is not None and (len(p) != 4 or any(len(xy) != 2 for xy in p)):
                raise ValueError("each frame needs four x,y points or null")
        return v


class ReadRequest(Clip):
    nbest: int = Field(default=3, ge=1, le=5)
    phrases: bool = False  # also match the personal phrase book
    language: str = Field(default="en", pattern="^(en|he)$")  # he: the person's deep model


class EnrollRequest(Clip):
    label: str


class RecordRequest(Clip):
    text: str = Field(max_length=200)
    split: str = Field(pattern="^(train|test)$")


class NewProfile(BaseModel):
    name: str = Field(min_length=1, max_length=40)
    lang: str = Field(pattern="^(he|en)$")


def decode_clip(clip: Clip) -> np.ndarray:
    if len(clip.frames) != len(clip.points):
        raise ValueError("frames and points differ in length")
    frames = []
    for f in clip.frames:
        if f.startswith("data:"):
            f = f.split(",", 1)[1]
        buf = np.frombuffer(base64.b64decode(f, validate=True), dtype=np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if img is None or max(img.shape[:2]) > MAX_SIDE:
            raise ValueError("bad frame")
        frames.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    points = [None if p is None else np.asarray(p, dtype=np.float32) for p in clip.points]
    # Frames without points are normal: the tracker skips frames when it is busy
    # and the gaps are interpolated. Only a clip with almost no face is refused.
    if sum(p is not None for p in points) < max(2, 0.05 * len(points)):
        raise ValueError("face not visible")
    return mouth_crops(frames, points)


def create_app(reader: LipReader, book: PhraseBook, profiles: Profiles, port: int, hebrew=None) -> FastAPI:
    """hebrew: the person's DeepReader, when there is one."""
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    allowed_hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}

    @app.middleware("http")
    async def guard(request: Request, call_next):
        if request.headers.get("host") not in allowed_hosts:
            return JSONResponse({"error": "forbidden"}, status_code=403)
        if int(request.headers.get("content-length") or 0) > MAX_BODY:
            return JSONResponse({"error": "request too large"}, status_code=413)
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'self' 'wasm-unsafe-eval'; "
            "img-src 'self' data: blob:; media-src 'self' blob:; style-src 'self'; "
            "connect-src 'self'; worker-src 'self' blob:; frame-ancestors 'none'"
        )
        return response

    @app.exception_handler(RequestValidationError)
    async def invalid(request: Request, exc: RequestValidationError):
        log.info("rejected request: %d validation errors", len(exc.errors()))
        return JSONResponse({"detail": "Invalid request."}, status_code=400)

    CLIP_ERROR = "Could not read this clip: keep your face in view and try again."

    def fail(e: Exception, message: str = CLIP_ERROR):
        # Clear message for input problems, nothing internal otherwise.
        if isinstance(e, ValueError):
            log.info("rejected request: %s", type(e).__name__)
            raise HTTPException(400, message)
        log.exception("internal error")
        raise HTTPException(500, "Something went wrong.")

    @app.get("/api/status")
    def status():
        return {"ready": True, "fps": FPS, "min_frames": MIN_FRAMES, "max_frames": MAX_FRAMES,
                "phrases": book.summary(), "hebrew": hebrew is not None}

    @app.post("/api/read")
    def read(req: ReadRequest):
        if req.language == "he" and hebrew is None:
            raise HTTPException(404, "There is no Hebrew model on this computer yet.")
        try:
            t = time.time()
            crops = decode_clip(req)
            out = hebrew.read(crops, req.nbest) if req.language == "he" else {"text": reader.transcribe(crops, nbest=req.nbest)}
            if req.phrases and book.phrases:
                out["phrases"] = book.match(reader.features(crops))
            out["ms"] = int((time.time() - t) * 1000)
            return out
        except Exception as e:  # noqa: BLE001
            fail(e)

    @app.post("/api/phrases")
    def enroll(req: EnrollRequest):
        try:
            label = clean_label(req.label)
        except ValueError as e:
            fail(e, "Invalid phrase name.")
        try:
            n = book.add(label, reader.features(decode_clip(req)))
            return {"label": label, "samples": n, "phrases": book.summary()}
        except Exception as e:  # noqa: BLE001
            fail(e)

    @app.delete("/api/phrases/{label}")
    def remove(label: str):
        try:
            if not book.remove(label):
                raise HTTPException(404, "No such phrase.")
            return {"phrases": book.summary()}
        except HTTPException:
            raise
        except Exception as e:  # noqa: BLE001
            fail(e, "Invalid phrase name.")

    # ------------------------------------------------------------ personal training
    coaches: dict[str, Coach] = {}

    def coach(pid: str) -> Coach:
        try:
            profile = profiles.get(pid)
        except KeyError:
            raise HTTPException(404, "No such profile.")
        if pid not in coaches:
            coaches[pid] = Coach(profile)
        return coaches[pid]

    def profile_view(c: Coach) -> dict:
        return {**c.p.summary(), "status": c.status, "metrics": c.p.metrics}

    @app.get("/api/profiles")
    def list_profiles():
        return {"profiles": profiles.list()}

    @app.post("/api/profiles")
    def new_profile(req: NewProfile):
        try:
            p = profiles.create(req.name, req.lang)
        except ValueError as e:
            fail(e, "Invalid profile name or language.")
        return profile_view(coach(p.id))

    @app.get("/api/profiles/{pid}")
    def get_profile(pid: str):
        return profile_view(coach(pid))

    @app.get("/api/profiles/{pid}/prompt")
    def prompt(pid: str, split: str = "train", skip: str = ""):
        if split not in ("train", "test"):
            raise HTTPException(400, "Invalid request.")
        return {"text": coach(pid).prompt(split, skip[:200])}

    @app.post("/api/profiles/{pid}/recordings")
    def record(pid: str, req: RecordRequest):
        c = coach(pid)
        text = " ".join(req.text.split())
        if not normalize(text):
            raise HTTPException(400, "Type the sentence first.")
        if req.split == "train" and is_test_sentence(text) and text in c.bank:
            raise HTTPException(400, "This sentence is kept for testing only.")
        try:
            crops = decode_clip(req)
            feats = reader.features(crops)
            result = c.read(feats, truth=text) if req.split == "test" else None
            extra = {"result": {k: result[k] for k in ("version", "text", "cer", "wer", "closest_right")}} \
                if result and result.get("ready") else None
            entry = c.p.add_recording(text, req.split, crops, feats, extra)
        except Exception as e:  # noqa: BLE001
            fail(e)
        if req.split == "train":
            c.maybe_train()
        elif result and result.get("ready"):
            c.reevaluate()
        return {"recording": entry, "result": result, "profile": profile_view(c)}

    @app.post("/api/profiles/{pid}/read")
    def personal_read(pid: str, req: Clip):
        c = coach(pid)
        try:
            return c.read(reader.features(decode_clip(req)))
        except Exception as e:  # noqa: BLE001
            fail(e)

    @app.get("/api/profiles/{pid}/recordings")
    def recordings(pid: str, limit: int = 100):
        recs = coach(pid).p.snapshot()
        return {"recordings": recs[::-1][:max(1, min(limit, 1000))]}

    @app.delete("/api/profiles/{pid}/recordings/{rid}")
    def delete_recording(pid: str, rid: str):
        c = coach(pid)
        try:
            if not c.p.delete_recording(rid):
                raise HTTPException(404, "No such recording.")
        except ValueError as e:
            fail(e, "Invalid request.")
        return profile_view(c)

    @app.post("/api/profiles/{pid}/train")
    def train(pid: str):
        c = coach(pid)
        try:
            started = c.train()
        except ValueError as e:
            raise HTTPException(400, str(e).capitalize() + ".")
        return {"started": started, "profile": profile_view(c)}

    @app.delete("/api/profiles/{pid}")
    def delete_profile(pid: str):
        c = coach(pid)
        if c.status.get("state") == "training":
            raise HTTPException(409, "Wait for training to finish.")
        profiles.delete(pid)
        coaches.pop(pid, None)
        return {"profiles": profiles.list()}

    @app.get("/")
    def index():
        return FileResponse(WEB / "index.html")

    app.mount("/", StaticFiles(directory=WEB), name="web")
    return app


def hebrew_reader(vault: Vault, device: str, judge: bool):
    """The person's deep model (deep.py), when one was trained or installed on this computer."""
    if not (DATA / "deep" / "he.bin").exists():
        return None
    try:
        from .deep import open_reader

        log.info("loading your Hebrew model...")
        return open_reader(vault, device, judge)
    except Exception as e:  # noqa: BLE001  the rest works without it
        log.warning("your Hebrew model could not be loaded (%s): see the README", type(e).__name__)
        return None


def main():
    ap = argparse.ArgumentParser(description="Silent Speak lip-reading server (localhost only)")
    ap.add_argument("--port", type=int, default=8790)
    ap.add_argument("--beam", type=int, default=20, help="beam size: smaller is faster, larger a bit more accurate")
    ap.add_argument("--device", default="cpu", help="cpu, mps (Apple GPU) or cuda")
    ap.add_argument("--judge", action="store_true", help="Hebrew: let a language model choose among the readings (3.5 GB more memory)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    log.info("loading the lip-reading model (first run downloads about 1 GB)...")
    reader = LipReader(device=args.device, beam_size=args.beam)
    book = PhraseBook(DATA / "phrases")
    vault = Vault(load_key())
    profiles = Profiles(DATA / "profiles", vault)
    hebrew = hebrew_reader(vault, args.device, args.judge)
    log.info("ready: open http://127.0.0.1:%d", args.port)
    uvicorn.run(create_app(reader, book, profiles, args.port, hebrew), host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
