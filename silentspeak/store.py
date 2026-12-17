"""Per-person training data, encrypted at rest.

Layout (data/profiles/<profile id>/):
  profile.json      name, language
  recordings.json   one entry per recording: text, split (train/test), time
  rec/<id>.bin      encrypted: the mouth crops (JPEG) and the encoder features
  models/<v>.bin    encrypted: trained personal models
  metrics.json      accuracy of each model version

Recordings and models are encrypted with AES-256-GCM. The key lives in the
system keychain (macOS Keychain, Windows Credential Locker, Secret Service on
Linux). Where there is no keychain, it falls back to a key file outside the
data folder, readable by the owner only. Lose the key and the recordings are
unreadable: that is the point, but keep it in mind.
"""

from __future__ import annotations

import base64
import io
import json
import logging
import os
import re
import secrets
import threading
import time
import uuid
from pathlib import Path

import cv2
import numpy as np
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

log = logging.getLogger("silentspeak")

KEYRING_SERVICE = "silentspeak"
KEYRING_USER = "data-key"
PROFILE_ID = re.compile(r"^[0-9a-f]{12}$")
REC_ID = re.compile(r"^[0-9a-f]{32}$")
LANGS = {"he", "en"}


# ---------------------------------------------------------------- encryption

def _owner_only(path: Path, mode: int):
    try:
        os.chmod(path, mode)
    except OSError:
        pass


def load_key() -> bytes:
    key_file = os.environ.get("SILENTSPEAK_KEY_FILE")
    if not key_file:
        try:
            import keyring

            stored = keyring.get_password(KEYRING_SERVICE, KEYRING_USER)
            if stored is None:
                stored = base64.b64encode(AESGCM.generate_key(256)).decode()
                keyring.set_password(KEYRING_SERVICE, KEYRING_USER, stored)
                log.info("created a new data key in the system keychain")
            return base64.b64decode(stored)
        except Exception as e:  # no keychain backend on this machine
            log.warning("no system keychain (%s): using a key file instead", type(e).__name__)
        key_file = Path.home() / ".config" / "silentspeak" / "data.key"
    key_file = Path(key_file)
    if not key_file.exists():
        key_file.parent.mkdir(parents=True, exist_ok=True)
        _owner_only(key_file.parent, 0o700)
        fd = os.open(key_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as f:
            f.write(AESGCM.generate_key(256))
        log.info("created a new data key file at %s", key_file)
    return key_file.read_bytes()


class Vault:
    def __init__(self, key: bytes):
        if len(key) != 32:
            raise ValueError("bad key")
        self._aes = AESGCM(key)

    def seal(self, data: bytes, label: str) -> bytes:
        nonce = secrets.token_bytes(12)
        return b"SSV1" + nonce + self._aes.encrypt(nonce, data, label.encode())

    def open(self, blob: bytes, label: str) -> bytes:
        if blob[:4] != b"SSV1":
            raise ValueError("not an encrypted file")
        return self._aes.decrypt(blob[4:16], blob[16:], label.encode())


def _write_atomic(path: Path, data: bytes):
    tmp = path.with_name(path.name + ".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(data)
    tmp.replace(path)


# ---------------------------------------------------------------- recordings

def pack_crops(crops: np.ndarray, feats: np.ndarray) -> bytes:
    """Mouth crops as JPEG (the browser already sent JPEG) plus float16 features."""
    jpgs = [cv2.imencode(".jpg", c, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes() for c in crops]
    offsets = np.cumsum([0] + [len(j) for j in jpgs]).astype(np.int64)
    buf = io.BytesIO()
    np.savez(buf, jpeg=np.frombuffer(b"".join(jpgs), dtype=np.uint8), offsets=offsets,
             feats=feats.astype(np.float16))
    return buf.getvalue()


def unpack(data: bytes) -> tuple[np.ndarray, np.ndarray]:
    z = np.load(io.BytesIO(data), allow_pickle=False)
    jpeg, off = z["jpeg"], z["offsets"]
    crops = np.stack([cv2.imdecode(jpeg[off[i]:off[i + 1]], cv2.IMREAD_GRAYSCALE) for i in range(len(off) - 1)])
    return crops, z["feats"].astype(np.float32)


class Profile:
    def __init__(self, folder: Path, vault: Vault):
        self.folder = folder
        self.id = folder.name
        self.vault = vault
        self._lock = threading.RLock()
        self.meta = json.loads((folder / "profile.json").read_text(encoding="utf-8"))
        rec_file = folder / "recordings.json"
        self.recordings: list[dict] = json.loads(rec_file.read_text(encoding="utf-8")) if rec_file.exists() else []
        met_file = folder / "metrics.json"
        self.metrics: list[dict] = json.loads(met_file.read_text(encoding="utf-8")) if met_file.exists() else []
        self._feats: dict[str, np.ndarray] = {}

    # -- json files
    def _save_json(self, name: str, obj):
        _write_atomic(self.folder / name, json.dumps(obj, ensure_ascii=False, indent=1).encode("utf-8"))

    @property
    def lang(self) -> str:
        return self.meta["lang"]

    def summary(self) -> dict:
        with self._lock:
            train = [r for r in self.recordings if r["split"] == "train"]
            test = [r for r in self.recordings if r["split"] == "test"]
            last = self.metrics[-1] if self.metrics else None
            return {
                "id": self.id, "name": self.meta["name"], "lang": self.lang,
                "train": len(train), "test": len(test),
                "train_minutes": round(sum(r["frames"] for r in train) / 25 / 60, 1),
                "new_since_training": len(train) - (last["n_train"] if last else 0),
                "model": last,
            }

    # -- recordings
    def add_recording(self, text: str, split: str, crops: np.ndarray, feats: np.ndarray, extra: dict | None = None) -> dict:
        if split not in ("train", "test"):
            raise ValueError("bad split")
        rid = uuid.uuid4().hex
        rec_dir = self.folder / "rec"
        rec_dir.mkdir(exist_ok=True)
        _owner_only(rec_dir, 0o700)
        _write_atomic(rec_dir / f"{rid}.bin", self.vault.seal(pack_crops(crops, feats), f"{self.id}/{rid}"))
        entry = {"id": rid, "text": text, "split": split, "frames": int(len(crops)), "created": int(time.time())}
        if extra:
            entry.update(extra)
        with self._lock:
            self.recordings.append(entry)
            self._save_json("recordings.json", self.recordings)
        self._feats[rid] = feats.astype(np.float32)
        return entry

    def delete_recording(self, rid: str) -> bool:
        if not REC_ID.match(rid):
            raise ValueError("bad id")
        with self._lock:
            n = len(self.recordings)
            self.recordings = [r for r in self.recordings if r["id"] != rid]
            if len(self.recordings) == n:
                return False
            self._save_json("recordings.json", self.recordings)
        (self.folder / "rec" / f"{rid}.bin").unlink(missing_ok=True)
        self._feats.pop(rid, None)
        return True

    def load(self, rid: str) -> tuple[np.ndarray, np.ndarray]:
        blob = (self.folder / "rec" / f"{rid}.bin").read_bytes()
        return unpack(self.vault.open(blob, f"{self.id}/{rid}"))

    def features(self, rid: str) -> np.ndarray:
        if rid not in self._feats:
            self._feats[rid] = self.load(rid)[1]
        return self._feats[rid]

    def snapshot(self) -> list[dict]:
        with self._lock:
            return [dict(r) for r in self.recordings]

    # -- models and metrics
    def save_model(self, version: int, data: bytes):
        d = self.folder / "models"
        d.mkdir(exist_ok=True)
        _owner_only(d, 0o700)
        _write_atomic(d / f"v{version}.bin", self.vault.seal(data, f"{self.id}/model/{version}"))

    def load_model(self, version: int) -> bytes | None:
        p = self.folder / "models" / f"v{version}.bin"
        if not p.exists():
            return None
        return self.vault.open(p.read_bytes(), f"{self.id}/model/{version}")

    def add_metrics(self, m: dict):
        with self._lock:
            self.metrics.append(m)
            self._save_json("metrics.json", self.metrics)
            # keep the last three model files
            for old in self.metrics[:-3]:
                (self.folder / "models" / f"v{old['version']}.bin").unlink(missing_ok=True)

    def update_metrics(self, version: int, **fields):
        with self._lock:
            for m in self.metrics:
                if m["version"] == version:
                    m.update(fields)
            self._save_json("metrics.json", self.metrics)


class Profiles:
    def __init__(self, root: Path, vault: Vault):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        _owner_only(self.root, 0o700)
        self.vault = vault
        self._lock = threading.Lock()
        self._open: dict[str, Profile] = {}

    def list(self) -> list[dict]:
        out = []
        for d in sorted(self.root.iterdir()):
            if PROFILE_ID.match(d.name) and (d / "profile.json").exists():
                out.append(self.get(d.name).summary())
        return out

    def get(self, pid: str) -> Profile:
        if not PROFILE_ID.match(pid or ""):
            raise KeyError(pid)
        with self._lock:
            if pid not in self._open:
                folder = self.root / pid
                if not (folder / "profile.json").exists():
                    raise KeyError(pid)
                self._open[pid] = Profile(folder, self.vault)
            return self._open[pid]

    def create(self, name: str, lang: str) -> Profile:
        name = re.sub(r"\s+", " ", "".join(ch for ch in str(name) if ch.isprintable())).strip()
        if not 1 <= len(name) <= 40:
            raise ValueError("name must be 1-40 characters")
        if lang not in LANGS:
            raise ValueError("unsupported language")
        pid = uuid.uuid4().hex[:12]
        folder = self.root / pid
        folder.mkdir()
        _owner_only(folder, 0o700)
        _write_atomic(folder / "profile.json", json.dumps(
            {"name": name, "lang": lang, "created": int(time.time())}, ensure_ascii=False).encode("utf-8"))
        return self.get(pid)

    def delete(self, pid: str):
        """Remove a profile with all its recordings and models."""
        import shutil

        profile = self.get(pid)
        with self._lock:
            self._open.pop(pid, None)
        shutil.rmtree(profile.folder)
