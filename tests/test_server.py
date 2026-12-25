"""The reading endpoint of the local server, with made-up readers instead of the big models."""

import base64

import cv2
import numpy as np
import pytest

pytest.importorskip("httpx")
from fastapi.testclient import TestClient

from silentspeak import server
from silentspeak.phrasebook import PhraseBook
from silentspeak.store import Profiles, Vault


class English:
    def transcribe(self, crops, nbest=1):
        return ["HELLO"] * nbest


class Hebrew:
    def read(self, crops, top=3):
        assert crops.shape[1:] == (96, 96)
        return {"text": ["אני רוצה מים", "אני רוצה לישון"][:top], "known": [{"text": "אני רוצה מים.", "sure": True}]}


def client(tmp_path, hebrew):
    app = server.create_app(English(), PhraseBook(tmp_path / "phrases"), Profiles(tmp_path / "profiles", Vault(bytes(32))), 8790, hebrew)
    return TestClient(app, base_url="http://127.0.0.1:8790")


@pytest.fixture
def clip(monkeypatch):
    monkeypatch.setattr(server, "mouth_crops", lambda frames, points: np.zeros((len(frames), 96, 96), np.uint8))
    jpeg = base64.b64encode(cv2.imencode(".jpg", np.zeros((120, 120, 3), np.uint8))[1].tobytes()).decode()
    return {"frames": [jpeg] * 10, "points": [[[40, 40], [80, 40], [60, 60], [60, 80]]] * 10}


def test_hebrew_is_read_by_the_persons_model(tmp_path, clip):
    c = client(tmp_path, Hebrew())
    assert c.get("/api/status").json()["hebrew"] is True
    r = c.post("/api/read", json={**clip, "language": "he", "nbest": 2}).json()
    assert r["text"] == ["אני רוצה מים", "אני רוצה לישון"] and r["known"] == [{"text": "אני רוצה מים.", "sure": True}]
    assert c.post("/api/read", json=clip).json()["text"] == ["HELLO"] * 3


def test_without_a_hebrew_model(tmp_path, clip):
    c = client(tmp_path, None)
    assert c.get("/api/status").json()["hebrew"] is False
    r = c.post("/api/read", json={**clip, "language": "he"})
    assert r.status_code == 404 and "Hebrew" in r.json()["detail"]
    assert c.post("/api/read", json={**clip, "language": "fr"}).status_code == 400


def test_other_sites_are_refused(tmp_path, clip):
    c = client(tmp_path, Hebrew())
    assert c.post("/api/read", json={**clip, "language": "he"}, headers={"host": "evil.example"}).status_code == 403
