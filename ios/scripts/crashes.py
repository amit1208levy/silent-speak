"""Download the crash reports testers sent from TestFlight (the "Share" in
TestFlight's crash dialog) with the App Store Connect API key.

Environment: ASC_KEY_ID, ASC_ISSUER_ID, ASC_KEY_P8, BUNDLE_ID.
Usage: python ios/scripts/crashes.py OUT_DIR
Writes one text file per crash. Testers' names and emails are left out.
The key is never printed.
"""
import base64
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.asymmetric.utils import decode_dss_signature

API = "https://api.appstoreconnect.apple.com"


def b64(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).rstrip(b"=").decode()


def token() -> str:
    raw = os.environ["ASC_KEY_P8"].replace("\\n", "\n").replace("\r", "")
    body = re.sub(r"\s+", "", re.sub(r"-----(BEGIN|END)[A-Z ]*-----", "", raw))
    key = serialization.load_der_private_key(base64.b64decode(body), password=None)
    now = int(time.time())
    head = b64(json.dumps({"alg": "ES256", "kid": os.environ["ASC_KEY_ID"], "typ": "JWT"}).encode())
    claims = b64(json.dumps({"iss": os.environ["ASC_ISSUER_ID"], "iat": now, "exp": now + 900,
                             "aud": "appstoreconnect-v1"}).encode())
    r, s = decode_dss_signature(key.sign(f"{head}.{claims}".encode(), ec.ECDSA(hashes.SHA256())))
    return f"{head}.{claims}.{b64(r.to_bytes(32, 'big') + s.to_bytes(32, 'big'))}"


def get(path: str, tok: str, **params) -> dict:
    url = API + path + ("?" + urllib.parse.urlencode(params) if params else "")
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {tok}"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        sys.exit(f"App Store Connect answered {e.code} for {path}")


def main(out_dir: str) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tok = token()
    apps = get("/v1/apps", tok, **{"filter[bundleId]": os.environ["BUNDLE_ID"]})["data"]
    if not apps:
        sys.exit("No app with this bundle ID.")
    subs = get(f"/v1/apps/{apps[0]['id']}/betaFeedbackCrashSubmissions", tok,
               limit=20, sort="-createdDate")["data"]
    print(f"{len(subs)} crash reports")
    keep = ("createdDate", "comment", "deviceModel", "deviceFamily", "osVersion", "appPlatform",
            "architecture", "batteryPercentage", "appUptimeInMilliseconds", "connectionType",
            "pairedAppleWatch", "timeZone", "devicePlatform", "screenWidthInPoints", "screenHeightInPoints")
    for i, s in enumerate(subs):
        a = s.get("attributes", {})
        info = {k: a[k] for k in keep if k in a}
        log = get(f"/v1/betaFeedbackCrashSubmissions/{s['id']}/crashLog", tok)
        text = log.get("data", {}).get("attributes", {}).get("logText", "")
        (out / f"crash-{i:02d}.txt").write_text(json.dumps(info, indent=1) + "\n\n" + text)
        print(i, info.get("createdDate"), info.get("deviceModel"), info.get("osVersion"), len(text), "chars")


if __name__ == "__main__":
    main(sys.argv[1])
