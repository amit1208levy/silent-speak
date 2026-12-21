#!/usr/bin/env python3
"""Print the newest crash reports that testers sent through TestFlight (the
"Share" button after a crash), in short: when, which phone and iOS, the kind
of crash and the crashed thread's frames. Run by the "Crash reports"
workflow; needs ASC_KEY_ID, ASC_ISSUER_ID, ASC_KEY_P8 and BUNDLE_ID.

The output goes to a public log, so it leaves out everything about the
tester (email, comment, identifiers) and prints only what the crash itself
says. Uses only Python's standard library and openssl.
"""
import base64
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request

API = "https://api.appstoreconnect.apple.com"


def fail(message):
    print(message, file=sys.stderr)
    sys.exit(1)


def b64url(data):
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def der_to_raw(der):
    """openssl signs ES256 as DER (SEQUENCE of two INTEGERs); a JWT wants r||s."""
    def read_int(i):
        if der[i] != 0x02:
            raise ValueError("bad signature")
        n = der[i + 1]
        return der[i + 2:i + 2 + n], i + 2 + n
    i = 2 if der[1] < 0x80 else 3
    r, i = read_int(i)
    s, _ = read_int(i)
    return r.lstrip(b"\0").rjust(32, b"\0") + s.lstrip(b"\0").rjust(32, b"\0")


def token(key_path, key_id, issuer):
    header = b64url(json.dumps({"alg": "ES256", "kid": key_id, "typ": "JWT"}).encode())
    now = int(time.time())
    claims = b64url(json.dumps({"iss": issuer, "iat": now, "exp": now + 600,
                                "aud": "appstoreconnect-v1"}).encode())
    signing = f"{header}.{claims}".encode()
    der = subprocess.run(["openssl", "dgst", "-sha256", "-sign", key_path], input=signing,
                         capture_output=True, check=True).stdout
    return f"{header}.{claims}.{b64url(der_to_raw(der))}"


def write_key(text, path):
    # Same as testflight.sh: rebuild a PEM file from whatever was pasted.
    raw = text.replace("\\n", "\n").replace("\r", "")
    body = re.sub(r"\s+", "", re.sub(r"-----(BEGIN|END)[A-Z ]*-----", "", raw))
    try:
        base64.b64decode(body, validate=True)
    except Exception:
        fail("ASC_KEY_P8 is not a .p8 key.")
    lines = [body[i:i + 64] for i in range(0, len(body), 64)]
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write("-----BEGIN PRIVATE KEY-----\n" + "\n".join(lines) + "\n-----END PRIVATE KEY-----\n")


def get(path, jwt, params=None):
    url = API + path + ("?" + urllib.parse.urlencode(params) if params else "")
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {jwt}"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        # Apple's error code and title only (they name no secret).
        try:
            errors = json.load(e).get("errors", [])
            why = "; ".join(f"{x.get('code')}: {x.get('title')}" for x in errors)
        except Exception:
            why = ""
        fail(f"App Store Connect answered {e.code} for {path.split('?')[0]} {why}")


# Lines of a text crash report worth printing; identifiers are left out.
KEEP = re.compile(r"^(Hardware Model|Version|Date/Time|OS Version|Exception Type|Exception Codes|"
                  r"Exception Reason|Exception Note|Termination Reason|Termination Description|"
                  r"Triggered by Thread|Crashed Thread)\s*:")
BLOCK = re.compile(r"^(Application Specific Information:|Last Exception Backtrace:|Thread \d+ Crashed)")
NAME = re.compile(r"^Thread \d+ name:")


# Header lines that identify the device, the tester or the install.
PRIVATE = re.compile(r"^(Incident Identifier|CrashReporter Key|Beta Identifier|Path|Coalition|"
                     r"Parent Process|Responsible Process|Identifier|Sleep/Wake UUID|Report Version)\s*:")


def summarise_text(log, frames=40):
    out, block = [], 0
    if os.environ.get("HEADER") == "true":
        # Everything above the threads (with the reason iOS gives, if any),
        # less the identifying lines.
        for line in log.splitlines():
            if re.match(r"^Thread \d+", line):
                break
            if line.strip() and not PRIVATE.match(line):
                out.append(line)
        out.append("-" * 20)
    for line in log.splitlines():
        if block:
            if not line.strip():
                block = 0
                out.append("")
                continue
            out.append(line)
            block -= 1
            continue
        if KEEP.match(line):
            out.append(line)
        elif NAME.match(line) and crashed_name(log, line):
            out.append(line)
        elif BLOCK.match(line):
            out.append(line)
            block = frames
    return out


def crashed_name(log, line):
    """True for the name line of the thread that crashed."""
    m = re.search(r"Triggered by Thread:\s*(\d+)", log) or re.search(r"Crashed Thread:\s*(\d+)", log)
    return bool(m) and line.startswith(f"Thread {m.group(1)} name:")


def summarise_ips(log, frames=40):
    first, _, rest = log.partition("\n")
    head, body = json.loads(first), json.loads(rest)
    out = [f"Version: {head.get('app_version')} ({head.get('build_version')})",
           f"OS: {head.get('os_version')}"]
    for key in ("exception", "termination"):
        if key in body:
            out.append(f"{key}: {json.dumps(body[key], ensure_ascii=False)[:600]}")
    if "asi" in body:
        out.append(f"Application Specific Information: {json.dumps(body['asi'], ensure_ascii=False)[:1500]}")
    images = body.get("usedImages", [])
    threads = body.get("threads", [])
    n = body.get("faultingThread", 0)
    if n < len(threads):
        out.append(f"Thread {n} crashed ({threads[n].get('queue', threads[n].get('name', ''))}):")
        for k, f in enumerate(threads[n].get("frames", [])[:frames]):
            img = images[f["imageIndex"]] if f.get("imageIndex", -1) < len(images) else {}
            name = img.get("name", "?")
            where = f.get("symbol", "")
            if where and "symbolLocation" in f:
                where += f" + {f['symbolLocation']}"
            out.append(f"  {k:2} {name:28} +0x{f.get('imageOffset', 0):x} {where}")
    return out


def main():
    for v in ("ASC_KEY_ID", "ASC_ISSUER_ID", "ASC_KEY_P8", "BUNDLE_ID"):
        if not os.environ.get(v):
            fail(f"Missing setting: {v}")
    count = os.environ.get("COUNT", "3")
    if not count.isdigit() or not 1 <= int(count) <= 10:
        fail("count must be a number from 1 to 10")
    count = int(count)
    frames = os.environ.get("FRAMES", "40")
    if not frames.isdigit() or not 1 <= int(frames) <= 300:
        fail("frames must be a number from 1 to 300")
    frames = int(frames)
    with tempfile.TemporaryDirectory() as work:
        key = os.path.join(work, "AuthKey.p8")
        write_key(os.environ["ASC_KEY_P8"], key)
        jwt = token(key, os.environ["ASC_KEY_ID"], os.environ["ASC_ISSUER_ID"])
    apps = get("/v1/apps", jwt, {"filter[bundleId]": os.environ["BUNDLE_ID"], "fields[apps]": "bundleId"})
    if not apps.get("data"):
        fail("No app with that bundle ID.")
    app = apps["data"][0]["id"]
    subs = get(f"/v1/apps/{app}/betaFeedbackCrashSubmissions", jwt, {"limit": 50}).get("data", [])
    subs.sort(key=lambda s: s.get("attributes", {}).get("createdDate", ""), reverse=True)
    if not subs:
        print("No crash reports were shared through TestFlight yet.")
        return
    for s in subs[:count]:
        a = s.get("attributes", {})
        uptime = a.get("appUptimeInMilliseconds")
        print("=" * 72)
        print(f"Sent {a.get('createdDate')} from {a.get('deviceModel')}, iOS {a.get('osVersion')}"
              + (f", app open {uptime // 1000} s" if isinstance(uptime, int) else ""))
        log = get(f"/v1/betaFeedbackCrashSubmissions/{s['id']}/crashLog", jwt)
        text = (log.get("data") or {}).get("attributes", {}).get("logText") or ""
        if not text:
            print("(no crash log attached)")
            continue
        try:
            lines = summarise_ips(text, frames)
        except (ValueError, KeyError, TypeError):
            lines = summarise_text(text, frames)
        print("\n".join(lines))


if __name__ == "__main__":
    main()
