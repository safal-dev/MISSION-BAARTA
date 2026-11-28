#!/usr/bin/env python3
"""
Local web UI for transcribe.py  →  http://127.0.0.1:7860
Stdlib only (no Flask). Files never leave your Mac.

  python app.py            # opens the browser
  python app.py --port 8000 --no-browser
"""
import argparse
import json
import mimetypes
import os
import re
import threading
import time
import traceback
import uuid
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import transcribe as T

HERE = Path(__file__).resolve().parent
UPLOADS = HERE / "uploads"
OUT = HERE / "transcripts"
UPLOADS.mkdir(exist_ok=True)
OUT.mkdir(exist_ok=True)

JOBS = {}
ENGINE_LOCK = threading.Lock()   # one transcription at a time (RAM)
THREADS = 4


def run_job(jid):
    job = JOBS[jid]
    try:
        with ENGINE_LOCK:
            job["status"] = "running"
            job["msg"] = "Decoding audio…"
            audio = T.load_audio(job["path"], job["start"], job["end"])
            stem = T.output_stem(job["name"], job["start"], job["end"])
            for m in job["models"]:
                if m == "mixed":
                    continue
                job["current"] = m
                if (m, THREADS) not in T._RECOGNIZERS:
                    job["msg"] = f"Loading {T.MODELS[m]['label']} (first time ~10–30 s)…"

                def prog(mm, i, n):
                    job["msg"] = f"{T.MODELS[mm]['label']}: chunk {i}/{n}"
                    job["progress"][mm] = i / n

                res = T.transcribe(job["name"], job["start"], job["end"], m, THREADS,
                                   audio=audio, progress=prog)
                jp, tp = T.save(res, OUT, stem)
                res["files"] = {"json": jp.name, "txt": tp.name}
                job["results"][m] = res
                job["progress"][m] = 1.0
            if job.get("mixed"):
                res = T.merge_mixed(job["results"].pop("omni"), job["results"].pop("parakeet"))
                jp, tp = T.save(res, OUT, stem)
                res["files"] = {"json": jp.name, "txt": tp.name}
                job["results"] = {"mixed": res}
            job["status"] = "done"
            job["msg"] = "Done"
    except BaseException as e:  # transcribe uses sys.exit for user errors
        job["status"] = "error"
        job["msg"] = str(e) or e.__class__.__name__
        traceback.print_exc()


class H(BaseHTTPRequestHandler):
    server_version = "LocalSTT/1.0"

    def log_message(self, fmt, *a):
        if "/api/job/" not in (a[0] if a else ""):
            super().log_message(fmt, *a)

    # ---------- helpers
    def send_json(self, obj, code=200):
        b = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def send_file(self, p, download=False):
        p = Path(p)
        if not p.is_file():
            return self.send_json({"error": "not found"}, 404)
        size = p.stat().st_size
        ctype = mimetypes.guess_type(p.name)[0] or "application/octet-stream"
        if p.suffix in (".txt", ".json", ".html"):
            ctype += "; charset=utf-8"
        rng = self.headers.get("Range")
        start, end = 0, size - 1
        m = re.match(r"bytes=(\d*)-(\d*)", rng or "")
        if m:
            if m.group(1):
                start = int(m.group(1))
                end = int(m.group(2)) if m.group(2) else size - 1
            else:
                start = size - int(m.group(2))
            end = min(end, size - 1)
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        else:
            self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        if download:
            self.send_header("Content-Disposition", f'attachment; filename="{p.name}"')
        self.end_headers()
        with open(p, "rb") as f:
            f.seek(start)
            left = end - start + 1
            while left > 0:
                chunk = f.read(min(1 << 20, left))
                if not chunk:
                    break
                try:
                    self.wfile.write(chunk)
                except (BrokenPipeError, ConnectionResetError):
                    return
                left -= len(chunk)

    # ---------- routes
    def do_GET(self):
        u = urlparse(self.path)
        path = u.path
        if path in ("/", "/index.html"):
            return self.send_file(HERE / "index.html")
        if path == "/api/status":
            return self.send_json({
                "models": {k: {"label": v["label"],
                               "installed": (T.MODELS_DIR / v["dir"]).exists(),
                               "loaded": (k, THREADS) in T._RECOGNIZERS}
                           for k, v in T.MODELS.items()},
                "busy": ENGINE_LOCK.locked(),
            })
        m = re.match(r"^/api/job/([\w-]+)$", path)
        if m:
            job = JOBS.get(m.group(1))
            if not job:
                return self.send_json({"error": "no such job"}, 404)
            return self.send_json({k: v for k, v in job.items() if k != "path"})
        m = re.match(r"^/media/([\w-]+)$", path)
        if m and m.group(1) in JOBS:
            return self.send_file(JOBS[m.group(1)]["path"])
        m = re.match(r"^/download/(.+)$", path)
        if m:
            name = Path(unquote(m.group(1))).name   # no traversal
            return self.send_file(OUT / name, download=True)
        self.send_json({"error": "not found"}, 404)

    def do_POST(self):
        u = urlparse(self.path)
        if u.path != "/api/transcribe":
            return self.send_json({"error": "not found"}, 404)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        try:
            start = T.parse_time(q.get("start"))
            end = T.parse_time(q.get("end"))
        except ValueError:
            return self.send_json({"error": "bad time format"}, 400)
        model = q.get("model", "omni")
        models = ["omni", "parakeet"] if model in ("both", "mixed") else [model]
        if any(mm not in T.MODELS for mm in models):
            return self.send_json({"error": "bad model"}, 400)
        name = Path(q.get("name", "upload")).name or "upload"
        length = int(self.headers.get("Content-Length", 0))
        if length <= 0:
            return self.send_json({"error": "empty upload"}, 400)
        jid = uuid.uuid4().hex[:12]
        dest = UPLOADS / f"{jid}_{name}"
        with open(dest, "wb") as f:
            left = length
            while left > 0:
                chunk = self.rfile.read(min(1 << 20, left))
                if not chunk:
                    break
                f.write(chunk)
                left -= len(chunk)
        JOBS[jid] = {"id": jid, "name": name, "path": str(dest), "start": start,
                     "end": end, "models": models, "mixed": model == "mixed", "status": "queued",
                     "msg": "Queued…" if ENGINE_LOCK.locked() else "Starting…",
                     "progress": {mm: 0.0 for mm in models}, "results": {},
                     "created": time.time()}
        threading.Thread(target=run_job, args=(jid,), daemon=True).start()
        self.send_json({"id": jid})


def main():
    global THREADS
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    THREADS = a.threads
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), H)
    url = f"http://127.0.0.1:{a.port}"
    print(f"Local STT running → {url}   (Ctrl+C to stop)")
    if not a.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nbye")


if __name__ == "__main__":
    main()
