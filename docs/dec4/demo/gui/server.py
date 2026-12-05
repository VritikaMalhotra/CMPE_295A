#!/usr/bin/env python3
"""Dec 4 demo GUI: serves the built web app (dist/) and its API on http://127.0.0.1:8295, then opens it.

    .venv/bin/python docs/dec4/demo/gui/server.py           # live runs on this laptop, and the replays
    python3 docs/dec4/demo/gui/server.py                    # replays only (needs PyYAML, not the testbed environment)
    .venv/bin/python docs/dec4/demo/gui/server.py --no-open --port 8296

Standard library only (plus PyYAML for the result screens). The page is a static build of docs/dec4/demo/gui/web
(React, Vite, Tailwind; fonts bundled, no network needed); rebuild it with `npm ci && npm run build` in web/.

API (all GET):
    /api/status                  what can run here (live or replay only, and why), llama.cpp build, rehearsals
    /api/data                    every result screen's data (gui/data.py; read from committed files)
    /api/registry                expand the demo experiment and recompute its hash (shot 2)
    /api/stream?op=OP&mode=MODE  server-sent events of one operation: OP quantize | break | repair | confidence,
                                 MODE live | replay (gui/runs.py). One live run at a time; closing the
                                 page stops the run and its llama-server.
    /api/history                 every live run made here, compared with the cluster's record and the
                                 rehearsal (gui/history.py)
    /api/trace?id=OP/TIME        one run's events (id rehearsal/OP: the rehearsal file)
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import os
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import data  # noqa: E402
import history  # noqa: E402
import runs  # noqa: E402

DIST = os.path.join(HERE, "dist")
# the page's own file types, set here: on Windows, guess_type reads the registry, which can map .js to text/plain
for _ext, _type in ((".js", "text/javascript"), (".css", "text/css"), (".woff2", "font/woff2"), (".svg", "image/svg+xml")):
    mimetypes.add_type(_type, _ext)
RUN_LOCK = threading.Lock()          # one operation at a time (live or replay): one model on the GPU, one screen


class Handler(BaseHTTPRequestHandler):
    server_version = "demo-gui"

    def log_message(self, fmt, *args):   # quiet: only errors reach the terminal
        pass

    def _json(self, obj, code: int = 200) -> None:
        body = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        try:
            if u.path == "/api/status":
                return self._json({**runs.capabilities(), "busy": RUN_LOCK.locked()})
            if u.path == "/api/data":
                return self._json(data.build())
            if u.path == "/api/registry":
                return self._json(data.registry())
            if u.path == "/api/history":
                return self._json(history.history())
            if u.path == "/api/trace":
                try:
                    return self._json({"id": q.get("id", ""), "events": history.run_events(q.get("id", ""))})
                except (ValueError, FileNotFoundError) as e:
                    return self._json({"error": str(e)}, 404)
            if u.path == "/api/stream":
                return self._stream(q.get("op", ""), q.get("mode", "replay"))
            return self._static(u.path)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as e:
            print(f"error on {u.path}: {type(e).__name__}: {e}", file=sys.stderr)
            try:
                self._json({"error": f"{type(e).__name__}: {e}"}, 500)
            except OSError:
                pass

    def _static(self, path: str) -> None:
        rel = os.path.normpath(path.lstrip("/")) if path not in ("", "/") else "index.html"
        full = os.path.join(DIST, rel)
        if rel.startswith("..") or not os.path.isfile(full):
            full = os.path.join(DIST, "index.html")      # single-page app: every other path is the app
        if not os.path.isfile(full):
            return self._json({"error": "no build in docs/dec4/demo/gui/dist: run npm ci && npm run build in web/"},
                              500)
        body = open(full, "rb").read()
        self.send_response(200)
        self.send_header("Content-Type", mimetypes.guess_type(full)[0] or "application/octet-stream")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache" if full.endswith(".html") else "max-age=86400")
        self.end_headers()
        self.wfile.write(body)

    def _stream(self, op: str, mode: str) -> None:
        if op not in runs.REHEARSAL or mode not in ("live", "replay"):
            return self._json({"error": "op must be quantize|break|repair|confidence, mode live|replay"}, 400)
        if mode == "live":
            caps = runs.capabilities()
            if not caps["live"]:
                return self._json({"error": "live run unavailable", "reasons": caps["reasons"]}, 409)
        if not RUN_LOCK.acquire(blocking=False):
            return self._json({"error": "another run is in progress"}, 409)
        cancel = threading.Event()
        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()
            for ev in runs.stream(op, mode, cancel):
                if cancel.is_set():
                    continue                  # the page went away: drain until the run has stopped its server
                try:
                    self.wfile.write(f"data: {json.dumps(ev, ensure_ascii=False)}\n\n".encode())
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    cancel.set()
        finally:
            RUN_LOCK.release()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8295)
    ap.add_argument("--no-open", action="store_true", help="do not open the browser")
    a = ap.parse_args()
    try:
        srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    except OSError as e:
        sys.exit(f"port {a.port} is taken ({e.strerror}): is the demo already running? Or use --port")
    srv.daemon_threads = True
    url = f"http://127.0.0.1:{a.port}/"
    caps = runs.capabilities()
    print(f"demo GUI on {url}")
    print("  live runs: available" if caps["live"] else "  live runs unavailable, replays only:\n    - "
          + "\n    - ".join(caps["reasons"]))
    try:
        import yaml  # noqa: F401
    except ImportError:
        print("  PyYAML missing: the Config and registry and Cost pipeline screens will not load;\n"
              "    see 'Run it on your own laptop' in docs/dec4/demo/gui/README.md")
    if not os.path.isfile(os.path.join(DIST, "index.html")):
        print("  no build in docs/dec4/demo/gui/dist: cd docs/dec4/demo/gui/web && npm ci && npm run build")
    if not a.no_open:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")


if __name__ == "__main__":
    main()
