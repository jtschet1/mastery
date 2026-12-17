#!/usr/bin/env python3
"""Serve the study page with a working Run button for the coding problems.

    python3 textbook/flashcards/serve.py

Opens http://localhost:8765/ in your browser. The page is the same index.html
you can open as a file, plus two things a file:// page can't do: run the code
in the editor, and keep your study progress in textbook/flashcards/progress.json
(so it survives a cleared browser). Each run is a plain `python problem.py` in the chapter's folder,
using the repo's .venv (so torch, scikit-learn and the chapter's datasets/ are
there), with output streamed back to the page and matplotlib figures shown
under it.

Running code is the whole point, so the server is locked down to you: it only
listens on 127.0.0.1, and /run needs a random token that is only handed to the
page this server itself serves, so no other website or machine can use it.

Options:
    --port 8765      port to listen on
    --python PATH    interpreter for the runs (default: <repo>/.venv/bin/python,
                     else the one running this script)
    --no-open        don't open a browser tab
"""

import argparse
import json
import os
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
TEXTBOOK_DIR = REPO_ROOT / "textbook"
TOKEN = secrets.token_urlsafe(24)
MARK = "\x1e"  # starts a control line in the output stream (figure, exit status)

# Runs the user's file as __main__, trims our own frames out of tracebacks, and
# hands any matplotlib figures still open at the end back to the page.
BOOT = r'''
import base64, io, os, runpy, sys, traceback, warnings

path = sys.argv[1]
sys.argv = [path]
sys.path.insert(0, os.getcwd())
warnings.filterwarnings("ignore", message=".*non-interactive.*")
status = 0
try:
    runpy.run_path(path, run_name="__main__")
except SystemExit as exit:
    if isinstance(exit.code, int):
        status = exit.code
    elif exit.code is not None:
        print(exit.code, file=sys.stderr)
        status = 1
except KeyboardInterrupt:
    status = 130
except BaseException:
    kind, error, tb = sys.exc_info()
    while tb is not None and tb.tb_frame.f_code.co_filename != path:
        tb = tb.tb_next
    traceback.print_exception(kind, error, tb)
    status = 1
finally:
    sys.stdout.flush()
    sys.stderr.flush()
    plt = sys.modules.get("matplotlib.pyplot")
    if plt is not None:
        for number in plt.get_fignums():
            png = io.BytesIO()
            try:
                plt.figure(number).savefig(png, format="png", dpi=110, bbox_inches="tight")
            except Exception as error:
                print(f"(could not render figure {number}: {error})")
                continue
            print("\x1eFIG:" + base64.b64encode(png.getvalue()).decode(), flush=True)
sys.exit(status)
'''

runs = {}  # run id -> Popen, so /stop can find it
state_lock = threading.Lock()
PROGRESS = HERE / "progress.json"  # study progress, synced from the page (gitignored)
STATIC = {
    "cards.js": "text/javascript; charset=utf-8",
    "app.js": "text/javascript; charset=utf-8",
    "app.css": "text/css; charset=utf-8",
}
runs_lock = threading.Lock()


def kill(process):
    try:
        os.killpg(process.pid, signal.SIGKILL)  # the run and anything it spawned
    except (ProcessLookupError, PermissionError):
        pass


class Handler(BaseHTTPRequestHandler):
    python = sys.executable

    def log_message(self, *args):
        pass

    # ---- helpers ----------------------------------------------------------
    def local_host(self):
        """Refuse requests addressed to any name but this machine's loopback."""
        host = (self.headers.get("Host") or "").rsplit(":", 1)[0]
        return host in ("127.0.0.1", "localhost")

    def send(self, status, body, content_type="text/plain; charset=utf-8"):
        data = body if isinstance(body, bytes) else body.encode()
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def read_json(self):
        if self.headers.get("X-Runner-Token") != TOKEN:
            self.send(403, "bad or missing runner token; reload the page")
            return None
        try:
            length = int(self.headers.get("Content-Length") or 0)
            return json.loads(self.rfile.read(length))
        except (ValueError, json.JSONDecodeError):
            self.send(400, "expected a JSON body")
            return None

    # ---- routes -----------------------------------------------------------
    def do_GET(self):
        if not self.local_host():
            return self.send(403, "forbidden")
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            page = (HERE / "index.html").read_text()
            hook = '<script src="cards.js"></script>'
            page = page.replace(hook, f"<script>window.RUNNER_TOKEN = {json.dumps(TOKEN)};</script>\n{hook}")
            return self.send(200, page, "text/html; charset=utf-8")
        if path.lstrip("/") in STATIC:
            name = path.lstrip("/")
            return self.send(200, (HERE / name).read_bytes(), STATIC[name])
        if path == "/state":
            if self.headers.get("X-Runner-Token") != TOKEN:
                return self.send(403, "bad or missing token; reload the page")
            data = PROGRESS.read_bytes() if PROGRESS.is_file() else b"{}"
            return self.send(200, data, "application/json")
        if path.lower().endswith(".pdf"):
            return self.send_pdf(path)
        if path.lower().endswith(".svg"):
            return self.send_figure(path)
        self.send(404, "not found")

    def do_POST(self):
        if not self.local_host():
            return self.send(403, "forbidden")
        body = self.read_json()
        if body is None:
            return
        if self.path == "/stop":
            with runs_lock:
                process = runs.get(str(body.get("id")))
            if process:
                kill(process)
            return self.send(200, "stopped" if process else "not running")
        if self.path == "/run":
            return self.run(body)
        if self.path == "/state":
            return self.save_state(body)
        self.send(404, "not found")

    def save_state(self, body):
        """Study progress from the page, kept next to the app as progress.json."""
        if not isinstance(body, dict) or body.get("version") != 2:
            return self.send(400, "expected a version 2 progress object")
        with state_lock:
            current = json.loads(PROGRESS.read_text()) if PROGRESS.is_file() else {}
            if float(current.get("updated") or 0) > float(body.get("updated") or 0):
                return self.send(409, "the file has newer progress; reload the page")
            tmp = PROGRESS.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(body, separators=(",", ":")))
            os.replace(tmp, PROGRESS)
        self.send(200, "saved")

    def send_figure(self, path):
        """A card's figure: an .svg in some chapter's figures/ folder under textbook/."""
        image = (TEXTBOOK_DIR / unquote(path).lstrip("/")).resolve()
        if TEXTBOOK_DIR not in image.parents or image.parent.name != "figures" or not image.is_file():
            return self.send(404, "not found")
        self.send(200, image.read_bytes(), "image/svg+xml")

    def send_pdf(self, path):
        """A book's PDF under textbook/, so the cards' page links open it."""
        pdf = (TEXTBOOK_DIR / unquote(path).lstrip("/")).resolve()
        if TEXTBOOK_DIR not in pdf.parents or pdf.suffix.lower() != ".pdf" or not pdf.is_file():
            return self.send(404, "not found")
        self.send_response(200)
        self.send_header("Content-Type", "application/pdf")
        self.send_header("Content-Length", str(pdf.stat().st_size))
        self.send_header("Cache-Control", "max-age=3600")
        self.end_headers()
        try:
            with pdf.open("rb") as source:
                shutil.copyfileobj(source, self.wfile)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def run(self, body):
        folder = (REPO_ROOT / str(body.get("folder", ""))).resolve()
        if TEXTBOOK_DIR not in folder.parents or not folder.is_dir():
            return self.send(400, "folder must be a chapter folder under textbook/")
        run_id = str(body.get("id") or secrets.token_hex(8))

        with tempfile.TemporaryDirectory(prefix="flashcards-run-") as scratch:
            script = Path(scratch) / "problem.py"
            script.write_text(str(body.get("code", "")))
            boot = Path(scratch) / "_boot.py"
            boot.write_text(BOOT)
            env = dict(os.environ, MPLBACKEND="Agg", PYTHONUNBUFFERED="1")
            started = time.time()
            process = subprocess.Popen(
                [self.python, str(boot), str(script)], cwd=folder, env=env,
                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            with runs_lock:
                runs[run_id] = process

            # No Content-Length: the response ends when the connection closes,
            # which lets the page show output as it is produced.
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()
            try:
                while True:
                    chunk = os.read(process.stdout.fileno(), 65536)
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    self.wfile.flush()
                status = process.wait()
                self.wfile.write(f"\n{MARK}EXIT:{status}:{time.time() - started:.1f}\n".encode())
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass  # the tab went away; stop the run with it
            finally:
                kill(process)
                process.wait()
                with runs_lock:
                    runs.pop(run_id, None)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--python", default=None)
    parser.add_argument("--no-open", action="store_true")
    args = parser.parse_args()

    venv = REPO_ROOT / ".venv" / "bin" / "python"
    Handler.python = args.python or (str(venv) if venv.exists() else sys.executable)

    if not (HERE / "cards.js").exists():
        sys.exit("cards.js is missing; run: python3 textbook/flashcards/build_cards.py")

    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    server.daemon_threads = True
    url = f"http://localhost:{args.port}/"
    print(f"Study page: {url}\nRunning code with: {Handler.python}\nCtrl+C to stop.")
    if not args.no_open:
        threading.Timer(0.3, webbrowser.open, [url]).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print()
    finally:
        with runs_lock:
            for process in runs.values():
                kill(process)


if __name__ == "__main__":
    main()
