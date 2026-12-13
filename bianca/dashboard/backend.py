from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import islice
import json
import time
from pathlib import Path

from bianca.config import LLM_MODEL

HTML_FILE = Path("bianca", "dashboard", "index.html")
SCRIPT_FILE = Path("bianca", "dashboard", "script.js")
LOG_FILE = Path("bianca", "dashboard", "logs.txt")
STATE_FILE = Path("bianca", "dashboard", "state.json")
MODEL_FILE = Path("modelfiles", LLM_MODEL)
print(MODEL_FILE)
PORT = 8080

# HANDLE EVENTS WHEN LOGS OR STATE CHANGES
def _file_mtime_ns (path):
    try:
        return path.stat().st_mtime_ns
    except FileNotFoundError:
        return 0

def _watch_stamp():
    return (_file_mtime_ns(STATE_FILE), _file_mtime_ns(LOG_FILE))

def handle_events_stream(handler) -> None:
    """Stream Server-Sent Events whenever STATE_FILE or LOG_FILE changes."""
    handler.send_response(200)
    handler.send_header("Content-Type", "text/event-stream; charset=utf-8")
    handler.send_header("Cache-Control", "no-cache")
    handler.send_header("Connection", "keep-alive")
    handler.end_headers()

    last_stamp = _watch_stamp()
    last_ping = time.monotonic()

    try:
        while True:
            time.sleep(0.25)
            current_stamp = _watch_stamp()

            if current_stamp != last_stamp:
                last_stamp = current_stamp
                handler.wfile.write(b"data: refresh\n\n")
                handler.wfile.flush()
                last_ping = time.monotonic()

            elif time.monotonic() - last_ping >= 15.0:
                handler.wfile.write(b": ping\n\n")
                handler.wfile.flush()
                last_ping = time.monotonic()

    except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
        pass

# READING LAST 50 LINES OF LOGS
from collections import deque
import os
from pathlib import Path

def read_last_lines(path: Path, limit: int = 50, chunk_size: int = 4096) -> tuple[str, bool]:
    """
    Return (logs_text, has_more_lines) where `logs_text` is a single string
    of up to the last `limit` lines joined by '\n' without reading the whole
    file when it exceeds `limit` lines.
    """
    if limit <= 0 or not path.exists():
        return "", False

    with path.open("rb") as f:
        f.seek(0, os.SEEK_END)
        pos = f.tell()
        if pos == 0:
            return "", False

        newlines_needed = limit + 1
        newlines_found = 0
        chunks: list[bytes] = []

        while pos > 0 and newlines_found < newlines_needed:
            read_size = min(chunk_size, pos)
            pos -= read_size
            f.seek(pos, os.SEEK_SET)
            chunk = f.read(read_size)
            chunks.append(chunk)
            newlines_found += chunk.count(b"\n")

    has_more = newlines_found >= newlines_needed
    tail_bytes = b"".join(reversed(chunks))

    if has_more:
        idx = len(tail_bytes)
        for _ in range(newlines_needed):
            idx = tail_bytes.rfind(b"\n", 0, idx)
        tail_bytes = tail_bytes[idx + 1 :]

    text = tail_bytes.decode("utf-8", errors="replace")
    lines = deque(text.splitlines(), maxlen=limit)
    return "\n".join(lines), has_more

# ACTUALT BACKEND
class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/":
            if HTML_FILE.exists():
                html = HTML_FILE.read_text(encoding="utf-8", errors="replace")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                self.wfile.write(html.encode("utf-8"))
            else:
                self.send_response(404)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.end_headers()
                self.wfile.write(b"index.html not found.")

        elif self.path == "/events":
            handle_events_stream(self)

        elif self.path == "/script.js":
            if SCRIPT_FILE.exists():
                script = SCRIPT_FILE.read_text(encoding="utf-8", errors="replace")
                self.send_response(200)
                self.send_header("Content-Type", "application/javascript; charset=utf-8")
                self.end_headers()
                self.wfile.write(script.encode("utf-8"))
            else:
                self.send_response(404)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.end_headers()
                self.wfile.write(b"script.js not found.")

        elif self.path == "/api/logs":

            logs_text, has_more = read_last_lines(LOG_FILE, limit=50)
            if not logs_text:
                text = "No logs yet."
            elif has_more:
                text = "Earlier logs exist — open logs.txt to view full history.\n" + logs_text
            else:
                text = logs_text
            
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.end_headers()
            self.wfile.write(text.encode("utf-8"))

        elif self.path == "/api/state":
            if STATE_FILE.exists():
                try:
                    raw = STATE_FILE.read_text(encoding="utf-8")
                    # Validate that it's valid JSON before sending
                    json.loads(raw)
                    payload = raw
                except (OSError, json.JSONDecodeError):
                    payload = json.dumps({"status": "unavailable"})
            else:
                payload = json.dumps({"status": "offline"})

            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.end_headers()
            self.wfile.write(payload.encode("utf-8"))

        elif self.path == "/api/modelfile":
            text = (
                MODEL_FILE.read_text(encoding="utf-8", errors="replace")
                if MODEL_FILE.exists()
                else "No model file yet."
            )
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.end_headers()
            self.wfile.write(text.encode("utf-8"))

        else:
            self.send_response(404)
            self.end_headers()


if __name__ == "__main__":
    server = ThreadingHTTPServer(("0.0.0.0", PORT), Handler)
    print(f"Serving on http://0.0.0.0:{PORT}")
    server.serve_forever()