"""What EDK's load balancer does for a client that knows nothing of this server, for the benchmark run (D38): each
conversation is given its line of work. The agent harness (mini-swe-agent through litellm) sends plain Chat
Completions requests; this proxy adds `kv_scope` and `cache_salt` (one per conversation: the hash of its first two
messages, which are the task's and never change within a conversation) and forwards the request to the server over
TLS, unchanged otherwise, and the answer back unchanged. Nothing is kept or logged but a count.

    python3 kv_proxy.py <listen port> https://127.0.0.1:8100 <ca.crt> [listen address, default 127.0.0.1] [request log, JSON lines]

For agents that run inside task containers (Harbor's Pi agent), listen on Docker's bridge address (172.17.0.1): the
containers reach it, the network outside the HP does not.
"""
import hashlib
import os
import json
import ssl
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT, BASE, CA = int(sys.argv[1]), sys.argv[2], sys.argv[3]
BIND = sys.argv[4] if len(sys.argv) > 4 else "127.0.0.1"
LOG = open(sys.argv[5], "a") if len(sys.argv) > 5 else None
CTX = ssl.create_default_context(cafile=CA)
KEEP_CUT = os.environ.get("KEEP_CUT")
COUNT = {"requests": 0, "answers": {}}
LOCK = threading.Lock()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def _send(self, status, body, content_type="application/json"):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
        with LOCK:
            COUNT["requests"] += 1
            COUNT["answers"][status] = COUNT["answers"].get(status, 0) + 1

    def _relay(self, r, request=None):
        """A streamed answer is passed on as it arrives (keep-alives included), so a client sees the model working
        and never times out waiting; if the client goes, the server's connection is closed and the request ends."""
        self.send_response(r.status)
        self.send_header("Content-Type", r.headers.get("Content-Type"))
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        with LOCK:
            COUNT["requests"] += 1
            COUNT["answers"][r.status] = COUNT["answers"].get(r.status, 0) + 1
        tail = b""
        while True:
            chunk = r.read1(65536)
            if not chunk:
                break
            tail = (tail + chunk)[-4096:]
            self.wfile.write(chunk)
            self.wfile.flush()
        # A reply cut at its output limit: the body that drew it, kept whole (KEEP_CUT, a folder) so the prompt can be
        # replayed exactly, as the loop study needs (2026-12-01). Only bodies whose bound was the full output limit.
        if KEEP_CUT and request is not None and b'"finish_reason":"length"' in tail.replace(b" ", b""):
            if (request.get("max_completion_tokens") or request.get("max_tokens") or 0) >= 32768:
                name = f"{int(time.time() * 1000)}-{request.get('kv_scope', 'none')}.json"
                with open(os.path.join(KEEP_CUT, name), "w") as f:
                    json.dump(request, f)

    def do_GET(self):
        if self.path == "/proxy/count":
            return self._send(200, json.dumps(COUNT).encode())
        try:
            with urllib.request.urlopen(BASE + self.path, context=CTX, timeout=60) as r:
                self._send(r.status, r.read())
        except urllib.error.HTTPError as e:
            self._send(e.code, e.read())

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
        request = None
        if self.path.endswith("/chat/completions"):
            request = json.loads(body)
            head = json.dumps(request.get("messages", [])[:2], sort_keys=True).encode()
            scope = "swe-" + hashlib.sha256(head).hexdigest()[:24]
            request.setdefault("kv_scope", scope)
            request.setdefault("cache_salt", scope)
            body = json.dumps(request).encode()
            if LOG:
                # What the harness asked for, never what the conversation says: the evidence for attributing a fault.
                fields = {k: request.get(k) for k in ("max_tokens", "max_completion_tokens", "reasoning_effort",
                                                       "temperature", "top_p", "stream", "parallel_tool_calls",
                                                       "tool_choice", "stream_options")}
                record = {"t": time.time(), "scope": scope, **{k: v for k, v in fields.items() if v is not None},
                          "messages": len(request.get("messages", [])),
                          "roles": [m.get("role") for m in request.get("messages", [])][-3:],
                          "tools": len(request.get("tools") or []), "body_bytes": len(body),
                          "other_keys": sorted(set(request) - set(fields) - {"messages", "tools", "model", "kv_scope",
                                                                              "cache_salt"})}
                with LOCK:
                    LOG.write(json.dumps(record) + "\n")
                    LOG.flush()
        req = urllib.request.Request(BASE + self.path, body, {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, context=CTX, timeout=3600) as r:
                if r.headers.get("Content-Type", "").startswith("text/event-stream"):
                    self._relay(r, request if self.path.endswith("/chat/completions") else None)
                else:
                    self._send(r.status, r.read())
        except urllib.error.HTTPError as e:
            self._send(e.code, e.read())
        except Exception as e:  # noqa: BLE001
            self._send(502, json.dumps({"error": {"message": type(e).__name__, "type": "proxy"}}).encode())


if __name__ == "__main__":
    ThreadingHTTPServer((BIND, PORT), Handler).serve_forever()
