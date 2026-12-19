# dev/tests/server/test_router.py
import json
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from server import cluster
from server import router as router_mod
from server.errors import APIError


class PeerHandler(BaseHTTPRequestHandler):
    requests = []
    delay = 0.05

    def log_message(self, *a):
        pass

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(n)
        PeerHandler.requests.append((self.command, self.path, dict(self.headers), body))
        if json.loads(body).get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(b"data: chunk1\n\n")
            self.wfile.flush()
            time.sleep(self.delay)
            try:
                self.wfile.write(b"data: chunk2\n\n")
            except OSError:
                # The client cancelled: nothing more to send.
                pass
            return
        data = b'{"ok":true}'
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def start_peer():
    PeerHandler.requests.clear()
    server = ThreadingHTTPServer(("127.0.0.1", 0), PeerHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, server.server_address[1]


class FakeBrowser:
    def __init__(self, peers):
        self._peers = peers

    def peers(self):
        return list(self._peers)


def peer_for(port):
    return cluster.PeerInfo(
        id="p",
        name="Other",
        model="qwen3.8-27b:4bit",
        whole=True,
        host="127.0.0.1",
        port=port,
        rtt_ms=1.0,
        link="this Mac",
    )


class RouterTests(unittest.TestCase):
    def test_forwards_a_whole_reply_with_credentials(self):
        server, port = start_peer()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        r = router_mod.Router(FakeBrowser([peer_for(port)]), "qwen3.8-27b:4bit", False)
        seen = {"body": b""}

        def on_chunk(chunk):
            seen["body"] += chunk

        r.forward(
            "POST",
            "/v1/chat/completions",
            {"Authorization": "Bearer k", "Content-Type": "application/json"},
            b'{"model":"qwen3.8-27b:4bit","messages":[]}',
            on_headers=lambda s, h: seen.update(status=s, headers=h),
            on_chunk=on_chunk,
            on_done=lambda err: seen.update(err=err),
        )
        self.assertEqual(seen["status"], 200)
        self.assertEqual(seen["body"], b'{"ok":true}')
        self.assertIsNone(seen["err"])
        method, path, headers, body = PeerHandler.requests[-1]
        self.assertEqual(headers.get("Authorization"), "Bearer k")

    def test_forwards_a_stream_chunk_by_chunk(self):
        server, port = start_peer()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        r = router_mod.Router(FakeBrowser([peer_for(port)]), "qwen3.8-27b:4bit", False)
        chunks = []
        done = threading.Event()
        r.forward(
            "POST",
            "/v1/chat/completions",
            {"Content-Type": "application/json"},
            b'{"stream":true}',
            on_headers=lambda s, h: None,
            on_chunk=chunks.append,
            on_done=lambda e: done.set(),
        )
        self.assertTrue(done.wait(2))
        self.assertEqual(chunks, [b"data: chunk1\n\n", b"data: chunk2\n\n"])

    def test_no_peer_raises_503_with_api_error_shape(self):
        r = router_mod.Router(FakeBrowser([]), "qwen3.8-27b:4bit", False)
        with self.assertRaises(APIError) as ctx:
            r.forward(
                "POST",
                "/v1/chat/completions",
                {},
                b"{}",
                on_headers=lambda s, h: None,
                on_chunk=lambda b: None,
                on_done=lambda e: None,
            )
        self.assertEqual(ctx.exception.status, 503)
        self.assertEqual(ctx.exception.retry_after, 10)

    def test_away_message_names_the_model_and_what_to_do(self):
        r = router_mod.Router(FakeBrowser([]), "qwen3.8-27b:4bit", False)
        self.assertIn("qwen3.8-27b", r.away())
        self.assertIn("--local", r.away())

    def test_cancel_closes_the_peer_stream(self):
        server, port = start_peer()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        PeerHandler.delay = 1.0
        self.addCleanup(setattr, PeerHandler, "delay", 0.05)
        r = router_mod.Router(FakeBrowser([peer_for(port)]), "qwen3.8-27b:4bit", False)
        chunks = []
        result = {}

        def idle():
            if chunks:
                r.cancel()

        r.forward(
            "POST",
            "/v1/chat/completions",
            {"Content-Type": "application/json"},
            b'{"stream":true}',
            on_headers=lambda s, h: result.update(status=s),
            on_chunk=chunks.append,
            on_done=lambda e: result.update(err=e),
            on_idle=idle,
        )
        self.assertEqual(result["status"], 200)
        self.assertEqual(chunks, [b"data: chunk1\n\n"])
        self.assertEqual(result["err"], "cancelled")
