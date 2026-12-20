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
    # Seconds before the first byte of the answer: the peer generating.
    think = 0.0

    def log_message(self, *a):
        pass

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(n)
        PeerHandler.requests.append((self.command, self.path, dict(self.headers), body))
        stream = json.loads(body).get("stream")
        # As a real engine does: nothing goes out until generation starts.
        time.sleep(self.think)
        if stream:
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
    PeerHandler.think = 0.0
    server = ThreadingHTTPServer(("127.0.0.1", 0), PeerHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, server.server_address[1]


def start_thinking_peer(think):
    """A peer that takes `think` seconds to start answering; the connect
    timeout must not cut it, only the generation-scale one."""
    server, port = start_peer()
    PeerHandler.think = think
    return server, port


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

    def test_a_slow_whole_reply_outlives_the_connect_timeout(self):
        # A non-streamed reply writes its headers only after the whole
        # generation: a peer decoding ~4 s must still be relayed, where the
        # 3 s connect timeout used to cut it with a 503.
        self.assertLess(router_mod.CONNECT_SECONDS, 4.0)
        server, port = start_thinking_peer(4.0)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        r = router_mod.Router(FakeBrowser([peer_for(port)]), "qwen3.8-27b:4bit", False)
        seen = {"body": b""}
        r.forward(
            "POST",
            "/v1/chat/completions",
            {"Content-Type": "application/json"},
            b'{"messages":[]}',
            on_headers=lambda s, h: seen.update(status=s),
            on_chunk=lambda chunk: seen.update(body=seen["body"] + chunk),
            on_done=lambda err: seen.update(err=err),
        )
        self.assertEqual(seen["status"], 200)
        self.assertEqual(seen["body"], b'{"ok":true}')
        self.assertIsNone(seen["err"])

    def test_a_stream_whose_first_chunk_is_slow_still_relays(self):
        # The wait for headers is the wait for the first token: a streamed
        # reply that takes more than the connect timeout to start is relayed.
        self.assertLess(router_mod.CONNECT_SECONDS, 4.0)
        server, port = start_thinking_peer(4.0)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        r = router_mod.Router(FakeBrowser([peer_for(port)]), "qwen3.8-27b:4bit", False)
        chunks = []
        result = {}
        r.forward(
            "POST",
            "/v1/chat/completions",
            {"Content-Type": "application/json"},
            b'{"stream":true}',
            on_headers=lambda s, h: result.update(status=s),
            on_chunk=chunks.append,
            on_done=lambda e: result.update(err=e),
        )
        self.assertEqual(result["status"], 200)
        self.assertEqual(chunks, [b"data: chunk1\n\n", b"data: chunk2\n\n"])
        self.assertIsNone(result["err"])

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

    def test_a_failing_peer_is_passed_over_until_its_backoff_ends(self):
        peer = peer_for(8000)
        r = router_mod.Router(FakeBrowser([peer]), "qwen3.8-27b:4bit", False)
        self.assertEqual(r.peer(), peer)
        r._failed(peer)
        # Passed over now, and the message says it answered lately and failed,
        # not that it is asleep or off the network.
        self.assertIsNone(r.peer())
        self.assertIn("retried shortly", r.away())
        self.assertNotIn("asleep", r.away())
        # Its next wait doubles; an answer clears it.
        self.assertEqual(r._backoff[(peer.host, peer.port)][0], 1)
        r._failed(peer)
        self.assertEqual(r._backoff[(peer.host, peer.port)][0], 2)
        r._answered(peer)
        self.assertEqual(r.peer(), peer)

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

    def test_concurrent_forwards_each_get_their_own_reply_and_cancel(self):
        # Two clients forward at once, as connection workers do: each reads
        # its own stream to its end, and one client's cancel -- here from its
        # idle poll, as a disconnect does -- cuts only its own.
        server, port = start_peer()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        PeerHandler.delay = 1.0
        self.addCleanup(setattr, PeerHandler, "delay", 0.05)
        r = router_mod.Router(FakeBrowser([peer_for(port)]), "qwen3.8-27b:4bit", False)
        results = {}

        def run(name, leaves):
            chunks = []
            outcome = {"chunks": chunks}

            def idle():
                # What the relay's on_idle does for a client that is gone.
                if leaves and chunks:
                    raise ConnectionResetError

            r.forward(
                "POST",
                "/v1/chat/completions",
                {"Content-Type": "application/json"},
                b'{"stream":true}',
                on_headers=lambda s, h: outcome.update(status=s),
                on_chunk=chunks.append,
                on_done=lambda e: outcome.update(err=e),
                on_idle=idle,
            )
            results[name] = outcome

        patient = threading.Thread(target=run, args=("patient", False))
        leaver = threading.Thread(target=run, args=("leaver", True))
        patient.start()
        leaver.start()
        patient.join(5)
        leaver.join(5)
        self.assertFalse(patient.is_alive())
        self.assertFalse(leaver.is_alive())
        # The one that stayed read the whole stream, past its first chunk.
        self.assertEqual(
            results["patient"]["chunks"], [b"data: chunk1\n\n", b"data: chunk2\n\n"]
        )
        self.assertIsNone(results["patient"]["err"])
        # The one that left stopped after its first chunk, and only it did.
        self.assertEqual(results["leaver"]["chunks"], [b"data: chunk1\n\n"])
        self.assertEqual(results["leaver"]["err"], "cancelled")

    def test_a_closed_router_refuses_new_forwards(self):
        r = router_mod.Router(FakeBrowser([]), "qwen3.8-27b:4bit", False)
        r.close()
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
        self.assertEqual(ctx.exception.code, "server_shutdown")
