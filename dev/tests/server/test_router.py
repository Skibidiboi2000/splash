# dev/tests/server/test_router.py
import dataclasses
import json
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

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
    def test_forwards_a_whole_reply(self):
        server, port = start_peer()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        r = router_mod.Router(FakeBrowser([peer_for(port)]), "qwen3.8-27b:4bit")
        seen = {"body": b""}

        def on_chunk(chunk):
            seen["body"] += chunk

        r.forward(
            "POST",
            "/v1/chat/completions",
            {"Origin": "http://this:8000", "Content-Type": "application/json"},
            b'{"model":"an-alias","messages":[]}',
            to=peer_for(port),
            names=("an-alias",),
            on_headers=lambda s, h: seen.update(status=s, headers=h),
            on_chunk=on_chunk,
            on_done=lambda err: seen.update(err=err),
        )
        self.assertEqual(seen["status"], 200)
        self.assertEqual(seen["body"], b'{"ok":true}')
        self.assertIsNone(seen["err"])
        method, path, headers, body = PeerHandler.requests[-1]
        # The peer knows the model by its own name, and not this server's page.
        self.assertEqual(
            json.loads(body), {"model": "qwen3.8-27b:4bit", "messages": []}
        )
        self.assertNotIn("Origin", headers)

    def test_credentials_go_to_a_peer_named_by_address_alone(self):
        server, port = start_peer()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        secrets = {"authorization": "Bearer k", "X-API-Key": "k", "Cookie": "k"}
        for named in (False, True):
            peer = dataclasses.replace(peer_for(port), named=named)
            r = router_mod.Router(FakeBrowser([peer]), "qwen3.8-27b:4bit")
            r.forward(
                "POST",
                "/v1/chat/completions",
                secrets,
                b"{}",
                to=peer,
                on_headers=lambda s, h: None,
                on_chunk=lambda b: None,
                on_done=lambda e: None,
            )
            sent = {k.lower() for k in PeerHandler.requests[-1][2]}
            self.assertEqual({k.lower() for k in secrets} <= sent, named)
            self.assertEqual({k.lower() for k in secrets} & sent != set(), named)

    def test_a_whole_reply_is_held_within_a_bound(self):
        server, port = start_peer()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        r = router_mod.Router(FakeBrowser([peer_for(port)]), "qwen3.8-27b:4bit")
        ended = []
        with mock.patch.object(router_mod, "WHOLE_REPLY_BYTES", 4):
            r.forward(
                "POST",
                "/v1/chat/completions",
                {},
                b"{}",
                to=peer_for(port),
                on_headers=lambda s, h: None,
                on_chunk=lambda b: None,
                on_done=ended.append,
            )
        self.assertIn("larger than the relay holds", ended[0])

    def test_forwards_a_stream_chunk_by_chunk(self):
        server, port = start_peer()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        r = router_mod.Router(FakeBrowser([peer_for(port)]), "qwen3.8-27b:4bit")
        chunks = []
        done = threading.Event()
        r.forward(
            "POST",
            "/v1/chat/completions",
            {"Content-Type": "application/json"},
            b'{"stream":true}',
            to=peer_for(port),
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
        r = router_mod.Router(FakeBrowser([peer_for(port)]), "qwen3.8-27b:4bit")
        seen = {"body": b""}
        r.forward(
            "POST",
            "/v1/chat/completions",
            {"Content-Type": "application/json"},
            b'{"messages":[]}',
            to=peer_for(port),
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
        r = router_mod.Router(FakeBrowser([peer_for(port)]), "qwen3.8-27b:4bit")
        chunks = []
        result = {}
        r.forward(
            "POST",
            "/v1/chat/completions",
            {"Content-Type": "application/json"},
            b'{"stream":true}',
            to=peer_for(port),
            on_headers=lambda s, h: result.update(status=s),
            on_chunk=chunks.append,
            on_done=lambda e: result.update(err=e),
        )
        self.assertEqual(result["status"], 200)
        self.assertEqual(chunks, [b"data: chunk1\n\n", b"data: chunk2\n\n"])
        self.assertIsNone(result["err"])

    def test_a_peer_that_is_gone_fails_the_forward_and_is_passed_over(self):
        server, port = start_peer()
        server.shutdown()
        server.server_close()
        r = router_mod.Router(FakeBrowser([peer_for(port)]), "qwen3.8-27b:4bit")
        with self.assertRaises(router_mod.PeerFailed):
            r.forward(
                "POST",
                "/v1/chat/completions",
                {},
                b"{}",
                to=r.peer(),
                on_headers=lambda s, h: None,
                on_chunk=lambda b: None,
                on_done=lambda e: None,
            )
        self.assertIsNone(r.peer())

    def test_a_reply_that_does_not_begin_by_the_deadline_is_a_504(self):
        server, port = start_thinking_peer(2.0)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        peer = peer_for(port)
        r = router_mod.Router(FakeBrowser([peer]), "qwen3.8-27b:4bit")
        started = time.monotonic()
        with self.assertRaises(APIError) as ctx:
            r.forward(
                "POST",
                "/v1/chat/completions",
                {},
                b"{}",
                to=peer,
                deadline=started + 0.3,
                on_headers=lambda s, h: None,
                on_chunk=lambda b: None,
                on_done=lambda e: None,
            )
        self.assertEqual(ctx.exception.status, 504)
        self.assertLess(time.monotonic() - started, 1.5)
        self.assertEqual(r.peer(), peer)

    def test_a_stream_ends_at_the_deadline(self):
        server, port = start_peer()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        PeerHandler.delay = 2.0
        self.addCleanup(setattr, PeerHandler, "delay", 0.05)
        r = router_mod.Router(FakeBrowser([peer_for(port)]), "qwen3.8-27b:4bit")
        started = time.monotonic()
        ended = []
        r.forward(
            "POST",
            "/v1/chat/completions",
            {},
            b'{"stream":true}',
            to=peer_for(port),
            deadline=started + 0.4,
            on_headers=lambda s, h: None,
            on_chunk=lambda b: None,
            on_done=ended.append,
        )
        self.assertEqual(ended, [router_mod.TIMED_OUT])
        self.assertLess(time.monotonic() - started, 1.5)

    def test_headers_that_trickle_in_end_at_the_deadline(self):
        import socket

        listener = socket.create_server(("127.0.0.1", 0))
        self.addCleanup(listener.close)

        def peer():
            connection, _ = listener.accept()
            connection.recv(65536)
            try:
                for byte in b"HTTP/1.1 200 OK\r\nX: " + b"x" * 60:
                    connection.sendall(bytes([byte]))
                    time.sleep(0.05)
            except OSError:
                pass
            connection.close()

        threading.Thread(target=peer, daemon=True).start()
        slow = peer_for(listener.getsockname()[1])
        r = router_mod.Router(FakeBrowser([slow]), "qwen3.8-27b:4bit")
        started = time.monotonic()
        with self.assertRaises(APIError) as ctx:
            r.forward(
                "POST",
                "/v1/chat/completions",
                {},
                b"{}",
                to=slow,
                deadline=started + 0.4,
                on_headers=lambda s, h: None,
                on_chunk=lambda b: None,
                on_done=lambda e: None,
            )
        self.assertEqual(ctx.exception.status, 504)
        self.assertLess(time.monotonic() - started, 2)

    def test_a_steady_stream_ends_at_the_deadline_too(self):
        import socket

        listener = socket.create_server(("127.0.0.1", 0))
        self.addCleanup(listener.close)

        def peer():
            connection, _ = listener.accept()
            connection.recv(65536)
            connection.sendall(
                b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n"
            )
            try:
                for _ in range(1500):
                    connection.sendall(b"data: x\n\n")
                    time.sleep(0.002)
            except OSError:
                pass
            connection.close()

        threading.Thread(target=peer, daemon=True).start()
        steady = peer_for(listener.getsockname()[1])
        r = router_mod.Router(FakeBrowser([steady]), "qwen3.8-27b:4bit")
        started = time.monotonic()
        ended = []
        r.forward(
            "POST",
            "/v1/chat/completions",
            {},
            b"{}",
            to=steady,
            deadline=started + 0.4,
            on_headers=lambda s, h: None,
            on_chunk=lambda b: None,
            on_done=ended.append,
        )
        self.assertEqual(ended, [router_mod.TIMED_OUT])
        self.assertLess(time.monotonic() - started, 1.5)

    def test_a_peer_that_never_answers_is_a_failed_one(self):
        # With no deadline of the request's own, and as a dead Mac's connection
        # ends, by its keepalives.
        server, port = start_thinking_peer(2.0)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        dead = OSError(60, "Operation timed out")
        self.assertIsInstance(dead, TimeoutError)
        for patch, deadline in (
            (mock.patch.object(router_mod, "WHOLE_REPLY_SECONDS", 0.3), {}),
            (
                mock.patch.object(
                    router_mod.http.client.HTTPConnection,
                    "getresponse",
                    side_effect=dead,
                ),
                {"deadline": time.monotonic() + 60},
            ),
        ):
            r = router_mod.Router(FakeBrowser([peer_for(port)]), "qwen3.8-27b:4bit")
            with patch, self.assertRaises(router_mod.PeerFailed) as ctx:
                r.forward(
                    "POST",
                    "/v1/chat/completions",
                    {},
                    b"{}",
                    to=peer_for(port),
                    on_headers=lambda s, h: None,
                    on_chunk=lambda b: None,
                    on_done=lambda e: None,
                    **deadline,
                )
            self.assertTrue(ctx.exception.fault)
            self.assertIsNone(r.peer())

    def test_a_failing_peer_is_passed_over_until_its_backoff_ends(self):
        peer = peer_for(8000)
        r = router_mod.Router(FakeBrowser([peer]), "qwen3.8-27b:4bit")
        self.assertEqual(r.peer(), peer)
        r._failed(peer)
        # Passed over now.
        self.assertIsNone(r.peer())
        # Its next wait doubles; an answer clears it.
        self.assertEqual(r._backoff[(peer.host, peer.port)][0], 1)
        r._failed(peer)
        self.assertEqual(r._backoff[(peer.host, peer.port)][0], 2)
        r._answered(peer)
        self.assertEqual(r.peer(), peer)

    def test_closing_cuts_the_peer_stream_and_says_so(self):
        server, port = start_peer()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        PeerHandler.delay = 1.0
        self.addCleanup(setattr, PeerHandler, "delay", 0.05)
        r = router_mod.Router(FakeBrowser([peer_for(port)]), "qwen3.8-27b:4bit")
        chunks = []
        result = {}

        def idle():
            if chunks:
                r.cancel()  # as close() does

        r.forward(
            "POST",
            "/v1/chat/completions",
            {"Content-Type": "application/json"},
            b'{"stream":true}',
            to=peer_for(port),
            on_headers=lambda s, h: result.update(status=s),
            on_chunk=chunks.append,
            on_done=lambda e: result.update(err=e),
            on_idle=idle,
        )
        self.assertEqual(result["status"], 200)
        self.assertEqual(chunks, [b"data: chunk1\n\n"])
        self.assertEqual(result["err"], router_mod.SHUTTING_DOWN)

    def test_concurrent_forwards_each_get_their_own_reply_and_cancel(self):
        # Two clients forward at once, as connection workers do: each reads
        # its own stream to its end, and one client's cancel -- here from its
        # idle poll, as a disconnect does -- cuts only its own.
        server, port = start_peer()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        PeerHandler.delay = 1.0
        self.addCleanup(setattr, PeerHandler, "delay", 0.05)
        r = router_mod.Router(FakeBrowser([peer_for(port)]), "qwen3.8-27b:4bit")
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
                to=peer_for(port),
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

    def test_a_stopping_router_refuses_new_forwards(self):
        for stop in (lambda r: r.drain(0), lambda r: r.close()):
            r = router_mod.Router(FakeBrowser([]), "qwen3.8-27b:4bit")
            stop(r)
            with self.assertRaises(APIError) as ctx:
                r.forward(
                    "POST",
                    "/v1/chat/completions",
                    {},
                    b"{}",
                    to=peer_for(8000),
                    on_headers=lambda s, h: None,
                    on_chunk=lambda b: None,
                    on_done=lambda e: None,
                )
            self.assertEqual(ctx.exception.code, "server_shutdown")
