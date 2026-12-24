import json
import threading
import time
from unittest import mock

from dev.tests.native_peer import status_event
from dev.tests.server_fixtures import (
    FakeRuntime,
    HarnessTestCase,
    Plan,
    anthropic_body,
    chat_body,
    responses_body,
)
from server import cluster
from server import router as router_mod
from server import server as api
from server.errors import QUARANTINED


class _Fixed:
    def __init__(self, peers):
        self._p = peers

    def peers(self):
        return list(self._p)


class ClusterRouteTests(HarnessTestCase):
    def test_get_cluster_describes_this_server(self):
        harness = self.harness(advertise=True)
        status, ctype, payload = harness.request("GET", "/cluster")
        self.assertEqual(status, 200)
        body = json.loads(payload)
        self.assertEqual(body["proto"], 1)
        self.assertEqual(body["model"], "test-model")
        self.assertEqual(body["port"], harness.server.server_port)
        self.assertIn("id", body)
        self.assertTrue(body["whole"])

    def test_get_cluster_is_public_without_api_key(self):
        harness = self.harness(api_key="secret", advertise=True)
        status, _, payload = harness.request("GET", "/cluster")
        self.assertEqual(status, 200, payload)

    def test_a_server_not_asked_to_advertise_does_not_answer_cluster(self):
        harness = self.harness()
        status, _, _ = harness.request("GET", "/cluster")
        self.assertEqual(status, 404)

    def test_status_reports_a_cluster_section(self):
        harness = self.harness()
        status, _, payload = harness.request("GET", "/status")
        self.assertEqual(status, 200)
        self.assertIn("cluster", json.loads(payload))

    def test_cluster_parses_back_with_parse_cluster(self):
        harness = self.harness(advertise=True)
        _, _, payload = harness.request("GET", "/cluster")
        parsed = cluster.parse_cluster(payload)
        self.assertIsNotNone(parsed)
        self.assertEqual(parsed.id, harness.server.instance_id)

    def test_a_streamed_engine_is_not_whole(self):
        runtime = FakeRuntime()
        runtime.status_event = status_event(
            streamed_experts={"shrinks": 0, "regrows": 0}
        )
        harness = self.harness(runtime, advertise=True)
        status, _, payload = harness.request("GET", "/cluster")
        self.assertEqual(status, 200)
        self.assertIs(json.loads(payload)["whole"], False)

    def test_an_attached_router_reports_what_it_routes_to(self):
        info = cluster.PeerInfo(
            id="p1",
            name="OtherMac",
            model="test-model",
            whole=True,
            host="10.0.0.2",
            port=8000,
            tok_s=42.0,
            rtt_ms=1.0,
        )
        router = router_mod.Router(_Fixed([info]), "test-model")
        self.addCleanup(router.close)
        harness = self.harness(router=router, advertise=True)
        # The last peer is picked by the forwarding of a request; /cluster
        # reports this Mac's own record as routed once one is.
        router.peer()
        _, _, payload = harness.request("GET", "/cluster")
        body = json.loads(payload)
        self.assertIs(body["whole"], False)
        self.assertEqual(body["routes_to"], "OtherMac")
        self.assertEqual(body["tok_s"], 42.0)


class AdvertisesTests(HarnessTestCase):
    def test_other_macs_hear_of_a_server_that_asks_and_is_reachable(self):
        from dev.tests.server_fixtures import main_args

        for host, asked, expected in (
            ("0.0.0.0", {}, False),
            ("0.0.0.0", {"advertise": True}, True),
            ("192.168.1.5", {"advertise": True}, True),
            ("0.0.0.0", {"stage": True}, True),
            ("0.0.0.0", {"split": "10.55.0.2:9330"}, True),
            ("0.0.0.0", {"cluster_route": True}, False),
            ("127.0.0.1", {"advertise": True}, False),
            ("localhost", {"advertise": True}, False),
            ("::1", {"split": "10.55.0.2:9330"}, False),
            ("unix:/tmp/s", {"advertise": True}, False),
        ):
            with self.subTest(host=host, asked=asked):
                self.assertIs(api._advertises(main_args(host=host, **asked)), expected)


class ClusterStartupTests(HarnessTestCase):
    def server(self, whole=True, port=8000):
        info = cluster.PeerInfo(
            proto=cluster.PROTO,
            id="me",
            name="ThisMac",
            chip="Apple M5 Max",
            ram_gb=128,
            model="test-model",
            whole=whole,
            host="127.0.0.1",
            port=port,
            link="this Mac",
        )
        return mock.Mock(server_port=port, cluster_info=mock.Mock(return_value=info))

    def whole_peer(self, port=8001):
        return cluster.PeerInfo(
            proto=cluster.PROTO,
            id="p1",
            name="OtherMac",
            chip="Apple M5 Pro",
            ram_gb=48,
            model="test-model",
            whole=True,
            host="127.0.0.1",
            port=port,
            rtt_ms=1.0,
        )

    def start(self, args, server, peers=(), browser=None):
        browser = browser or mock.MagicMock()
        browser.peers.return_value = list(peers)
        with (
            mock.patch.dict("os.environ"),
            mock.patch.object(
                api.discovery, "Browser", return_value=browser
            ) as browser_type,
            mock.patch.object(api.discovery, "Advertiser") as advertiser_type,
            mock.patch.object(api.discovery, "named_peers", return_value=[]),
        ):
            advertiser, router = api._start_cluster(args, server)
        self.addCleanup(lambda: router is not None and router.close())
        return advertiser, router, advertiser_type, browser_type

    def test_bonjour_runs_only_for_a_server_that_advertises(self):
        from dev.tests.server_fixtures import main_args

        for advertise in (True, False):
            with self.subTest(advertise=advertise):
                advertiser, _, advertiser_type, _ = self.start(
                    main_args(host="0.0.0.0", advertise=advertise), self.server()
                )
                self.assertEqual(advertiser_type.called, advertise)
                self.assertEqual(advertiser is not None, advertise)

    def test_routes_only_where_asked_to(self):
        from dev.tests.server_fixtures import main_args

        for whole in (True, False):
            for asked in (True, False):
                with self.subTest(whole=whole, asked=asked):
                    server = self.server(whole=whole)
                    _, router, _, browser_type = self.start(
                        main_args(cluster_route=asked), server, [self.whole_peer()]
                    )
                    self.assertEqual(router is not None, asked)
                    self.assertIs(server.router, router)
                    self.assertEqual(browser_type.called, asked)


class ClusterRoutingTests(HarnessTestCase):
    def peer_harness(self, runtime=None):
        peer = self.harness(runtime, advertise=True)
        _, _, payload = peer.request("GET", "/cluster")
        info = cluster.parse_cluster(payload)
        info.host, info.port = "127.0.0.1", peer.server.server_port
        info.rtt_ms = 0.5
        return peer, info

    def test_forwarding_router_relays_to_a_peer(self):
        # A peer server (a Harness with FakeRuntime) and a front server whose
        # Router points at the peer's cluster record.
        _, info = self.peer_harness()
        front = self.harness(router=router_mod.Router(_Fixed([info]), "test-model"))
        status, ctype, body = front.request(
            "POST",
            "/v1/chat/completions",
            {
                "model": "test-model",
                "messages": [{"role": "user", "content": "hi"}],
                "temperature": 0,
            },
        )
        self.assertEqual(status, 200, body)
        self.assertIn(b"choices", body)

    def test_a_server_that_routes_serves_while_no_peer_answers(self):
        front = self.harness(router=router_mod.Router(_Fixed([]), "test-model"))
        status, _, body = front.request(
            "POST",
            "/v1/chat/completions",
            {
                "model": "test-model",
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        self.assertEqual(status, 200, body)
        self.assertEqual(len(front.backend.runtime.requests), 1)
        # No other server routes to it, so that no request is sent around.
        self.assertFalse(front.server.cluster_info().whole)

    def test_a_peer_that_does_not_serve_a_request_leaves_it_to_this_server(self):
        # A peer behind another API key, one that is a split's stage, one whose
        # engine fails, and one that is gone.
        for answer in (401, 421, 500, 504, None):
            with self.subTest(answer=answer):
                peer, info = self.peer_harness()
                if answer is None:
                    info.port = 1
                front = self.harness(
                    router=router_mod.Router(_Fixed([info]), "test-model")
                )
                with mock.patch.object(
                    front.server.RequestHandlerClass,
                    "_generate",
                    autospec=True,
                    side_effect=self.refusing(peer, answer),
                ):
                    status, _, body = front.request(
                        "POST",
                        "/v1/chat/completions",
                        {
                            "model": "test-model",
                            "messages": [{"role": "user", "content": "hi"}],
                        },
                    )
                self.assertEqual(status, 200, body)
                self.assertEqual(len(front.backend.runtime.requests), 1)
                self.assertEqual(len(peer.backend.runtime.requests), 0)
                # It is passed over for a while, but where the request alone
                # ran out of the peer's time.
                self.assertEqual(front.server.router.peer() is None, answer != 504)

    def refusing(self, peer, status, message="refused"):
        """The handler's _generate, which on `peer` answers `status`."""
        generate = peer.server.RequestHandlerClass._generate

        def answer(handler, *arguments):
            if handler.server is peer.server:
                raise api.APIError(status, message, "refused")
            return generate(handler, *arguments)

        return answer

    def test_a_request_the_peer_refuses_is_this_servers_to_judge(self):
        peer, info = self.peer_harness()
        front = self.harness(router=router_mod.Router(_Fixed([info]), "test-model"))
        for body in ({"model": "test-model"}, {"model": "no-such-model"}):
            status, _, answer = front.request("POST", "/v1/chat/completions", body)
            self.assertIn(status, (400, 404), answer)
        self.assertEqual(front.backend.runtime.requests, [])
        # A prompt past the peer's context fits this server's.
        with mock.patch.object(
            front.server.RequestHandlerClass,
            "_generate",
            autospec=True,
            side_effect=self.refusing(peer, 400),
        ):
            status, _, answer = front.request(
                "POST", "/v1/chat/completions", chat_body()
            )
        self.assertEqual(status, 200, answer)
        self.assertEqual(len(front.backend.runtime.requests), 1)
        # The peer did nothing wrong.
        self.assertIsNotNone(front.server.router.peer())

    def test_a_request_that_stopped_the_peers_engine_does_not_reach_this_one(self):
        peer, info = self.peer_harness()
        front = self.harness(router=router_mod.Router(_Fixed([info]), "test-model"))
        with mock.patch.object(
            front.server.RequestHandlerClass,
            "_generate",
            autospec=True,
            side_effect=self.refusing(peer, 400, QUARANTINED),
        ):
            for path, body in (
                ("/v1/chat/completions", chat_body()),
                ("/v1/messages", anthropic_body()),
            ):
                status, _, answer = front.request("POST", path, body)
                self.assertEqual(status, 400)
                self.assertIn(QUARANTINED.encode(), answer)
        self.assertEqual(front.backend.runtime.requests, [])

    def test_this_macs_own_settings_are_never_a_peers(self):
        _, info = self.peer_harness()
        front = self.harness(router=router_mod.Router(_Fixed([info]), "test-model"))
        with mock.patch.object(front.server.router, "forward") as forward:
            front.request("POST", "/v1/gpu-share", {"percent": 80})
            front.request("POST", "/v1/memory/release", {})
            front.request("GET", "/v1/models")
        forward.assert_not_called()

    def test_a_stream_past_the_request_timeout_says_so_in_each_dialect(self):
        for path, body, code in (
            ("/v1/chat/completions", chat_body(stream=True), b"request_timeout"),
            ("/v1/responses", responses_body(stream=True), b"request_timeout"),
            ("/v1/messages", anthropic_body(stream=True), b"timed out"),
        ):
            with self.subTest(path=path):
                _, info = self.peer_harness(FakeRuntime(Plan([[4]], delay=60)))
                router = router_mod.Router(_Fixed([info]), "test-model")
                self.addCleanup(router.close)
                front = self.harness(router=router)
                front.app.request_timeout = 0.5
                handler = front.server.RequestHandlerClass
                with mock.patch.object(handler, "abort_connection"):
                    status, _, answer = front.request("POST", path, body)
                self.assertEqual(status, 200)
                self.assertIn(code, answer)
                self.assertNotIn(b"stopped answering", answer)

    def test_a_keepalive_never_lands_inside_an_event(self):
        import socket

        listener = socket.create_server(("127.0.0.1", 0))
        self.addCleanup(listener.close)

        def peer():
            connection, _ = listener.accept()
            request = b""
            while not request.endswith(b"}") and (piece := connection.recv(65536)):
                request += piece
            connection.sendall(
                b'HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\ndata: {"a":'
            )
            time.sleep(0.6)
            connection.sendall(b"1}\n\n")
            time.sleep(0.6)
            connection.close()

        threading.Thread(target=peer, daemon=True).start()
        _, info = self.peer_harness()
        info.port = listener.getsockname()[1]
        front = self.harness(router=router_mod.Router(_Fixed([info]), "test-model"))
        with mock.patch.object(api, "SSE_KEEPALIVE_SECONDS", 0.2):
            _, _, answer = front.request(
                "POST", "/v1/chat/completions", chat_body(stream=True)
            )
        self.assertTrue(answer.startswith(b'data: {"a":1}\n\n'), answer)
        self.assertIn(b": splash-keepalive\n\n", answer)

    def test_a_stream_a_stop_cuts_says_so(self):
        peer, info = self.peer_harness(FakeRuntime(Plan([[4]], delay=60)))
        router = router_mod.Router(_Fixed([info]), "test-model")
        front = self.harness(router=router)

        def stop():
            while not peer.backend.runtime.requests:
                time.sleep(0.01)
            time.sleep(0.2)
            router.close()

        threading.Thread(target=stop, daemon=True).start()
        with mock.patch.object(front.server.RequestHandlerClass, "abort_connection"):
            _, _, answer = front.request(
                "POST", "/v1/chat/completions", chat_body(stream=True)
            )
        self.assertIn(b"server_shutdown", answer)

    def test_a_response_stored_here_is_continued_here(self):
        peer, info = self.peer_harness()
        peers = _Fixed([])
        front = self.harness(router=router_mod.Router(peers, "test-model"))
        _, _, first = front.request("POST", "/v1/responses", responses_body())
        stored = json.loads(first)["id"]
        peers._p.append(info)
        status, _, body = front.request("GET", f"/v1/responses/{stored}")
        self.assertEqual(status, 200, body)
        status, _, body = front.request(
            "POST", "/v1/responses", responses_body(previous_response_id=stored)
        )
        self.assertEqual(status, 200, body)
        self.assertEqual(len(front.backend.runtime.requests), 2)
        self.assertEqual(peer.backend.runtime.requests, [])

    def test_a_peers_malformed_reply_does_not_reach_the_console(self):
        import socket

        listener = socket.create_server(("127.0.0.1", 0))
        self.addCleanup(listener.close)

        def peer():
            connection, _ = listener.accept()
            connection.recv(65536)
            connection.sendall(b"\x1b]0;pwn\x07\x1b[2J\r\n\r\n")
            connection.close()

        threading.Thread(target=peer, daemon=True).start()
        _, info = self.peer_harness()
        info.port = listener.getsockname()[1]
        front = self.harness(router=router_mod.Router(_Fixed([info]), "test-model"))
        with mock.patch.object(api, "print_status") as console:
            status, _, body = front.request("POST", "/v1/chat/completions", chat_body())
        self.assertEqual(status, 200, body)
        (line,) = [c.args[0] for c in console.call_args_list if "Cluster" in c.args[0]]
        self.assertIn("(BadStatusLine)", line)
        self.assertTrue(line.isprintable())

    def test_a_relayed_request_is_measured_once(self):
        def counts(harness):
            stages = harness.server.status()["latency"]
            return [stages[stage]["count"] for stage in ("upload", "http_request")]

        for answers in (True, False):
            with self.subTest(answers=answers):
                _, info = self.peer_harness()
                if not answers:
                    info.port = 1
                front = self.harness(
                    router=router_mod.Router(_Fixed([info]), "test-model")
                )
                front.request("POST", "/v1/chat/completions", chat_body())
                deadline = time.monotonic() + 2
                while counts(front) != [1, 1] and time.monotonic() < deadline:
                    time.sleep(0.01)
                self.assertEqual(counts(front), [1, 1])

    def test_a_stopping_server_lets_a_relayed_request_finish(self):
        peer, info = self.peer_harness(FakeRuntime(Plan([[4]], delay=0.5)))
        router = router_mod.Router(_Fixed([info]), "test-model")
        self.addCleanup(router.close)
        front = self.harness(router=router)
        answers = []
        client = threading.Thread(
            target=lambda: answers.append(
                front.request("POST", "/v1/chat/completions", chat_body())
            )
        )
        client.start()
        deadline = time.monotonic() + 3
        while not peer.backend.runtime.requests and time.monotonic() < deadline:
            time.sleep(0.01)
        stopping = mock.Mock(router=router)
        stopped = threading.Event()
        stopping.serve_forever.side_effect = lambda: stopped.wait(5)
        stopping.shutdown.side_effect = stopped.set
        api._drain(stopping, front.backend, 5)
        self.assertTrue(stopped.is_set())
        self.assertEqual(router.drain(0), 0)
        client.join(3)
        self.assertEqual(answers[0][0], 200, answers)

    def test_a_server_that_routes_answers_to_its_own_names(self):
        peer, info = self.peer_harness()
        front = self.harness(router=router_mod.Router(_Fixed([info]), "test-model"))
        front.app.model_names = ("alias", "test-model")
        self.assertEqual(front.request("GET", "/v1/models/alias")[0], 200)
        status, _, body = front.request(
            "POST",
            "/v1/chat/completions",
            {"model": "alias", "messages": [{"role": "user", "content": "hi"}]},
        )
        self.assertEqual(status, 200, body)
        self.assertEqual(len(peer.backend.runtime.requests), 1)

    def test_a_drain_waits_for_a_relayed_request_and_sends_none_on(self):
        peer, info = self.peer_harness(FakeRuntime(Plan([[4]], delay=0.5)))
        router = router_mod.Router(_Fixed([info]), "test-model")
        self.addCleanup(router.close)
        front = self.harness(router=router)
        request = {
            "model": "test-model",
            "messages": [{"role": "user", "content": "hi"}],
        }
        answers = []
        client = threading.Thread(
            target=lambda: answers.append(
                front.request("POST", "/v1/chat/completions", request)
            )
        )
        client.start()
        deadline = time.monotonic() + 3
        while not peer.backend.runtime.requests and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertEqual(router.drain(0), 1)
        self.assertIsNone(router.peer())
        self.assertEqual(router.drain(5), 0)
        client.join(3)
        self.assertEqual(answers[0][0], 200, answers)

    def test_memory_release_stays_local(self):
        # /v1/memory/release is this Mac's, never a peer's.
        peer, info = self.peer_harness()
        front = self.harness(router=router_mod.Router(_Fixed([info]), "test-model"))
        status, _, body = front.request("POST", "/v1/memory/release", {})
        # It ran here: the fake engine answers it, not the peer.
        self.assertNotIn(b"choices", body)
        self.assertEqual(len(peer.backend.runtime.requests), 0)
        self.assertIn(status, (200, 409))

    def test_streaming_request_is_relayed_as_event_stream(self):
        _, info = self.peer_harness()
        front = self.harness(router=router_mod.Router(_Fixed([info]), "test-model"))
        status, ctype, body = front.request(
            "POST",
            "/v1/chat/completions",
            {
                "model": "test-model",
                "stream": True,
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        self.assertEqual(status, 200, body)
        self.assertIn("text/event-stream", ctype)
        self.assertIn(b"data:", body)

    def test_streaming_disconnect_cancels_the_peer_request(self):
        import http.client

        # A peer that would generate for a minute after its first token.
        peer, info = self.peer_harness(FakeRuntime(Plan([[4]], delay=60)))
        router = router_mod.Router(_Fixed([info]), "test-model")
        self.addCleanup(router.close)
        front = self.harness(router=router)
        connection = http.client.HTTPConnection(
            "127.0.0.1", front.server.server_port, timeout=3
        )
        connection.request(
            "POST",
            "/v1/chat/completions",
            json.dumps(
                {
                    "model": "test-model",
                    "stream": True,
                    "messages": [{"role": "user", "content": "hi"}],
                }
            ),
            {"Content-Type": "application/json"},
        )
        response = connection.getresponse()
        response.read(16)
        self.assertEqual(peer.backend.runtime.cancel_count, 0)
        response.close()
        connection.close()
        deadline = time.monotonic() + 1.5
        while not peer.backend.runtime.cancel_count and time.monotonic() < deadline:
            time.sleep(0.02)
        self.assertEqual(peer.backend.runtime.cancel_count, 1)

    def test_a_stream_cut_short_sends_its_error_event_and_ends_with_a_reset(self):
        # The peer answers an event stream, sends a piece, and its connection
        # dies: the client reads the piece and the dialect's error event, and
        # the connection ends with a reset, not a clean EOF it would take for
        # the stream's end.
        import http.client
        import socket
        import struct

        listener = socket.socket()
        self.addCleanup(listener.close)
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        port = listener.getsockname()[1]

        def peer():
            connection, _ = listener.accept()
            # The whole request, which its reset would answer otherwise.
            request = b""
            while not request.endswith(b"}") and (piece := connection.recv(65536)):
                request += piece
            connection.sendall(
                b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n"
                b"data: first\n\n"
            )
            time.sleep(0.1)
            # The Mac serving the model goes away mid-stream: linger zero
            # makes close a reset the relay reads as a failure, not the
            # clean end of the stream.
            connection.setsockopt(
                socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0)
            )
            connection.close()

        threading.Thread(target=peer, daemon=True).start()
        info = cluster.PeerInfo(
            id="p1",
            name="OtherMac",
            model="test-model",
            whole=True,
            host="127.0.0.1",
            port=port,
            rtt_ms=0.5,
        )
        front = self.harness(router=router_mod.Router(_Fixed([info]), "test-model"))
        connection = http.client.HTTPConnection(
            "127.0.0.1", front.server.server_port, timeout=5
        )
        self.addCleanup(connection.close)
        connection.request(
            "POST",
            "/v1/chat/completions",
            json.dumps(
                {
                    "model": "test-model",
                    "stream": True,
                    "messages": [{"role": "user", "content": "hi"}],
                }
            ),
            {"Content-Type": "application/json"},
        )
        response = connection.getresponse()
        self.assertEqual(response.status, 200)
        got = b""
        # Bounded: a stream that never ends must not hang the test.
        deadline = time.monotonic() + 5
        with self.assertRaises(ConnectionResetError):
            while time.monotonic() < deadline:
                got += response.read1(65536)
        self.assertIn(b"data: first", got)
        self.assertIn(b"stopped answering in the middle of the reply", got)
