import json
import threading
import time
from types import SimpleNamespace
from unittest import mock

from dev.tests.native_peer import status_event
from dev.tests.server_fixtures import FakeRuntime, HarnessTestCase, Plan
from server import cluster, stage_server
from server import router as router_mod
from server import server as api


class _Fixed:
    def __init__(self, peers):
        self._p = peers

    def peers(self):
        return list(self._p)


class ClusterRouteTests(HarnessTestCase):
    def test_get_cluster_describes_this_server(self):
        harness = self.harness()
        status, ctype, payload = harness.request("GET", "/cluster")
        self.assertEqual(status, 200)
        body = json.loads(payload)
        self.assertEqual(body["proto"], 1)
        self.assertEqual(body["model"], "test-model")
        self.assertEqual(body["port"], harness.server.server_port)
        self.assertIn("id", body)
        self.assertTrue(body["whole"])

    def test_get_cluster_is_public_without_api_key(self):
        harness = self.harness(api_key="secret")
        status, _, payload = harness.request("GET", "/cluster")
        self.assertEqual(status, 200, payload)

    def test_private_server_does_not_answer_cluster(self):
        harness = self.harness(private=True)
        status, _, _ = harness.request("GET", "/cluster")
        self.assertEqual(status, 404)

    def test_status_reports_a_cluster_section(self):
        harness = self.harness()
        status, _, payload = harness.request("GET", "/status")
        self.assertEqual(status, 200)
        self.assertIn("cluster", json.loads(payload))

    def test_cluster_parses_back_with_parse_cluster(self):
        harness = self.harness()
        _, _, payload = harness.request("GET", "/cluster")
        parsed = cluster.parse_cluster(payload)
        self.assertIsNotNone(parsed)
        self.assertEqual(parsed.id, harness.server.instance_id)

    def test_a_streamed_engine_is_not_whole(self):
        runtime = FakeRuntime()
        runtime.status_event = status_event(
            streamed_experts={"shrinks": 0, "regrows": 0}
        )
        harness = self.harness(runtime)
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
        router = router_mod.Router(_Fixed([info]), "test-model", False)
        self.addCleanup(router.close)
        harness = self.harness(router=router)
        # The last peer is picked by the forwarding of a request; /cluster
        # reports this Mac's own record as routed once one is.
        router.peer()
        _, _, payload = harness.request("GET", "/cluster")
        body = json.loads(payload)
        self.assertIs(body["whole"], False)
        self.assertEqual(body["routes_to"], "OtherMac")
        self.assertEqual(body["tok_s"], 42.0)


class AdvertisesTests(HarnessTestCase):
    def test_advertises_only_on_a_reachable_address(self):
        for host, private, expected in (
            ("127.0.0.1", False, False),
            ("localhost", False, False),
            ("::1", False, False),
            ("unix:/tmp/s", False, False),
            ("0.0.0.0", False, True),
            ("192.168.1.5", False, True),
            ("0.0.0.0", True, False),
        ):
            with self.subTest(host=host, private=private):
                self.assertIs(api._advertises(host, private), expected)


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

    def test_advertises_on_a_wildcard_address_only(self):
        from dev.tests.server_fixtures import main_args

        for host, private, advertised in (
            ("0.0.0.0", False, True),
            ("127.0.0.1", False, False),
            ("0.0.0.0", True, False),
        ):
            with self.subTest(host=host, private=private):
                advertiser, _, advertiser_type, _ = self.start(
                    main_args(host=host, private=private), self.server()
                )
                self.assertEqual(advertiser_type.called, advertised)
                self.assertEqual(advertiser is not None, advertised)

    def test_routes_to_a_whole_peer_when_not_whole_here(self):
        from dev.tests.server_fixtures import main_args

        args = main_args()
        server = self.server(whole=False)
        advertiser, router, _, browser_type = self.start(
            args, server, [self.whole_peer()]
        )
        self.assertIsNotNone(router)
        self.assertIs(server.router, router)
        browser_type.assert_called_once()

    def test_no_router_when_whole_here(self):
        from dev.tests.server_fixtures import main_args

        server = self.server(whole=True)
        _, router, _, browser_type = self.start(
            main_args(), server, [self.whole_peer()]
        )
        self.assertIsNone(router)
        self.assertIsNone(server.router)
        browser_type.assert_not_called()

    def test_no_router_for_local_or_private(self):
        from dev.tests.server_fixtures import main_args

        for flags in ({"local": True}, {"private": True}):
            with self.subTest(**flags):
                server = self.server(whole=False)
                _, router, _, browser_type = self.start(
                    main_args(**flags), server, [self.whole_peer()]
                )
                self.assertIsNone(router)
                self.assertIsNone(server.router)
                browser_type.assert_not_called()

    def test_cluster_route_routes_even_when_whole(self):
        from dev.tests.server_fixtures import main_args

        server = self.server(whole=True)
        _, router, _, _ = self.start(
            main_args(cluster_route=True), server, [self.whole_peer()]
        )
        self.assertIsNotNone(router)

    def test_no_router_when_no_peer_answers(self):
        from dev.tests.server_fixtures import main_args

        server = self.server(whole=False)
        _, router, _, _ = self.start(main_args(), server, [])
        self.assertIsNone(router)
        self.assertIsNone(server.router)


class ClusterRoutingTests(HarnessTestCase):
    def peer_harness(self, runtime=None):
        peer = self.harness(runtime)
        _, _, payload = peer.request("GET", "/cluster")
        info = cluster.parse_cluster(payload)
        info.host, info.port = "127.0.0.1", peer.server.server_port
        info.rtt_ms = 0.5
        return peer, info

    def test_forwarding_router_relays_to_a_peer(self):
        # A peer server (a Harness with FakeRuntime) and a front server whose
        # Router points at the peer's cluster record.
        _, info = self.peer_harness()
        front = self.harness(
            router=router_mod.Router(_Fixed([info]), "test-model", False)
        )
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

    def test_forwarding_router_answers_503_when_no_peer(self):
        front = self.harness(router=router_mod.Router(_Fixed([]), "test-model", False))
        status, _, body = front.request(
            "POST",
            "/v1/chat/completions",
            {
                "model": "test-model",
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        self.assertEqual(status, 503)
        self.assertIn(b"test-model", body)

    def test_memory_release_stays_local(self):
        # /v1/memory/release is this Mac's, never a peer's.
        peer, info = self.peer_harness()
        front = self.harness(
            router=router_mod.Router(_Fixed([info]), "test-model", False)
        )
        status, _, body = front.request("POST", "/v1/memory/release", {})
        # It ran here: the fake engine answers it, not the peer.
        self.assertNotIn(b"choices", body)
        self.assertEqual(len(peer.backend.runtime.requests), 0)
        self.assertIn(status, (200, 409))

    def test_streaming_request_is_relayed_as_event_stream(self):
        _, info = self.peer_harness()
        front = self.harness(
            router=router_mod.Router(_Fixed([info]), "test-model", False)
        )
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

        peer, info = self.peer_harness(FakeRuntime(Plan([[4]], delay=5)))
        router = router_mod.Router(_Fixed([info]), "test-model", False)
        self.addCleanup(router.close)
        with mock.patch.object(router_mod.Forward, "cancel", autospec=True) as cancel:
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
            response.close()
            connection.close()
            deadline = time.monotonic() + 3
            while (
                not (cancel.call_count and peer.backend.runtime.cancel_count)
                and time.monotonic() < deadline
            ):
                time.sleep(0.02)
            # The relay cancels its own request, by its handle. A bound, not
            # an exact count: a cancel racing the request's end may land
            # once more.
            self.assertGreaterEqual(cancel.call_count, 1)
            self.assertEqual(peer.backend.runtime.cancel_count, 1)

    def test_a_stream_cut_short_sends_its_error_event_and_ends_with_a_reset(self):
        # The peer answers an event stream, sends a piece, and its connection
        # dies: the client reads the piece and the dialect's error event, and
        # the connection ends with a reset, not a clean EOF it would take for
        # the stream's end.
        import http.client
        import socket
        import struct
        import threading

        listener = socket.socket()
        self.addCleanup(listener.close)
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        port = listener.getsockname()[1]

        def peer():
            connection, _ = listener.accept()
            connection.recv(65536)
            connection.sendall(
                b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n"
                b"data: first\n\n"
            )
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
        front = self.harness(
            router=router_mod.Router(_Fixed([info]), "test-model", False)
        )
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


class _StageModel:
    """A StageModel that never runs a pass: the assignment is all these
    tests ask of it."""

    def run_pass(self, header, payload):
        return payload


class AssignStageTests(HarnessTestCase):
    def start(self, queried, holds=None):
        """A real stage on a port of its own answering a query with
        `queried` and an assignment with `holds` (default: what it queried);
        returns its address and the assignments it was sent."""
        answered = []

        def layers(assign):
            answered.append(assign)
            return holds if holds is not None else queried

        server = stage_server.StageServer(
            "127.0.0.1",
            0,
            stage_server.StageInfo(name="stage", lo=0, hi=0, rows=8),
            layers,
        )
        # What the stage's query answers: its kept run, as --split-layers sets.
        server.info_layers = queried
        server.model = _StageModel()
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.stop)
        while not server.bound_port:
            pass
        return f"127.0.0.1:{server.bound_port}", answered

    def test_a_query_answers_its_layers_from_the_top_level(self):
        # A query's answer has lo and hi at the top, not a stage in a list.
        answer = {"name": "stage", "rows": 8, "lo": 10, "hi": 40, "fixed": False}
        self.assertEqual(api._assigned_layers(answer, 0, 0), (10, 40))
        # The head's own numbers stand in for what the stage leaves out.
        self.assertEqual(api._assigned_layers({"lo": 10}, 0, 99), (10, 99))
        # An assignment's answer keeps the stages-first reading.
        answer = {"stages": [{"lo": 20, "hi": 30}], "first": 20}
        self.assertEqual(api._assigned_layers(answer, 5, 10), (20, 30))

    def test_the_head_assigns_the_stage_its_run_and_reads_it_back(self):
        addr, answered = self.start((10, 40))
        self.assertEqual(api._assign_stage(SimpleNamespace(split=[addr])), 10)
        # A query, then the assignment: the head keeps [0, 10), the stage
        # holds [10, 40).
        self.assertEqual(answered, [[(0, 10), (10, 40)]])

    def test_a_stage_holding_other_layers_than_assigned_refuses_the_split(self):
        # It says [10, 40) when asked, then holds another run.
        addr, _ = self.start((10, 40), holds=(20, 30))
        with self.assertRaises(api.ListenError) as refused:
            api._assign_stage(SimpleNamespace(split=[addr]))
        self.assertIn(
            "holds layers 20-29, not the assigned 10-39", str(refused.exception)
        )

    def test_a_stage_with_no_layers_after_the_heads_refuses_the_split(self):
        addr, _ = self.start((0, 0))
        with self.assertRaises(api.ListenError) as refused:
            api._assign_stage(SimpleNamespace(split=[addr]))
        self.assertIn("holds no layers after the head's", str(refused.exception))
