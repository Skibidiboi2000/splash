import http.client
import json
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

from server import cluster, discovery


class FakeClusterHandler(BaseHTTPRequestHandler):
    body = b"{}"
    health = b'{"status":"ok"}'

    def log_message(self, *a):
        pass

    def do_GET(self):
        data = self.health if self.path == "/health" else self.body
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


class NamedPeerTests(unittest.TestCase):
    def test_named_peers_parses_env_and_file(self):
        with (
            mock.patch.dict("os.environ", {"SPLASH_PEERS": "10.0.0.2,10.0.0.3:9000"}),
            mock.patch.object(discovery, "_peers_file", return_value=None),
        ):
            self.assertEqual(discovery.named_peers(), ["10.0.0.2", "10.0.0.3:9000"])

    def test_peer_address_splits_host_and_default_port(self):
        self.assertEqual(discovery.split_peer("10.0.0.2"), ("10.0.0.2", 8000))
        self.assertEqual(discovery.split_peer("10.0.0.2:9000"), ("10.0.0.2", 9000))

    def test_add_peer_appends_to_the_environment(self):
        with mock.patch.dict("os.environ", {}, clear=False):
            discovery.add_peer("10.0.0.9:8001")
            self.assertIn("10.0.0.9:8001", discovery.named_peers())


class BrowserTests(unittest.TestCase):
    def setUp(self):
        # These find no server on the network the tests run on.
        bonjour = mock.patch.object(discovery, "_dns_sd", side_effect=OSError("off"))
        bonjour.start()
        self.addCleanup(bonjour.stop)

    def test_browser_reads_named_peer_cluster_and_health(self):
        m = cluster.PeerInfo(
            id="p1",
            name="Other",
            model="qwen3.8-27b:4bit",
            whole=True,
            port=0,
            host="127.0.0.1",
        )
        FakeClusterHandler.body = json.dumps(cluster.to_json(m)).encode()
        server = ThreadingHTTPServer(("127.0.0.1", 0), FakeClusterHandler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.shutdown)
        self.addCleanup(server.server_close)
        port = server.server_address[1]
        b = discovery.Browser(peers=[f"127.0.0.1:{port}"])
        self.addCleanup(b.close)
        b.wait(1.0)
        peers = [p for p in b.peers() if p.id == "p1"]
        self.assertEqual(len(peers), 1)
        self.assertEqual(peers[0].port, port)
        self.assertGreaterEqual(peers[0].rtt_ms, 0)
        self.assertEqual(peers[0].link, "this Mac")

    def test_browser_reports_not_answering_peer(self):
        b = discovery.Browser(peers=["127.0.0.1:1"])
        self.addCleanup(b.close)
        deadline = time.monotonic() + 5
        while not (named := b.peers()) and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertEqual(
            [(p.host, p.port, p.rtt_ms) for p in named], [("127.0.0.1", 1, -1)]
        )

    def test_a_name_that_would_steer_a_terminal_is_shown_without_it(self):
        with mock.patch.object(discovery.Browser, "_start") as start:
            b = discovery.Browser(peers=["10.0.0.9"])
            b._browsed(None, 0x2, 1, 0, b"\x1b[2JMac", None, None, None)
        # It is resolved by the name it has.
        self.assertEqual(start.call_args.args, (b._resolve_entry, "\x1b[2JMac"))
        entry = b._entries["\x1b[2JMac"]
        self.assertEqual(entry.name, "\x1b[2JMac")
        entry.fails = 1
        entry.txt = cluster.decode_txt(
            cluster._txt_str("proto=1") + cluster._txt_str("model=\x1b]0;x\x07")
        )
        shown = [p for p in b.peers() if not p.named]
        self.assertEqual([(p.name, p.model) for p in shown], [("?[2JMac", "")])

    def test_a_server_that_answers_by_one_address_hides_none_of_it(self):
        # One server named by an address that no longer answers, and found over
        # Bonjour, which does.
        with mock.patch.object(discovery.Browser, "_start"):
            b = discovery.Browser(peers=["10.0.0.9"])
        found = cluster.PeerInfo(id="p1", host="10.0.0.2", port=8000, rtt_ms=1.0)
        named = b._entries["@10.0.0.9"]
        named.read, named.fails = True, 3
        named.info = cluster.PeerInfo(id="p1", host="10.0.0.9", port=8000)
        other = b._entries["Other"] = discovery._Entry("Other")
        other.read, other.info = True, found
        (peer,) = b.peers()
        self.assertEqual((peer.host, peer.named), ("10.0.0.2", False))
        named.fails = 0
        (peer,) = b.peers()
        self.assertEqual((peer.host, peer.named), ("10.0.0.9", True))

    def test_finished_reads_leave_no_thread_behind(self):
        b = discovery.Browser(peers=["127.0.0.1:1"])
        self.addCleanup(b.close)
        for _ in range(20):
            b._start(lambda: None).join()
        self.assertLess(len(b._threads), 8)

    def test_a_server_that_trickles_its_health_headers_is_given_up(self):
        class Trickling(FakeClusterHandler):
            body = json.dumps(cluster.to_json(cluster.PeerInfo(id="p"))).encode()

            def do_GET(self):
                if self.path != "/health":
                    return super().do_GET()
                try:
                    for _ in range(100):
                        self.wfile.write(b"H")
                        self.wfile.flush()
                        time.sleep(0.05)
                except OSError:
                    pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Trickling)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        with mock.patch.object(discovery.Browser, "_start"):
            b = discovery.Browser(peers=["10.0.0.9"])
        started = time.perf_counter()
        with mock.patch.object(discovery, "kReadLimit", 0.3):
            self.assertIsNone(b._read_server(["127.0.0.1"], server.server_address[1]))
        self.assertLess(time.perf_counter() - started, 1.5)

    def test_a_server_that_trickles_its_answer_is_given_up(self):
        class Trickling(FakeClusterHandler):
            def do_GET(self):
                self.send_response(200)
                self.end_headers()
                try:
                    for _ in range(100):
                        self.wfile.write(b"x")
                        self.wfile.flush()
                        time.sleep(0.05)
                except OSError:
                    pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Trickling)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        connection = http.client.HTTPConnection(
            "127.0.0.1", server.server_address[1], timeout=1
        )
        started = time.perf_counter()
        self.assertIsNone(discovery._get(connection, "/cluster", 4096, started + 0.3))
        self.assertLess(time.perf_counter() - started, 1.0)


class ThisMacTests(unittest.TestCase):
    def test_this_mac_names_the_machine_and_its_memory(self):
        m = discovery.this_mac()
        self.assertEqual(m.link, "this Mac")
        self.assertGreater(m.ram_gb, 0)
        self.assertTrue(m.name)


class LinkTests(unittest.TestCase):
    def test_loopback_is_this_mac_and_interfaces_map_to_kinds(self):
        self.assertEqual(discovery.link_to("127.0.0.1"), "this Mac")
        self.assertEqual(discovery.link_to("::1"), "this Mac")
        listed = "".join(
            f"\nHardware Port: {name}\nDevice: {device}\nEthernet Address: a:b\n"
            for name, device in (
                ("Ethernet", "en0"),
                ("Wi-Fi", "en1"),
                ("Thunderbolt Bridge", "bridge0"),
                ("USB 10/100/1000 LAN", "en7"),
            )
        )
        discovery._hardware_ports.cache_clear()
        self.addCleanup(discovery._hardware_ports.cache_clear)
        with mock.patch.object(discovery, "_run", return_value=listed):
            for interface, kind in (
                ("en0", "Ethernet"),
                ("en1", "Wi-Fi"),
                ("bridge0", "Thunderbolt"),
                ("en7", "Ethernet"),
                ("utun3", "network"),
                ("", "network"),
            ):
                with mock.patch.object(
                    discovery, "_interface_for", return_value=interface
                ):
                    self.assertEqual(discovery.link_to("10.0.0.2"), kind)
