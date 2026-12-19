import json
import threading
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
        b.wait(0.5)
        self.assertTrue(all(p.rtt_ms == -1 for p in b.peers()) or b.peers() == [])


class ThisMacTests(unittest.TestCase):
    def test_this_mac_names_the_machine_and_its_memory(self):
        m = discovery.this_mac()
        self.assertEqual(m.link, "this Mac")
        self.assertGreater(m.ram_gb, 0)
        self.assertTrue(m.name)

    def test_new_id_is_16_hex_digits(self):
        i = discovery.new_id()
        self.assertEqual(len(i), 16)
        int(i, 16)


class LinkTests(unittest.TestCase):
    def test_loopback_is_this_mac_and_interfaces_map_to_kinds(self):
        self.assertEqual(discovery.link_to("127.0.0.1"), "this Mac")
        self.assertEqual(discovery.link_to("::1"), "this Mac")
        with mock.patch.object(discovery, "_interface_for", return_value="en0"):
            self.assertEqual(discovery.link_to("10.0.0.2"), "Wi-Fi")
        with mock.patch.object(discovery, "_interface_for", return_value="en1"):
            self.assertEqual(discovery.link_to("10.0.0.2"), "Ethernet")
        with mock.patch.object(discovery, "_interface_for", return_value="bridge0"):
            self.assertEqual(discovery.link_to("10.0.0.2"), "Thunderbolt")
        with mock.patch.object(discovery, "_interface_for", return_value=""):
            self.assertEqual(discovery.link_to("10.0.0.2"), "network")
