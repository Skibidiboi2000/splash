import json

from dev.tests.server_fixtures import HarnessTestCase
from server import cluster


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
