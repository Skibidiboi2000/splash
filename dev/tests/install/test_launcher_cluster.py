import io
import json
import os
import unittest
from unittest import mock

from install import launcher
from server import cluster


class ClusterFlagsTests(unittest.TestCase):
    def test_serve_takes_cluster_flags(self):
        args = launcher.parse_args(
            [
                "serve",
                "--model",
                "owner/repo",
                "--private",
                "--peer",
                "10.0.0.2",
                "--peer",
                "10.0.0.3:9000",
                "--local",
                "--cluster-route",
            ]
        )
        self.assertTrue(args.private)
        self.assertEqual(args.peer, ["10.0.0.2", "10.0.0.3:9000"])
        self.assertTrue(args.local)
        self.assertTrue(args.cluster_route)

    def test_cluster_flags_default_off(self):
        args = launcher.parse_args(["serve", "--model", "owner/repo"])
        self.assertFalse(args.private)
        self.assertEqual(args.peer, [])
        self.assertFalse(args.local)
        self.assertFalse(args.cluster_route)

    def test_server_command_line_carries_cluster_flags(self):
        args = launcher.parse_args(
            ["serve", "--model", "owner/repo", "--private", "--peer", "10.0.0.2"]
        )
        command, _ = launcher._server(
            args, launcher.paths.ROOT, launcher.paths.RUNTIME / "r.json"
        )
        self.assertIn("--private", command)
        self.assertIn("--peer=10.0.0.2", command)

    def test_stage_command_parses(self):
        args = launcher.parse_args(
            [
                "stage",
                "--model",
                "owner/repo",
                "--layers",
                "10-30",
                "--stage-port",
                "9331",
                "--mem-budget",
                "24G",
            ]
        )
        self.assertEqual(args.command, "stage")
        self.assertEqual(args.split_layers, "10-30")
        self.assertEqual(args.stage_port, 9331)
        self.assertEqual(args.mem_budget, 24 * 1024**3)

    def test_stage_command_line_carries_the_split(self):
        args = launcher.parse_args(
            ["stage", "--model", "owner/repo", "--layers", "10-30"]
        )
        command, _ = launcher._server(
            args, launcher.paths.ROOT, launcher.paths.RUNTIME / "r.json"
        )
        self.assertIn("--split-layers=10-30", command)
        # The server starts the stage's listener only for --stage.
        self.assertIn(f"--stage=0.0.0.0:{launcher.STAGE_PORT}", command)

    def test_stage_command_line_carries_its_stage_port(self):
        args = launcher.parse_args(
            ["stage", "--model", "owner/repo", "--stage-port", "9331"]
        )
        command, _ = launcher._server(
            args, launcher.paths.ROOT, launcher.paths.RUNTIME / "r.json"
        )
        self.assertIn("--stage=0.0.0.0:9331", command)

    def test_serve_split_flags(self):
        args = launcher.parse_args(
            [
                "serve",
                "--model",
                "owner/repo",
                "--split",
                "10.55.0.2:9330",
                "--split",
                "10.55.0.3:9330",
            ]
        )
        self.assertEqual(args.split, ["10.55.0.2:9330", "10.55.0.3:9330"])
        command, _ = launcher._server(
            args, launcher.paths.ROOT, launcher.paths.RUNTIME / "r.json"
        )
        self.assertIn("--split=10.55.0.2:9330", command)
        self.assertIn("--split=10.55.0.3:9330", command)

    def test_cluster_subcommand_parses(self):
        args = launcher.parse_args(["cluster", "--json", "--peer", "10.0.0.2"])
        self.assertEqual(args.command, "cluster")
        self.assertTrue(args.json)
        self.assertEqual(args.peer, ["10.0.0.2"])

    def test_cluster_rejects_unknown_options(self):
        with mock.patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit):
            launcher.parse_args(["cluster", "--bogus"])

    def test_macs_is_an_alias_of_cluster(self):
        args = launcher.parse_args(["macs", "--json"])
        self.assertEqual(args.command, "macs")
        self.assertTrue(args.json)

    def test_main_dispatches_cluster_to_run_cluster(self):
        with mock.patch.object(launcher, "run_cluster", return_value=0) as run:
            self.assertEqual(launcher.main(["macs", "--json"]), 0)
        run.assert_called_once()
        self.assertEqual(run.call_args.args[0].command, "macs")


class RunClusterTests(unittest.TestCase):
    def here(self):
        return cluster.PeerInfo(
            proto=cluster.PROTO,
            name="ThisMac",
            chip="Apple M5 Max",
            ram_gb=128,
            link="this Mac",
        )

    def peer(self):
        return cluster.PeerInfo(
            proto=cluster.PROTO,
            id="p1",
            name="OtherMac",
            chip="Apple M5 Pro",
            ram_gb=48,
            model="qwen3.8-27b:4bit",
            whole=True,
            host="10.0.0.2",
            port=8000,
            rtt_ms=1.5,
            link="Wi-Fi",
        )

    def fake_browser(self, peers, error=""):
        browser = mock.MagicMock()
        browser.__enter__.return_value = browser
        browser.peers.return_value = list(peers)
        browser.error.return_value = error
        return browser

    def test_json_names_this_mac_and_each_server(self):
        browser = self.fake_browser([self.peer()])
        output = io.StringIO()
        with (
            mock.patch.dict(os.environ),
            mock.patch("server.discovery.this_mac", return_value=self.here()),
            mock.patch("server.discovery.Browser", return_value=browser),
            mock.patch("sys.stdout", output),
        ):
            self.assertEqual(
                launcher.run_cluster(launcher.parse_args(["cluster", "--json"])), 0
            )
        body = json.loads(output.getvalue())
        self.assertEqual(
            body["this_mac"], {"name": "ThisMac", "chip": "Apple M5 Max", "ram_gb": 128}
        )
        self.assertEqual(body["servers"], [cluster.to_json(self.peer())])
        self.assertNotIn("error", body)

    def test_table_shows_a_header_and_the_peer(self):
        browser = self.fake_browser([self.peer()])
        output = io.StringIO()
        with (
            mock.patch.dict(os.environ),
            mock.patch("server.discovery.this_mac", return_value=self.here()),
            mock.patch("server.discovery.Browser", return_value=browser),
            mock.patch(
                "shutil.get_terminal_size", return_value=os.terminal_size((100, 24))
            ),
            mock.patch("sys.stdout", output),
        ):
            self.assertEqual(launcher.run_cluster(launcher.parse_args(["cluster"])), 0)
        lines = output.getvalue().splitlines()
        expected = cluster.format_table(self.here(), [self.peer()], 99)
        self.assertEqual(lines, expected)
        self.assertIn("Mac", lines[0])
        self.assertIn("OtherMac", "\n".join(lines[1:]))

    def test_table_says_why_bonjour_found_nothing(self):
        browser = self.fake_browser([], error="Bonjour error -65570")
        output = io.StringIO()
        with (
            mock.patch.dict(os.environ),
            mock.patch("server.discovery.this_mac", return_value=self.here()),
            mock.patch("server.discovery.Browser", return_value=browser),
            mock.patch("sys.stdout", output),
        ):
            self.assertEqual(launcher.run_cluster(launcher.parse_args(["cluster"])), 0)
        self.assertIn("Bonjour: Bonjour error -65570.", output.getvalue())

    def test_watch_returns_zero_on_ctrl_c_wherever_it_lands(self):
        # R21: --watch reprints every 2 s until Ctrl+C and returns 0. A
        # Ctrl+C during the wait for peers, or while printing, must end it
        # the same as one during the sleep between rounds.
        for where in ("wait", "print", "sleep"):
            with self.subTest(where=where):
                browser = self.fake_browser([self.peer()])
                if where == "wait":
                    browser.wait.side_effect = KeyboardInterrupt
                elif where == "print":
                    browser.error.side_effect = [
                        "",
                        "",
                        KeyboardInterrupt,
                    ]
                sleeps = []

                def sleep(seconds):
                    sleeps.append(seconds)
                    if where == "sleep":
                        raise KeyboardInterrupt

                with (
                    mock.patch.dict(os.environ),
                    mock.patch("server.discovery.this_mac", return_value=self.here()),
                    mock.patch("server.discovery.Browser", return_value=browser),
                    mock.patch("time.sleep", side_effect=sleep),
                    mock.patch("sys.stdout", io.StringIO()),
                ):
                    self.assertEqual(
                        launcher.run_cluster(
                            launcher.parse_args(["cluster", "--watch"])
                        ),
                        0,
                    )
                if where == "sleep":
                    self.assertEqual(sleeps, [2])
