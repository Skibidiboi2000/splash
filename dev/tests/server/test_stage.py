"""The servers' part of a split (server/stage.py), over real sockets."""

import contextlib
import json
import math
import socket
import threading
import time
import unittest
from types import SimpleNamespace
from unittest import mock

from dev.tests.server_fixtures import HarnessTestCase, main_args
from server import server as api
from server import stage


class ListenerTests(unittest.TestCase):
    def listen(self, kept=None):
        """A stage waiting for its head; its address, and what it is assigned."""
        listener = stage.Listener("127.0.0.1", 0, kept)
        self.addCleanup(listener.close)
        assigned = []

        def wait():
            # Closed as the test ends, where no head came.
            with contextlib.suppress(OSError):
                assigned.append(listener.assigned())

        thread = threading.Thread(target=wait, daemon=True)
        thread.start()

        def result():
            thread.join(5)
            self.assertFalse(thread.is_alive(), "the stage still waits for a head")
            return assigned[0]

        return listener, f"127.0.0.1:{listener.port}", result

    def test_the_header_is_the_engines(self):
        # runtime/model/SplitWire.hpp's Header and kWireProto.
        self.assertEqual(stage.HEADER.size, 64)
        self.assertEqual(stage.PROTO, 10)
        wire = (api.ROOT / "runtime/model/SplitWire.hpp").read_text()
        self.assertIn(f"kWireProto = {stage.PROTO};", wire)
        self.assertIn(f"kMostHelloBytes = {stage.MOST_BYTES};", wire)

    def test_a_head_gives_a_stage_the_models_second_half(self):
        for layers, first in ((40, 20), (52, 26), (41, 21)):
            listener, address, result = self.listen()
            self.assertEqual(stage.assign(address, layers, "head-id"), first)
            self.assertEqual(result(), ((first, layers), "127.0.0.1"))
            self.assertEqual(listener.head, "head-id")
            # The port is the engine's to take.
            with socket.create_server(("127.0.0.1", listener.port)):
                pass

    def test_a_look_at_whether_it_listens_leaves_a_stage_waiting(self):
        listener, address, result = self.listen()
        self.assertTrue(stage.listens(address))
        self.assertEqual(stage.assign(address, 40), 20)
        self.assertEqual(result()[0], (20, 40))
        listener.close()
        self.assertFalse(stage.listens(address))

    def test_a_stage_keeps_its_own_layers(self):
        _, address, result = self.listen((30, 40))
        self.assertEqual(stage.assign(address, 40), 30)
        self.assertEqual(result()[0], (30, 40))

    def test_a_stage_keeping_other_layers_than_the_last_is_refused(self):
        _, address, _ = self.listen((10, 30))
        with self.assertRaisesRegex(
            stage.StageError, "keeps layers 10-29: a stage holds the last .* 40"
        ):
            stage.assign(address, 40)

    def test_an_assignment_the_stage_does_not_keep_is_refused_and_it_waits_on(self):
        _, address, result = self.listen((30, 40))
        with self.assertRaisesRegex(stage.StageError, "keeps layers 30-39, not 20-39"):
            stage._ask(address, {"layers": (20, 40)}, 0)
        self.assertEqual(stage.assign(address, 40), 30)
        self.assertEqual(result()[0], (30, 40))

    def test_another_version_is_refused(self):
        _, address, _ = self.listen()
        with (
            mock.patch.object(stage, "PROTO", 7),
            self.assertRaisesRegex(stage.StageError, "another version of Splash"),
        ):
            # The stage's thread reads PROTO too: a hello that names none.
            stage._ask(address, {"proto": 6}, 0)

    def test_a_hello_that_trickles_in_is_given_up(self):
        with mock.patch.object(stage, "HELLO_SECONDS", 0.3):
            _, address, _ = self.listen()
            host, _, port = address.rpartition(":")
            with socket.create_connection((host, int(port)), timeout=5) as slow:
                started = time.monotonic()
                try:
                    while time.monotonic() - started < 3:
                        slow.sendall(b"K")
                        time.sleep(0.05)
                except OSError:
                    pass
                self.assertLess(time.monotonic() - started, 1.5)

    def test_no_message_stops_a_waiting_stage(self):
        header = stage.HEADER
        hello = json.dumps({"proto": stage.PROTO, "layers": ["a", None]}).encode()
        nested = b"[" * 60000
        broken = [
            b"",
            b"GET / HTTP/1.1\r\n\r\n",
            header.pack(
                stage.MAGIC, stage.HELLO, 0, 1, -1, *[0] * 6, 1 << 40, *[0] * 4
            ),
            header.pack(stage.MAGIC, 3, 0, 1, -1, *[0] * 6, 0, *[0] * 4),
        ] + [
            header.pack(
                stage.MAGIC, stage.HELLO, 0, 1, -1, *[0] * 6, len(body), *[0] * 4
            )
            + body
            for body in (hello, nested, b"[]", b"\xff\xfe", b"{", b'{"layers":[2,1]}')
        ]
        _, address, result = self.listen()
        host, _, port = address.rpartition(":")
        for message in broken:
            with socket.create_connection((host, int(port)), timeout=5) as sock:
                sock.sendall(message)
                sock.shutdown(socket.SHUT_WR)
                # Answered or dropped: the stage is done with it either way.
                try:
                    while sock.recv(4096):
                        pass
                except ConnectionError:
                    pass
        self.assertEqual(stage.assign(address, 4), 2)
        self.assertEqual(result()[0], (2, 4))

    def test_an_engine_that_comes_first_assigns_and_comes_back(self):
        # A head's engine that finds a stage started anew: its hello is for the
        # stage's engine, which the assignment starts.
        _, address, result = self.listen()
        host, _, port = address.rpartition(":")
        with socket.create_connection((host, int(port)), timeout=5) as sock:
            stage._send(
                sock, {"proto": stage.PROTO, "model": "m", "layers": [20, 40]}, number=1
            )
            self.assertEqual(sock.recv(1), b"")
        self.assertEqual(result(), ((20, 40), "127.0.0.1"))

    def test_a_missing_stage_is_named(self):
        with socket.create_server(("127.0.0.1", 0)) as free:
            port = free.getsockname()[1]
        with (
            mock.patch.object(stage, "CONNECT_SECONDS", 0.0),
            self.assertRaisesRegex(
                stage.StageError, f"cannot reach the stage at 127.0.0.1:{port}"
            ),
        ):
            stage.assign(f"127.0.0.1:{port}", 40)

    def test_a_head_waits_for_a_stage_that_starts_after_it(self):
        with socket.create_server(("127.0.0.1", 0)) as free:
            port = free.getsockname()[1]
        assigned = []
        head = threading.Thread(
            target=lambda: assigned.append(stage.assign(f"127.0.0.1:{port}", 40))
        )
        head.start()
        listener = stage.Listener("127.0.0.1", port)
        self.addCleanup(listener.close)
        self.assertEqual(listener.assigned()[0], (20, 40))
        head.join(5)
        self.assertEqual(assigned, [20])


class SplitStartTests(HarnessTestCase):
    def test_the_engines_command_names_the_split(self):
        head = main_args(split="10.55.0.2:9330", split_run=(0, 20))
        command = api._native_command(head, "/model")
        self.assertEqual(command[1], "serve-native")
        split = command.index("--split-lo")
        self.assertEqual(
            command[split : split + 6],
            ["--split-lo", "0", "--split-hi", "20", "--split-peer", "10.55.0.2:9330"],
        )
        held = main_args(stage=True, split_run=(20, 40), stage_address="10.55.0.2:9330")
        # Its address stays the last argument of a relaunch too.
        for command in (
            api._native_command(held, "/model"),
            api._native_command(held, "/model", relaunch_context=4096),
        ):
            self.assertEqual(command[1], "stage-native")
            self.assertEqual(command[-1], "10.55.0.2:9330")
            self.assertNotIn("--split-peer", command)
        self.assertNotIn("--split-lo", api._native_command(main_args(), "/model"))
        # Whether both Macs run a layer's FFN: the engine's rule unless given,
        # on either Mac.
        self.assertNotIn("--split-share", command)
        for run in (dict(split="10.55.0.2:9330"), dict(stage=True)):
            command = api._native_command(
                main_args(
                    split_run=(0, 20),
                    split_share="off",
                    stage_address="10.55.0.2:9330" if run.get("stage") else None,
                    **run,
                ),
                "/model",
            )
            self.assertEqual(command[command.index("--split-share") + 1], "off")

    def test_a_split_keeps_its_prompts_while_idle(self):
        base = ["/model", "--model", "owner/repo"]
        self.assertIsNone(api.parse_args(base).idle_release)
        for split in (["--split=10.55.0.2:9330"], ["--stage"]):
            self.assertEqual(api.parse_args(base + split).idle_release, math.inf)
            self.assertEqual(
                api.parse_args([*base, *split, "--idle-release=5m"]).idle_release, 300
            )

    def test_a_stage_serves_no_request(self):
        harness = self.harness()
        harness.server.stage_port = 9330
        status, _, payload = harness.request(
            "POST",
            "/v1/chat/completions",
            {"model": "test-model", "messages": [{"role": "user", "content": "hi"}]},
        )
        self.assertEqual(status, 421, payload)
        self.assertIn(b"the Mac that heads the split", payload)

    def test_the_two_servers_agree_on_the_layers(self):
        stage_args = main_args(stage=True, host="127.0.0.1", stage_port=0)
        stage_server = SimpleNamespace(stage_port=0, stage_of="")
        ready = threading.Event()
        listeners = []
        real = stage.Listener

        def listen(host, port, kept):
            listeners.append(real(host, 0, kept))
            ready.set()
            return listeners[-1]

        runs = {}
        with (
            mock.patch.object(api, "print_status"),
            mock.patch.object(api.stage, "Listener", listen),
            mock.patch.object(api.assembly, "layers", return_value=40),
        ):
            thread = threading.Thread(
                target=lambda: runs.update(
                    stage=api._split_run(stage_args, stage_server, "/model")
                )
            )
            thread.start()
            self.assertTrue(ready.wait(5))
            address = f"127.0.0.1:{listeners[0].port}"
            runs["head"] = api._split_run(
                main_args(split=address), SimpleNamespace(instance_id="h1"), "/model"
            )
            thread.join(5)
        self.assertEqual(runs, {"head": (0, 20), "stage": (20, 40)})
        self.assertEqual(stage_args.stage_address, address)
        self.assertEqual(stage_server.stage_of, "h1")
        self.assertIsNone(
            api._split_run(main_args(), SimpleNamespace(instance_id="x"), "/model")
        )

    def test_only_a_nemochonk_splits_engines_get_the_long_stop(self):
        nemo = SimpleNamespace(chat_format=api.TEKKEN)
        other = SimpleNamespace(chat_format=object())
        for run in ((0, 20), (20, 40)):
            self.assertEqual(api._stop_grace(nemo, run), api.supervision.LONG_STOP)
            self.assertIsNone(api._stop_grace(other, run))
        self.assertIsNone(api._stop_grace(nemo, None))


if __name__ == "__main__":
    unittest.main()
