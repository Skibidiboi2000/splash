import json
import socket
import threading
import unittest

from server import stage_server
from server import stage_wire as wire


class EchoModel:
    """A StageModel that keeps sequences by id and runs no layers."""

    def __init__(self):
        self.sequences = {}
        self.payloads = []

    def new_seq(self, limit):
        self.sequences[len(self.sequences)] = limit
        return len(self.sequences) - 1

    def grow(self, seq, need):
        return need if seq in self.sequences else -1

    def drop_kv(self, seq):
        self.sequences.pop(seq, None)

    def reset(self, seq):
        pass

    def new_checkpoint(self):
        return 0

    def save(self, seq, ckpt, pos):
        pass

    def restore(self, seq, ckpt):
        pass

    def flush(self, seq, n_pend):
        pass

    def rope(self, seq, rope_n, rope_delta, table):
        pass

    def run_pass(self, header, payload):
        """Runs a pass: the state after the stage's layers, x alone for a prefill."""
        self.payloads.append(payload)
        return payload[: header.rows * 28] if header.op == wire.PREFILL else payload


class StageServerTests(unittest.TestCase):
    def start(self, held=(5, 10)):
        answered = []

        def layers(assign):
            answered.append(assign)
            return held

        server = stage_server.StageServer(
            "127.0.0.1",
            0,
            stage_server.StageInfo(name="stage", lo=5, hi=10, rows=64),
            layers,
            identity="abc",
        )
        server.model = EchoModel()
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(thread.join, 5)
        self.addCleanup(server.stop)
        deadline = threading.Event()
        while not server.bound_port and not deadline.wait(0.01):
            pass
        return server, answered

    def connect(self, server):
        conn = socket.create_connection(("127.0.0.1", server.bound_port), timeout=5)
        self.addCleanup(conn.close)
        return conn

    def hello(self, conn, **fields):
        body = json.dumps(
            {"proto": wire.WIRE_PROTO, "digest": "abc", **fields}
        ).encode()
        wire.write_all(conn, wire.encode(wire.HELLO, id=1, payload=body))
        header, payload = wire.read_message(conn, timeout=5)
        return header, json.loads(payload) if payload else {}

    def test_the_handshake_answers_its_layers_and_the_heads_assignment(self):
        server, answered = self.start()
        header, answer = self.hello(self.connect(server), assign=[[5, 10]])
        self.assertFalse(header.failed)
        self.assertEqual(
            answer["stages"], [{"name": "stage", "lo": 5, "hi": 10, "rows": 64}]
        )
        self.assertEqual(answered, [[(5, 10)]])

    def test_a_query_answers_what_the_stage_is_and_ends(self):
        server, _ = self.start()
        conn = self.connect(server)
        header, answer = self.hello(conn, query=True)
        self.assertEqual((answer["name"], answer["rows"]), ("stage", 64))
        self.assertIsNone(wire.read_message(conn))

    def test_a_changed_identity_is_refused(self):
        server, _ = self.start()
        header, answer = self.hello(self.connect(server), digest="other")
        self.assertTrue(header.failed)
        self.assertIn("differ", answer["error"])

    def test_sequence_messages_reach_the_model_and_answer(self):
        server, _ = self.start()
        conn = self.connect(server)
        self.hello(conn)
        wire.write_all(conn, wire.encode(wire.NEW_SEQ, id=2, a=4096))
        header, _ = wire.read_message(conn, timeout=5)
        self.assertEqual(header.seq, 0)
        wire.write_all(conn, wire.encode(wire.GROW, id=3, seq=0, a=8192))
        header, _ = wire.read_message(conn, timeout=5)
        self.assertEqual(header.b, 8192)

    def test_a_pass_answers_its_rows(self):
        server, _ = self.start()
        conn = self.connect(server)
        self.hello(conn)
        rows = b"r" * 28
        wire.write_all(conn, wire.encode(wire.STEP, id=2, seq=0, rows=1, payload=rows))
        _, payload = wire.read_message(conn, timeout=5)
        self.assertEqual(payload, rows)
        self.assertEqual(server.model.payloads, [rows])

    def test_an_assignment_answers_the_last_pair_it_holds(self):
        # The head keeps the first run: the stage holds the last pair, and
        # its answer names that, which the head reads back.
        server, answered = self.start(held=(20, 30))
        header, answer = self.hello(
            self.connect(server), assign=[[0, 10], [10, 20], [20, 30]]
        )
        self.assertFalse(header.failed)
        self.assertEqual(answered, [[(0, 10), (10, 20), (20, 30)]])
        self.assertEqual(
            (answer["stages"][0]["lo"], answer["stages"][0]["hi"]), (20, 30)
        )
        self.assertEqual(answer["first"], 20)

    def test_release_port_frees_the_listener_and_ends_the_server(self):
        # The engine that serves the head binds the same port: the listener
        # gives it up from inside the head's session, which keeps its
        # connection to answer the assignment on, and the server ends after.
        released = []

        def layers(assign):
            server.release_port()
            released.append(server.bound_port)
            return 5, 10

        server = stage_server.StageServer(
            "127.0.0.1", 0, stage_server.StageInfo(name="s", lo=0, hi=1, rows=8), layers
        )
        server.model = EchoModel()
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.stop)
        while not server.bound_port:
            pass
        port = server.bound_port
        conn = self.connect(server)
        header, answer = self.hello(conn, assign=[[5, 10]])
        # The assignment is answered after the port is given up.
        self.assertFalse(header.failed)
        self.assertEqual(answer["stages"][0]["hi"], 10)
        self.assertEqual(released, [port])
        # The head leaves: the session ends, and the server with it.
        conn.close()
        thread.join(5)
        self.assertFalse(thread.is_alive())
        # A new socket binds the port right away.
        with socket.socket() as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            probe.bind(("127.0.0.1", port))

    def test_a_layers_refusal_answers_failed(self):
        def layers(assign):
            raise stage_server.StageError("no layers fit")

        server = stage_server.StageServer(
            "127.0.0.1", 0, stage_server.StageInfo(name="s", lo=0, hi=1, rows=8), layers
        )
        server.model = EchoModel()
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.stop)
        while not server.bound_port:
            pass
        header, answer = self.hello(self.connect(server))
        self.assertTrue(header.failed)
        self.assertEqual(answer["error"], "no layers fit")


if __name__ == "__main__":
    unittest.main()
