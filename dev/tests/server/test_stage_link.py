import json
import socket
import threading
import unittest

from server import stage_link
from server import stage_wire as wire


class FakeStage:
    """A stage over a socket: reads the head's messages and answers them."""

    def __init__(self, lo, hi, rows=2048, mem=20e9, gbs=200.0, fail_hello=False):
        self.lo, self.hi, self.rows, self.mem, self.gbs = lo, hi, rows, mem, gbs
        self.fail_hello = fail_hello
        self.received = []
        self.listener = socket.socket()
        self.listener.bind(("127.0.0.1", 0))
        self.listener.listen(1)
        self.port = self.listener.getsockname()[1]
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def run(self):
        try:
            conn, _ = self.listener.accept()
        except OSError:
            return
        with conn:
            while True:
                try:
                    message = wire.read_message(conn)
                except ValueError:
                    return
                if message is None:
                    return
                header, payload = message
                self.received.append((header, payload))
                if header.op == wire.HELLO:
                    body = json.dumps(
                        {
                            "proto": wire.WIRE_PROTO,
                            "name": "stage",
                            "mem": self.mem,
                            "gbs": self.gbs,
                            "rows": self.rows,
                            "lo": self.lo,
                            "hi": self.hi,
                            "stages": [
                                {
                                    "name": "stage",
                                    "lo": self.lo,
                                    "hi": self.hi,
                                    "rows": self.rows,
                                }
                            ],
                        }
                    ).encode()
                    flags = wire.FAIL if self.fail_hello else 0
                    if self.fail_hello:
                        body = json.dumps({"error": "no layers fit"}).encode()
                    wire.write_all(
                        conn,
                        wire.encode(header.op, flags=flags, id=header.id, payload=body),
                    )
                elif wire.is_pass(header.op):
                    # The state after the stage's layers: the same rows back
                    # (x, y and inj per row).
                    wire.write_all(
                        conn,
                        wire.encode(
                            header.op,
                            id=header.id,
                            rows=header.rows,
                            payload=b"d" * len(payload),
                        ),
                    )
                elif header.op == wire.NEW_SEQ:
                    wire.write_all(conn, wire.encode(header.op, id=header.id, seq=0))
                elif header.op == wire.GROW:
                    wire.write_all(conn, wire.encode(header.op, id=header.id, b=4096))
                else:
                    wire.write_all(conn, wire.encode(header.op, id=header.id, a=4096))

    def close(self):
        try:
            self.listener.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self.listener.close()
        self.thread.join(2.0)


class LinkTests(unittest.TestCase):
    def link(self, stage):
        self.addCleanup(stage.close)
        link = stage_link.Link(
            [f"127.0.0.1:{stage.port}"], "/model", row_bytes=(16, 8, 4), timeout=5.0
        )
        link.connect()
        self.addCleanup(link.close)
        return link

    def test_connect_reads_the_stages_layers_and_rows(self):
        stage = FakeStage(lo=10, hi=40)
        link = self.link(stage)
        self.assertEqual(link.first, 10)
        self.assertEqual(link.rows(), 2048)
        self.assertEqual(link.stages_info[0].lo, 10)

    def test_a_failed_handshake_raises_with_its_reason(self):
        stage = FakeStage(lo=10, hi=40, fail_hello=True)
        self.addCleanup(stage.close)
        link = stage_link.Link(
            [f"127.0.0.1:{stage.port}"], "/model", row_bytes=(16, 8, 4), timeout=5.0
        )
        with self.assertRaises(stage_link.LinkError):
            link.connect()

    def test_a_pass_sends_its_rows_and_gets_them_back(self):
        stage = FakeStage(lo=10, hi=40)
        link = self.link(stage)
        x, y, inj = (
            memoryview(bytearray(16)),
            memoryview(bytearray(8)),
            memoryview(bytearray(4)),
        )
        self.assertTrue(link.pass_(wire.STEP, seq=0, pos=1, rows=1, x=x, y=y, inj=inj))
        self.assertEqual(
            (bytes(x), bytes(y), bytes(inj)), (b"d" * 16, b"d" * 8, b"d" * 4)
        )
        header, payload = stage.received[-1]
        self.assertEqual(header.rows, 1)
        self.assertEqual(len(payload), 16 + 8 + 4)

    def test_sequence_calls_carry_their_answers(self):
        stage = FakeStage(lo=10, hi=40)
        link = self.link(stage)
        self.assertEqual(link.new_seq(4096), 0)
        self.assertEqual(link.grow(0, 8192), 4096)

    def test_a_stage_that_stops_answering_is_lost(self):
        stage = FakeStage(lo=10, hi=40)
        link = self.link(stage)
        # The stage's end of the connection goes: the head's next message fails
        # or its wait for an answer ends with the reader seeing the end.
        link._conn.shutdown(socket.SHUT_RDWR)
        self.assertFalse(
            link.pass_(
                wire.STEP,
                seq=0,
                pos=1,
                rows=1,
                x=memoryview(b"a" * 16),
                y=memoryview(b"b" * 8),
                inj=memoryview(b"c" * 4),
            )
        )
        self.assertNotEqual(link.lost(), "")


if __name__ == "__main__":
    unittest.main()
