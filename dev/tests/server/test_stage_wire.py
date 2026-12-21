import socket
import unittest

from server import stage_wire as wire


class RoundTripTests(unittest.TestCase):
    def pair(self):
        left, right = socket.socketpair()
        self.addCleanup(left.close)
        self.addCleanup(right.close)
        return left, right

    def test_a_message_round_trips_with_its_fields_and_payload(self):
        left, right = self.pair()
        self.assertTrue(
            wire.write_all(
                left,
                wire.encode(
                    wire.PREFILL,
                    id=7,
                    seq=3,
                    pos=128,
                    rows=2048,
                    n_pend=2,
                    a=1,
                    b=5,
                    payload=b"rows",
                ),
            )
        )
        header, payload = wire.read_message(right)
        self.assertEqual(header.op, wire.PREFILL)
        self.assertEqual(
            (header.id, header.seq, header.pos, header.rows, header.n_pend),
            (7, 3, 128, 2048, 2),
        )
        self.assertEqual((header.a, header.b), (1, 5))
        self.assertEqual(header.payload_bytes, 4)
        self.assertEqual(payload, b"rows")

    def test_the_header_is_64_bytes_and_wire_is_protocol_2(self):
        self.assertEqual(wire.WIRE_PROTO, 2)
        self.assertEqual(wire.HEADER.size, 64)
        self.assertEqual(len(wire.encode(wire.PING)), 64)

    def test_a_failed_header_flag_reads_back(self):
        left, right = self.pair()
        wire.write_all(left, wire.encode(wire.GROW, flags=wire.FAIL, seq=1, a=4096))
        header, payload = wire.read_message(right)
        self.assertTrue(header.failed)
        self.assertEqual(payload, b"")

    def test_a_clean_end_reads_none(self):
        left, right = self.pair()
        left.close()
        self.assertIsNone(wire.read_message(right))

    def test_a_truncated_header_is_an_error(self):
        left, right = self.pair()
        left.sendall(b"KP")
        left.close()
        with self.assertRaises(ValueError):
            wire.read_header(right)

    def test_is_pass_names_only_the_three_pass_ops(self):
        self.assertTrue(
            all(wire.is_pass(op) for op in (wire.STEP, wire.PREFILL, wire.VERIFY))
        )
        self.assertFalse(
            any(wire.is_pass(op) for op in (wire.HELLO, wire.PING, wire.GROW))
        )


if __name__ == "__main__":
    unittest.main()
