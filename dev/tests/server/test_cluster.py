import json
import unittest

from server import cluster
from server.cluster import PeerInfo


def peer(**kw):
    base = dict(
        id="a1",
        name="Studio",
        chip="Apple M3 Ultra",
        ram_gb=512,
        budget_gb=450,
        free_gb=100,
        model="qwen3.8-flash-next:4bit",
        whole=True,
        tok_s=80.0,
        version="1.8.2",
        port=8000,
        host="10.0.0.2",
        rtt_ms=2.0,
        link="Wi-Fi",
    )
    base.update(kw)
    return PeerInfo(**base)


class PairingTests(unittest.TestCase):
    def test_pick_pair_takes_the_earliest_streaming_peer_within_the_round_trip(self):
        peers = [
            peer(whole=False, model="m:4bit", rtt_ms=30, id="far", since=0),
            peer(whole=False, model="m:4bit", rtt_ms=2, id="later", since=5),
            peer(whole=False, model="m:4bit", rtt_ms=2, id="first", since=1),
        ]
        self.assertEqual(cluster.pick_pair(peers, "m:4bit").since, 1)

    def test_pick_pair_skips_a_peer_that_is_no_pair(self):
        peers = [
            peer(whole=True, id="whole"),
            peer(whole=False, routes_to="x", id="routes"),
            peer(whole=False, stage_port=9330, id="stage"),
            peer(whole=False, model="other:4bit", id="other"),
            peer(whole=False, rtt_ms=40, id="slow"),
        ]
        self.assertIsNone(cluster.pick_pair(peers, "m:4bit"))

    def test_pick_head_for_stage_skips_a_head_that_is_not_streamed_alone(self):
        peers = [
            peer(whole=True, id="whole", since=1),
            peer(whole=False, routes_to="x", id="routes", since=2),
            peer(whole=False, rtt_ms=3, since=9, id="head"),
        ]
        self.assertEqual(
            cluster.pick_head_for_stage(peers, "qwen3.8-flash-next:4bit").since, 9
        )


class TxtTests(unittest.TestCase):
    def test_txt_round_trips_the_short_fields(self):
        m = peer(model="qwen3.8-27b:4bit", whole=False, tok_s=61.0, ram_gb=64)
        back = cluster.decode_txt(cluster.encode_txt(m))
        self.assertEqual(back.proto, 1)
        self.assertEqual(back.id, "a1")
        self.assertEqual(back.model, "qwen3.8-27b:4bit")
        self.assertFalse(back.whole)
        self.assertEqual(back.ram_gb, 64)
        self.assertEqual(back.tok_s, 61)

    def test_txt_record_without_proto_is_not_a_splash_server(self):
        self.assertEqual(cluster.decode_txt(b"\x05id=abc").proto, 0)

    def test_txt_values_are_capped_at_255_bytes_per_string(self):
        m = peer(model="m" * 400)
        data = cluster.encode_txt(m)
        lengths = []
        i = 0
        while i < len(data):
            n = data[i]
            self.assertLessEqual(n, 255)
            lengths.append(n)
            i += 1 + n
        self.assertIn(255, lengths)


class JsonTests(unittest.TestCase):
    def test_json_round_trips_every_field_and_keeps_unknown_ones(self):
        m = peer()
        m.extra = {"future": 1}
        j = cluster.to_json(m)
        self.assertEqual(j["model"], m.model)
        self.assertEqual(j["future"], 1)
        self.assertEqual(cluster.from_json(j), m)

    def test_mistyped_fields_stay_at_defaults(self):
        m = cluster.from_json(
            {
                "proto": "x",
                "port": -5,
                "stage_port": 70000,
                "whole": "yes",
                "rtt_ms": 1e9,
            }
        )
        self.assertEqual(m.proto, 0)
        self.assertEqual(m.port, 0)
        self.assertEqual(m.stage_port, 0)
        self.assertFalse(m.whole)
        self.assertEqual(m.rtt_ms, 0.0)
        self.assertEqual(cluster.from_json({"stage_port": -3}).stage_port, 0)
        m = cluster.from_json({"ram_gb": True, "tok_s": True, "since": True})
        self.assertEqual((m.ram_gb, m.tok_s, m.since), (0.0, 0.0, 0.0))

    def test_huge_integers_do_not_overflow(self):
        huge = b"1" + b"0" * 400
        m = cluster.parse_cluster(b'{"ram_gb": ' + huge + b', "since": ' + huge + b"}")
        self.assertIsInstance(m, PeerInfo)
        self.assertEqual(m.ram_gb, 0.0)
        self.assertEqual(m.since, 0.0)

    def test_parse_cluster_refuses_oversized_deep_and_non_json_bodies(self):
        self.assertIsNone(cluster.parse_cluster(b"[" * 20 + b"]" * 20))
        self.assertIsNone(cluster.parse_cluster(b"not json"))
        oversized = b'{"id":"' + b"a" * (64 << 10) + b'"}'
        self.assertIsNone(cluster.parse_cluster(oversized))
        body = json.dumps(cluster.to_json(peer())).encode()
        self.assertEqual(cluster.parse_cluster(body).id, "a1")


class ModelNameTests(unittest.TestCase):
    def test_model_base_and_variant_split_at_the_colon(self):
        self.assertEqual(
            cluster.model_base("Qwen3.8-Flash-Next:4bit"), "qwen3.8-flash-next"
        )
        self.assertEqual(cluster.model_variant("Qwen3.8-Flash-Next:4bit"), "4bit")
        self.assertEqual(cluster.model_variant("owner/repo"), "")
        self.assertEqual(cluster.model_base("owner/repo"), "owner/repo")

    def test_precision_rank_orders_variants(self):
        self.assertEqual(cluster.precision_rank("bf16"), 16)
        self.assertEqual(cluster.precision_rank("4bit"), 4)
        self.assertEqual(cluster.precision_rank("q2_0"), 2)
        self.assertEqual(cluster.precision_rank("16gb"), 2)
        self.assertEqual(cluster.precision_rank("mystery"), 0)


class PickServerTests(unittest.TestCase):
    def test_runs_whole_here_never_routes(self):
        self.assertIsNone(
            cluster.pick_server([peer()], "qwen3.8-flash-next:4bit", True)
        )

    def test_picks_same_variant_then_lowest_rtt_then_fastest(self):
        a = peer(id="a", rtt_ms=5.0, tok_s=90)
        b = peer(id="b", rtt_ms=2.0, tok_s=50)
        self.assertEqual(
            cluster.pick_server([a, b], "qwen3.8-flash-next:4bit", False).id, "b"
        )
        c = peer(id="c", rtt_ms=2.0, tok_s=70)
        self.assertEqual(
            cluster.pick_server([a, b, c], "qwen3.8-flash-next:4bit", False).id, "c"
        )

    def test_prefers_same_variant_over_more_precise_other_variant(self):
        same = peer(id="same", model="qwen3.8-flash-next:4bit", rtt_ms=9.0)
        precise = peer(id="precise", model="qwen3.8-flash-next:bf16", rtt_ms=1.0)
        self.assertEqual(
            cluster.pick_server([precise, same], "qwen3.8-flash-next:4bit", False).id,
            "same",
        )

    def test_skips_not_whole_not_answering_other_model_and_proxies(self):
        good = peer(id="good")
        for bad in (
            peer(id="streams", whole=False),
            peer(id="down", rtt_ms=-1),
            peer(id="other", model="qwen3.8-27b:4bit"),
            peer(id="proxy", routes_to="Studio"),
            peer(id="nohost", host=""),
            peer(id="noport", port=0),
            # A stage holds a run of the layers: it streams nothing yet runs
            # no model of its own.
            peer(id="stage", stage_port=9330),
        ):
            self.assertEqual(
                cluster.pick_server([bad, good], "qwen3.8-flash-next:4bit", False).id,
                "good",
                bad.id,
            )

    def test_no_peer_returns_none(self):
        self.assertIsNone(cluster.pick_server([], "qwen3.8-flash-next:4bit", False))
        self.assertIsNone(cluster.pick_server([peer()], "", False))


class TextTests(unittest.TestCase):
    def test_describe_and_how_it_runs(self):
        self.assertEqual(cluster.describe(peer()), "Studio (M3 Ultra, 512 GB)")
        self.assertEqual(cluster.how_it_runs(peer()), "in memory")
        self.assertEqual(cluster.how_it_runs(peer(whole=False)), "streams from SSD")
        self.assertEqual(cluster.how_it_runs(peer(routes_to="Other")), "proxy")
        self.assertEqual(cluster.how_it_runs(peer(model="")), "")

    def test_format_table_lists_this_mac_first_then_others_by_name(self):
        here = peer(name="Here", host="127.0.0.1", link="this Mac")
        lines = cluster.format_table(here, [here, peer(name="b"), peer(name="A")], 120)
        self.assertIn("Mac", lines[0])
        self.assertIn("Here", lines[1])
        self.assertEqual([lines[2].split()[0], lines[3].split()[0]], ["A", "b"])
