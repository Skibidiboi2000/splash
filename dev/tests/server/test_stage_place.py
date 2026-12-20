import unittest

from server import stage_place


class PlaceTests(unittest.TestCase):
    def test_layers_go_where_the_pass_is_fastest(self):
        # Two Macs, the second twice as fast: it takes every layer it can,
        # and the head keeps its minimum.
        layers = [stage_place.LayerCost(weights=100, decode=100) for _ in range(6)]
        members = [
            stage_place.Member("head", mem=1e9, gbs=100),
            stage_place.Member("stage", mem=1e9, gbs=200),
        ]
        p = stage_place.place(layers, stage_place.LayerCost(0, 0), 1, members)
        self.assertTrue(p.fits)
        self.assertEqual(p.lo, [0, 1, 6])

    def test_a_member_that_cannot_hold_a_layer_is_no_placement(self):
        layers = [stage_place.LayerCost(weights=100, decode=100) for _ in range(4)]
        members = [
            stage_place.Member("head", mem=50, gbs=100),
            stage_place.Member("stage", mem=1e9, gbs=100),
        ]
        self.assertFalse(
            stage_place.place(layers, stage_place.LayerCost(0, 0), 1, members).fits
        )

    def test_the_heads_own_weights_count_against_its_memory(self):
        layers = [stage_place.LayerCost(weights=100, decode=100) for _ in range(2)]
        members = [
            stage_place.Member("head", mem=150, gbs=100),
            stage_place.Member("stage", mem=1e9, gbs=100),
        ]
        # The head's own 100 leaves room for no layer in its 150, and it must
        # keep one: no placement, though the same head without its own
        # weights would fit one.
        p = stage_place.place(layers, stage_place.LayerCost(100, 0), 1, members)
        self.assertFalse(p.fits)

    def test_the_head_keeps_its_minimum(self):
        layers = [stage_place.LayerCost(weights=100, decode=100) for _ in range(4)]
        members = [
            stage_place.Member("head", mem=1e9, gbs=100),
            stage_place.Member("stage", mem=1e9, gbs=100),
        ]
        p = stage_place.place(layers, stage_place.LayerCost(0, 0), 2, members)
        self.assertGreaterEqual(p.lo[1], 2)

    def test_each_mac_gets_at_least_one_layer(self):
        layers = [stage_place.LayerCost(weights=100, decode=100) for _ in range(2)]
        members = [
            stage_place.Member("head", mem=1e9, gbs=100),
            stage_place.Member("stage", mem=1e9, gbs=100),
        ]
        p = stage_place.place(layers, stage_place.LayerCost(0, 0), 1, members)
        self.assertTrue(p.fits)
        self.assertEqual(p.lo, [0, 1, 2])

    def test_more_macs_than_layers_is_no_placement(self):
        layers = [stage_place.LayerCost(weights=100, decode=100)]
        members = [
            stage_place.Member("head", mem=1e9, gbs=100),
            stage_place.Member("stage", mem=1e9, gbs=100),
        ]
        self.assertFalse(
            stage_place.place(layers, stage_place.LayerCost(0, 0), 1, members).fits
        )

    def test_a_tie_keeps_the_most_free_memory(self):
        # Equal speeds: the run whose members keep the most free memory wins,
        # which spreads the weights by what each holds.
        layers = [stage_place.LayerCost(weights=100, decode=100) for _ in range(4)]
        members = [
            stage_place.Member("head", mem=400, gbs=100),
            stage_place.Member("stage", mem=1e9, gbs=100),
        ]
        p = stage_place.place(layers, stage_place.LayerCost(0, 0), 1, members)
        self.assertTrue(p.fits)
        self.assertEqual(p.lo[1], 1)


if __name__ == "__main__":
    unittest.main()
