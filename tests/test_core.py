import math
import unittest
from fractions import Fraction as F

from signalerasure_lab.core import (
    census, erasure_axis, lloyd_max_gaussian, scaling_toy, damage_ratio,
    reproduction, direction, neuron_concentration, kv_cache,
    kv_denominator_check, model_range,
)


class TestCensus(unittest.TestCase):
    def test_full_factorial(self):
        c = census()
        self.assertEqual(c["full_factorial"], 690)
        self.assertEqual(c["fraction_of_full"], F(2, 3))
        self.assertEqual(c["per_compressor"], 20)
        self.assertEqual(c["per_llm"], 92)
        self.assertEqual(c["per_depth"], F(460, 3))


class TestErasureAxis(unittest.TestCase):
    def test_axis(self):
        a = erasure_axis()
        self.assertEqual(a["1bit"]["retained"], F(16, 25))
        self.assertEqual(a["1bit"]["rescale_to_undo"], F(25, 16))
        self.assertEqual(a["3bit"]["rescale_to_undo"], F(100, 97))
        self.assertIsNone(a["drop_dim"]["rescale_to_undo"])
        self.assertEqual(a["ratio_1bit_over_3bit"], 12)
        self.assertEqual(a["ratio_drop_over_1bit"], F(25, 9))


class TestLloydMaxToy(unittest.TestCase):
    def test_1bit_matches_36_percent(self):
        r = lloyd_max_gaussian(1)
        self.assertAlmostEqual(r["erasure"], 1 - 2 / math.pi, places=12)
        self.assertEqual(round(r["erasure"] * 100), 36)

    def test_3bit_matches_3_percent(self):
        r = lloyd_max_gaussian(3)
        self.assertAlmostEqual(r["erasure"], 0.0345478, places=6)
        self.assertEqual(round(r["erasure"] * 100), 3)

    def test_erasure_equals_mse(self):
        for bits in (1, 2, 3, 4):
            r = lloyd_max_gaussian(bits)
            self.assertAlmostEqual(r["erasure"], r["mse"], places=15)
            self.assertAlmostEqual(r["retained"] + r["mse"], 1.0, places=12)


class TestScalingToy(unittest.TestCase):
    def test_implied_weight_inside_damage_range(self):
        t = scaling_toy()
        self.assertAlmostEqual(t["s_for_plus16_mse"], 1.3022, places=3)
        self.assertAlmostEqual(t["implied_w"], 6.899, places=2)
        self.assertTrue(t["w_in_damage_range"])

    def test_full_undo_costs_more_mse(self):
        t = scaling_toy()
        self.assertAlmostEqual(t["s_full_undo"], math.pi / 2, places=12)
        self.assertAlmostEqual(t["mse_full_undo_ratio"], math.pi / 2, places=12)


class TestDamageRatio(unittest.TestCase):
    def test_width(self):
        d = damage_ratio()
        self.assertEqual(d["width_ratio"], F(117, 55))
        self.assertAlmostEqual(d["geometric_mean"], 8.022, places=2)


class TestReproduction(unittest.TestCase):
    def test_counts(self):
        r = reproduction()
        self.assertEqual(r["within_counts"], [440, 441, 442, 443])
        self.assertEqual(r["magnitude_counts"], [164, 165, 166, 167])
        self.assertEqual(r["gap_points"], 60)
        self.assertEqual(r["ratio"], F(8, 3))

    def test_wilson_separated(self):
        r = reproduction()
        self.assertGreater(r["wilson_within_mid"][0],
                           r["wilson_magnitude_mid"][1])


class TestDirection(unittest.TestCase):
    def test_15_of_15(self):
        d = direction()
        self.assertEqual(d["coin_flip_p"], F(1, 32768))
        self.assertAlmostEqual(d["clopper_pearson_lower_95"], 0.8190, places=3)
        self.assertEqual(d["n_for_lower_above_90"], 29)
        self.assertEqual(d["n_for_lower_above_95"], 59)


class TestNeurons(unittest.TestCase):
    def test_concentration(self):
        n = neuron_concentration()
        self.assertEqual(n["lo"]["enrichment_vs_uniform"], F(19, 5))
        self.assertEqual(n["hi"]["enrichment_vs_uniform"], F(91, 20))
        self.assertEqual(n["lo"]["per_neuron_active_over_inactive"], F(38, 3))
        self.assertEqual(n["hi"]["per_neuron_active_over_inactive"], F(364, 9))


class TestKVCache(unittest.TestCase):
    def test_1bit(self):
        k = kv_cache()["1bit"]
        self.assertEqual(k["gain_points"], F(201, 10))
        self.assertEqual(k["gap_closed"], F(201, 392))
        self.assertEqual(k["odds_ratio"], F(28919, 12169))
        self.assertEqual(k["memory_vs_fp16"], 16)

    def test_1p5bit(self):
        k = kv_cache()["1.5bit"]
        self.assertEqual(k["gain_points"], F(101, 10))
        self.assertEqual(k["gap_closed"], F(101, 146))
        self.assertEqual(k["retained_vs_uncompressed"], F(14, 15))
        self.assertEqual(k["memory_vs_fp16"], F(32, 3))

    def test_denominator_consistency(self):
        d = kv_denominator_check()
        self.assertTrue(d["all_consistent"])
        self.assertEqual([r["counts"] for r in d["rows"]],
                         [[419, 420], [718], [784, 785], [934, 935], [1001]])


class TestModelRange(unittest.TestCase):
    def test_range(self):
        m = model_range()
        self.assertEqual(m["size_ratio"], F(75, 2))
        self.assertEqual(m["penalty_llms"], 19)


if __name__ == "__main__":
    unittest.main()
