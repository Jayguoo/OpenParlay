import json
import unittest
from pathlib import Path

from openparlay import tools as t

d = t.to_decimal
TABLE = json.loads((Path(t.__file__).with_name("margins.json")).read_text())["buckets"]


def hp_value(spread):
    """Value of the half point: price of the favorite at spread-0.5 minus at spread, in probability points."""
    r = t.half_point("NFL", spread, d(-110), d(-110))
    return r["minus_half"]["fair_prob_pct"] - r["same"]["fair_prob_pct"]


class SpreadsTest(unittest.TestCase):
    def test_key_numbers_worth_more(self):
        v = {s: hp_value(s) for s in (3, 4, 7, 9)}
        print("half-point value (pct pts, -110/-110):", {s: round(x, 2) for s, x in v.items()})
        self.assertGreater(v[3], 1.5 * v[4])
        self.assertGreater(v[7], 1.5 * v[9])
        self.assertGreater(v[3], v[7])
        # table sanity: the spike really is in the data (P(margin==3 | spread 3) > 7%)
        c = TABLE["3"]["margins"]
        self.assertGreater(c["3"] / sum(c.values()), .07)

    def test_same_line_equals_devigged_market(self):
        for spread in (1, 3, 6.5, 7, 10, 14):
            for fave, dog in ((-110, -110), (-150, 130), (-125, 105)):
                p = t.devig([d(fave), d(dog)])[0] * 100
                r = t.half_point("NFL", spread, d(fave), d(dog))
                self.assertAlmostEqual(r["same"]["fair_prob_pct"], p, places=6)
                self.assertTrue(r["same"]["model"].startswith("empirical NFL"))

    def test_monotone_in_spread(self):
        ml = [t.spread_to_moneyline("NFL", s)["favorite_win_pct"] for s in range(0, 18)]
        self.assertEqual(ml, sorted(ml))
        self.assertGreater(ml[3], 50)
        r = t.half_point("NFL", 3, d(-110), d(-110))
        self.assertGreater(r["minus_half"]["fair_prob_pct"], r["same"]["fair_prob_pct"])
        self.assertGreater(r["same"]["fair_prob_pct"], r["plus_half"]["fair_prob_pct"])

    def test_sign_convention(self):
        self.assertEqual(t.spread_to_moneyline("NFL", -3), t.spread_to_moneyline("NFL", 3))

    def test_signed_half_points(self):
        for league in ("NFL", "NBA"):
            positive = t.half_point(league, 3, d(-110), d(-110))
            negative = t.half_point(league, -3, d(-110), d(-110))
            self.assertEqual(negative["minus_half"]["line"], -3.5)
            self.assertEqual(negative["plus_half"]["line"], -2.5)
            self.assertGreater(negative["plus_half"]["fair_prob_pct"], negative["minus_half"]["fair_prob_pct"])
            self.assertAlmostEqual(negative["plus_half"]["fair_prob_pct"], positive["minus_half"]["fair_prob_pct"])
            self.assertAlmostEqual(negative["minus_half"]["fair_prob_pct"], positive["plus_half"]["fair_prob_pct"])

    def test_nfl_range(self):
        for spread in (17.5, -17.5, 20, -20):
            with self.subTest(spread=spread):
                with self.assertRaises(ValueError):
                    t.spread_to_moneyline("NFL", spread)
                with self.assertRaises(ValueError):
                    t.half_point("NFL", spread, d(-110), d(-110))
        t.spread_to_moneyline("NFL", 17)
        t.half_point("NFL", -17, d(-110), d(-110))

    def test_other_leagues_use_normal(self):
        for lg in ("NBA", "NCAAF", "NCAAB"):
            self.assertEqual(t.spread_to_moneyline(lg, 3)["model"], "normal approximation")
            self.assertEqual(t.half_point(lg, 3, d(-110), d(-110))["same"]["model"], "normal approximation")
        self.assertIn("empirical", t.spread_to_moneyline("NFL", 3)["model"])


if __name__ == "__main__":
    unittest.main()
