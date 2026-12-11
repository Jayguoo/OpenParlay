import json
import unittest

from openparlay import tools as t
from openparlay.web import App


def app():
    return App(db=":memory:", payouts_dir=".", archive_dir=".")


class FormatsTest(unittest.TestCase):
    def test_round_trips(self):
        for a in (150, -110, 200, -250, 100, 1000):
            d = t.to_decimal(a)
            self.assertAlmostEqual(t.odds_to_american(d, "decimal"), a, places=6)
            frac = t.format_odds(d, "fractional")
            self.assertAlmostEqual(t.odds_to_american(frac, "fractional"), a, places=6)
            self.assertAlmostEqual(t.to_decimal(t.odds_to_american(t.format_odds(d, "decimal"), "decimal")), d)

    def test_fractional_parsing_and_reduction(self):
        self.assertAlmostEqual(t.odds_to_american("5/2", "fractional"), 250)
        self.assertAlmostEqual(t.odds_to_american("evens", "fractional"), 100)
        self.assertAlmostEqual(t.odds_to_american("1/2", "fractional"), -200)
        self.assertEqual(t.format_odds(3.5, "fractional"), "5/2")
        self.assertEqual(t.format_odds(2.0, "fractional"), "1/1")
        for bad in ("5/0", "abc", "-1/2", "0/3", "1/2/3", "5/"):
            with self.assertRaises(ValueError):
                t.odds_to_american(bad, "fractional")
        with self.assertRaises(ValueError):
            t.odds_to_american("1.0", "decimal")

    def test_parse_field_formats(self):
        self.assertEqual(t.parse_field("list", "5/2, 1/2", "fractional", True), [250.0, -200.0])
        self.assertEqual(t.parse_field("num", "-110", "american", True), -110.0)
        self.assertEqual(t.parse_field("num", "5", "fractional", False), 5.0)  # non-odds fields ignore format
        self.assertIsNone(t.parse_field("opt", "", "decimal", True))

    def test_unknown_format_rejected(self):
        with self.assertRaises(ValueError):
            app().tools_calc(dict(kind="parlay", odds_format="nope"))

    def test_omitted_format_unchanged(self):
        a = app()
        base = a.tools_calc(dict(kind="parlay", stake="10", odds="+150, -110, +200", boost=""))
        same = a.tools_calc(dict(kind="parlay", stake="10", odds="+150, -110, +200", boost="", odds_format="american"))
        self.assertEqual(base, same)
        self.assertEqual(f"{base['american']:.2f}", "1331.82")
        self.assertEqual(f"{base['profit']:.2f}", "133.18")

    def test_decimal_and_fractional_input_same_result(self):
        a = app()
        base = a.tools_calc(dict(kind="parlay", stake="10", odds="+150, -110, +200", boost=""))
        dec = a.tools_calc(dict(kind="parlay", stake="10", odds="2.5, 1.909090909090909, 3", boost="",
                                odds_format="decimal"))
        self.assertAlmostEqual(dec["profit"], base["profit"], places=6)
        fr = a.tools_calc(dict(kind="parlay", stake="10", odds="3/2, 10/11, 2/1", boost="", odds_format="fractional"))
        self.assertAlmostEqual(fr["profit"], base["profit"], places=6)

    def test_output_in_chosen_format(self):
        a = app()
        out = a.tools_calc(dict(kind="parlay", stake="10", odds="3/2, 10/11, 2/1", boost="", odds_format="fractional"))
        self.assertNotIn("american", out)
        self.assertEqual(out["fractional"], t.format_odds(out["decimal"], "fractional"))
        out = a.tools_calc(dict(kind="novig", a="4/6", b="13/10", odds_format="fractional"))
        self.assertRegex(out["side_1"], r"^\d+\.\d\d% \(\d+/\d+\)$")
        out = a.tools_calc(dict(kind="novig", a="1.5", b="2.3", odds_format="decimal"))
        self.assertRegex(out["side_1"], r"\(\d\.\d\d\)")

    def test_meta_flags_odds_fields(self):
        meta = app().tools_meta()
        flags = {(k, f["key"]) for k, c in meta.items() for f in c["fields"] if f["odds"]}
        self.assertEqual(flags, t.ODDS_FIELDS)
        self.assertIn(("parlay", "odds"), flags)
        self.assertNotIn(("parlay", "stake"), flags)
        for c in t.CALCULATORS.values():
            for _key, _label, _kind, _default in c["fields"]:  # still plain 4-tuples
                pass


if __name__ == "__main__":
    unittest.main()
