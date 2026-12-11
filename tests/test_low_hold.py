import unittest
from datetime import datetime, timezone

from openparlay.low_hold import scan_low_hold
from openparlay.market import MarketQuote

NOW = datetime(2026, 1, 1, 12, tzinfo=timezone.utc)


def quote(**changes):
    data = dict(player_id="p", league="MLB", game_id="g", market="batter_hits",
                line=1.5, book="book", observed_at=NOW, over_decimal=2.0, under_decimal=1.95)
    return MarketQuote(**(data | changes))


class LowHoldTests(unittest.TestCase):
    def test_two_sides_same_book(self):
        result = scan_low_hold([quote()], as_of=NOW)
        self.assertEqual(len(result), 1)
        self.assertAlmostEqual(result[0]["hold"], 1 / 2 + 1 / 1.95 - 1)
        self.assertEqual(result[0]["quote"]["book"], "book")
        self.assertIn("indicative", result[0]["limitations"].lower())

    def test_skips_push_and_unknown_settlement(self):
        self.assertEqual(scan_low_hold([quote(line=1), quote(line=1.25),
                                       quote(market="unknown")], as_of=NOW), [])

    def test_latest_not_best_and_excludes_future_or_stale(self):
        rows = [quote(observed_at="2026-01-01T11:59:00Z", over_decimal=2.1),
                quote(over_decimal=1.8),
                quote(book="future", observed_at="2026-01-01T12:01:00Z"),
                quote(book="stale", observed_at="2026-01-01T11:00:00Z")]
        self.assertEqual(scan_low_hold(rows, as_of=NOW, max_hold=0.04), [])

    def test_conflicting_timestamp(self):
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            scan_low_hold([quote(), quote(over_decimal=2.1)], as_of=NOW)

    def test_invalid_limits(self):
        with self.assertRaises(ValueError):
            scan_low_hold([], as_of=NOW, max_age_minutes=-1)
