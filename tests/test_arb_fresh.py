import unittest
from datetime import datetime, timedelta, timezone

from openparlay import tools as t

NOW = datetime(2030, 1, 1, 12, 0, 0, tzinfo=timezone.utc)


def stamp(age):
    return (NOW - timedelta(seconds=age)).isoformat().replace("+00:00", "Z")


def event(x_age, y_age, field="bookmaker"):
    """x and y quote opposite sides at arb prices; ages in seconds (None = no timestamp)."""
    books = []
    for key, (a, h), age in (("x", (2.2, 1.7), x_age), ("y", (1.7, 2.2), y_age)):
        bk = dict(key=key, markets=[dict(key="h2h", outcomes=[dict(name="A", price=a), dict(name="H", price=h)])])
        if age is not None:
            target = bk if field == "bookmaker" else bk["markets"][0]
            target["last_update"] = stamp(age)
        books.append(bk)
    return dict(id="e1", sport_key="basketball_nba", away_team="A", home_team="H",
                commence_time="2030-01-02T00:00:00Z", bookmakers=books)


class ArbFreshnessTest(unittest.TestCase):
    def test_equal_age_accepted_and_labelled(self):
        found = t.find_arbs([event(30, 30)], now=NOW)
        self.assertEqual(len(found), 1)
        a = found[0]
        self.assertIs(a["indicative"], True)
        self.assertEqual(a["oldest_age_seconds"], 30)
        self.assertTrue(any("settlement" in c for c in a["caveats"]))

    def test_market_level_timestamp_accepted(self):
        self.assertEqual(len(t.find_arbs([event(10, 10, "market")], now=NOW)), 1)

    def test_stale_fresh_mix_rejected(self):
        self.assertEqual(t.find_arbs([event(10, 290)], now=NOW), [])  # both under max age, spread 280s > 120s
        self.assertEqual(t.find_arbs([event(10, 400)], now=NOW), [])  # one beyond max age

    def test_all_stale_rejected(self):
        self.assertEqual(t.find_arbs([event(600, 600)], now=NOW), [])

    def test_missing_or_bad_timestamps_rejected(self):
        self.assertEqual(t.find_arbs([event(None, None)], now=NOW), [])
        self.assertEqual(t.find_arbs([event(10, None)], now=NOW), [])
        bad = event(10, 10)
        bad["bookmakers"][1]["last_update"] = "yesterday-ish"
        self.assertEqual(t.find_arbs([bad], now=NOW), [])
        naive = event(10, 10)
        naive["bookmakers"][1]["last_update"] = "2030-01-01T11:59:50"  # no timezone: ambiguous
        self.assertEqual(t.find_arbs([naive], now=NOW), [])

    def test_parameters_are_respected(self):
        self.assertEqual(len(t.find_arbs([event(10, 290)], now=NOW, max_spread_seconds=300)), 1)
        self.assertEqual(t.find_arbs([event(30, 30)], now=NOW, max_age_seconds=10), [])
        with self.assertRaises(ValueError):
            t.find_arbs([], max_age_seconds=-1)

    def test_stale_book_does_not_hide_fresh_pair(self):
        e = event(10, 10)
        e["bookmakers"].append(dict(key="z", last_update=stamp(900), markets=[dict(key="h2h", outcomes=[
            dict(name="A", price=9.0), dict(name="H", price=9.0)])]))
        found = t.find_arbs([e], now=NOW)
        self.assertEqual({l["book"] for l in found[0]["legs"]}, {"x", "y"})


if __name__ == "__main__":
    unittest.main()
