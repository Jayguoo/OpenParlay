import os
import unittest

from openparlay import tools as t


def now_iso():
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat()  # find_arbs rejects quotes without a fresh timestamp


def ev(books):
    return dict(id="e1", sport_key="basketball_nba", away_team="A", home_team="H", commence_time="2030-01-01T00:00:00Z",
                bookmakers=[dict(key=k, last_update=now_iso(), markets=[dict(key="h2h", outcomes=[
                    dict(name="A", price=a), dict(name="H", price=h)])]) for k, (a, h) in books.items()])


class ToolsTest(unittest.TestCase):
    def test_conversion_roundtrip(self):
        self.assertAlmostEqual(t.to_decimal(150), 2.5)
        self.assertAlmostEqual(t.to_decimal(-200), 1.5)
        self.assertEqual(t.to_american(2.5), 150)
        self.assertEqual(t.to_american(1.5), -200)
        with self.assertRaises(ValueError):
            t.to_decimal(50)

    def test_parlay_and_boost(self):
        p = t.parlay(10, [2.0, 2.0, 2.0])
        self.assertAlmostEqual(p["payout"], 80)
        self.assertAlmostEqual(p["profit"], 70)
        self.assertAlmostEqual(t.parlay(10, [2.0, 2.0], boost=50)["profit"], 30 * 1.5)

    def test_matches_oddsjam_live_values(self):
        # Captured from oddsjam.com/betting-calculators/parlay
        p = t.parlay(10, [t.to_decimal(x) for x in (150, -110, 200)])
        self.assertEqual((f"{p['american']:.2f}", f"{p['profit']:.2f}", f"{p['payout']:.2f}"),
                         ("1331.82", "133.18", "143.18"))
        p = t.parlay(25, [t.to_decimal(x) for x in (-500, -300)])
        self.assertEqual((f"{p['american']:.2f}", f"{p['profit']:.2f}", f"{p['payout']:.2f}"),
                         ("-166.67", "15.00", "40.00"))

    def test_other_calculators_match_oddsjam_live_values(self):
        d = t.to_decimal
        self.assertAlmostEqual(t.expected_value(100, d(150), 40), 0)
        self.assertAlmostEqual(t.expected_value(50, d(-110), 55), 2.5)
        k = t.kelly(.25, d(150), 50)
        self.assertEqual((f"{k['ev_pct']:.2f}", f"{k['fraction_pct']:.2f}", f"{k['wager']:.2f}"),
                         ("25.00", "4.17", "208.33"))
        nv = t.no_vig([d(-150), d(130)])
        self.assertEqual([(f"{s['prob_pct']:.2f}", s["american"]) for s in nv], [("57.98", -138), ("42.02", 138)])
        b = t.bonus_conversion(100, d(200), d(-220))
        self.assertEqual((f"{b['hedge_stake']:.2f}", f"{b['profit']:.2f}", f"{b['profit_pct']:.2f}"),
                         ("137.50", "62.50", "62.50"))

    def test_hedge_pair_matches_oddsjam_live_values(self):
        d = t.to_decimal
        h = t.hedge_pair(d(300), d(-150), stake_a=100)
        self.assertEqual((f"{h['stake_b']:.2f}", f"{h['payout']:.2f}"), ("240.00", "400.00"))
        h = t.hedge_pair(d(150), d(120), stake_a=50)
        self.assertEqual((f"{h['stake_b']:.2f}", f"{h['payout']:.2f}"), ("56.82", "125.00"))
        h = t.hedge_pair(d(150), d(120), stake_b=50)
        self.assertEqual((f"{h['stake_a']:.2f}", f"{h['payout']:.2f}"), ("44.00", "110.00"))
        h = t.hedge_pair(d(200), d(-110), stake_a=100)
        self.assertEqual((f"{h['stake_b']:.2f}", f"{h['total_stake']:.2f}", f"{h['profit']:.2f}", f"{h['profit_pct']:.2f}"),
                         ("157.14", "257.14", "42.86", "14.29"))

    def test_odds_converter_matches_oddsjam_live_values(self):
        for kwargs in (dict(american=150), dict(decimal=2.5), dict(prob=40)):
            o = t.odds_convert(**kwargs)
            self.assertEqual((f"{o['decimal']:.2f}", f"{o['probability_pct']:.2f}"), ("2.50", "40.00"))
        self.assertEqual(f"{t.odds_convert(decimal=4.5)['probability_pct']:.2f}", "22.22")  # live: fraction 3.5 -> decimal 4.50
        with self.assertRaises(ValueError):
            t.odds_convert(american=100, decimal=2)

    def test_half_point_model_properties(self):
        d = t.to_decimal
        r = t.half_point("NFL", 3, d(-110), d(-110))
        self.assertAlmostEqual(r["same"]["fair_prob_pct"], 50, places=6)  # anchored to the market price
        self.assertGreater(r["minus_half"]["fair_prob_pct"], 50)          # easier line is likelier
        self.assertLess(r["plus_half"]["fair_prob_pct"], 50)
        ml = t.spread_to_moneyline("NFL", 3)
        self.assertGreater(ml["favorite_win_pct"], 50)
        self.assertLess(t.spread_to_moneyline("NFL", 3)["favorite_win_pct"], t.spread_to_moneyline("NFL", 7)["favorite_win_pct"])
        with self.assertRaises(ValueError):
            t.spread_to_moneyline("MLB", 1)

    def test_round_robin_matches_oddsjam_live_values(self):
        d = t.to_decimal
        five = [d(-110)] * 5
        r = t.round_robin(1, five, 4)
        self.assertEqual((f"{r['max_win']:.2f}", f"{r['total_risk']:.2f}"), ("61.42", "5.00"))
        mixed = [d(200)] + [d(-110)] * 4
        for results, expected in ((None, "917.78"), (["L", "W", "W", "W", "W"], "82.83"),
                                  (["P", "W", "W", "W", "W"], "361.15")):
            r = t.round_robin(10, mixed, 4, results=results)
            self.assertEqual(f"{r['simulated_result']:.2f}", expected)
        r = t.round_robin(10, five, 4, at_most=True)
        self.assertEqual((f"{r['max_win']:.2f}", f"{r['total_risk']:.2f}"), ("1474.42", "250.00"))
        with self.assertRaises(ValueError):
            t.round_robin(1, five, 6)

    def test_prediction_market_and_implied_match_oddsjam_live_values(self):
        p = t.prediction_market(65)
        self.assertEqual((f"{p['american']:.0f}", f"{p['decimal']:.2f}", p["fractional"]), ("-186", "1.54", "7/13"))
        p = t.prediction_market(30)
        self.assertEqual((f"{p['american']:.0f}", f"{p['decimal']:.2f}", p["fractional"]), ("233", "3.33", "7/3"))
        self.assertEqual(t.prediction_market(25)["fractional"], "3/1")
        self.assertEqual(f"{t.implied_probability(t.to_decimal(-200)):.2f}", "66.67")

    def test_hold_and_poisson_match_oddsjam_live_values(self):
        d = t.to_decimal
        self.assertEqual(f"{t.hold([d(-110), d(-110)]):.2f}", "4.76")
        self.assertEqual(f"{t.hold([d(-150), d(130)]):.2f}", "3.48")
        p = t.poisson(2.5, 3)
        self.assertEqual([f"{p[k]:.2f}" for k in ("exactly", "at_least", "at_most")], ["21.38", "45.62", "75.76"])
        p = t.poisson(1.2, 0)
        self.assertEqual([f"{p[k]:.2f}" for k in ("exactly", "at_least", "at_most")], ["30.12", "100.00", "30.12"])

    def test_registry_runs_every_calculator(self):
        for name, c in t.CALCULATORS.items():
            values = {k: t.parse_field(kind, default) for k, _, kind, default in c["fields"]}
            out = c["run"](values)
            self.assertTrue(out, name)
        v = {k: t.parse_field(kind, d) for k, _, kind, d in t.CALCULATORS["parlay"]["fields"]}
        self.assertEqual(f"{t.CALCULATORS['parlay']['run'](v)['american']:.2f}", "1331.82")

    def test_devig_sums_to_one(self):
        self.assertAlmostEqual(sum(t.devig([1.91, 1.91])), 1)
        self.assertAlmostEqual(t.devig([1.91, 1.91])[0], .5)

    def test_arb_found_and_equalized(self):
        r = t.arb([2.1, 2.1], 100)
        self.assertAlmostEqual(r["profit"], 100 / (1 / 2.1 * 2) - 100)
        self.assertAlmostEqual(r["stakes"][0] * 2.1, r["stakes"][1] * 2.1)
        self.assertIsNone(t.arb([1.9, 1.9]))

    def test_find_arbs_picks_best_across_books(self):
        events = [ev({"x": (2.2, 1.7), "y": (1.7, 2.2)})]
        found = t.find_arbs(events)
        self.assertEqual(len(found), 1)
        self.assertEqual({l["book"] for l in found[0]["legs"]}, {"x", "y"})

    def test_power_devig_shrinks_longshots_more_than_multiplicative(self):
        prices = [1.05, 12.0]
        self.assertAlmostEqual(sum(t.devig_power(prices)), 1, places=9)
        self.assertLess(t.devig_power(prices)[1], t.devig(prices)[1])
        self.assertAlmostEqual(t.devig_power([1.91, 1.91])[0], .5, places=9)
        self.assertAlmostEqual(sum(t.devig_power([2.2, 2.2])), 1, places=9)  # under-round: normalize, not raw

    def test_prep_filters_books_and_nets_exchange_commission(self):
        e = ev({"matchbook": (2.0, 2.0), "x": (2.0, 2.0)})
        only = t.prep([e], books={"x"})
        self.assertEqual([b["key"] for b in only[0]["bookmakers"]], ["x"])
        net = t.prep([e])
        price = next(b for b in net[0]["bookmakers"] if b["key"] == "matchbook")["markets"][0]["outcomes"][0]["price"]
        self.assertAlmostEqual(price, 1 + 1.0 * (1 - .02))
        self.assertEqual(e["bookmakers"][0]["markets"][0]["outcomes"][0]["price"], 2.0)  # input untouched

    def test_audit_fixes_math(self):
        self.assertAlmostEqual(sum(t.devig_power([1.01, 1.01])), 1, places=9)
        self.assertAlmostEqual(t.poisson(2.5, 3)["exactly"], 21.3763017, places=5)
        self.assertGreater(t.poisson(1000, 1000)["at_most"], 40)      # no overflow at the cap
        self.assertEqual(t.poisson(0, 0)["exactly"], 100.0)
        five = [2.0] * 5
        with self.assertRaises(ValueError):
            t.round_robin(1, five, 2, results=["WL", "W", "W", "W", "W"])
        with self.assertRaises(ValueError):
            t.round_robin(1, [2.0] * 16, 2)                            # game cap
        with self.assertRaises(ValueError):
            t.round_robin(-1, five, 2)
        for size in (1, 6):
            with self.assertRaises(ValueError):
                t.round_robin(1, five, size)
        self.assertEqual(t.round_robin(1, five, 5)["total_risk"], 1)   # size == n is one parlay
        self.assertEqual(t.round_robin(1, five, 2)["total_risk"], 10)
        with self.assertRaises(ValueError):
            t.round_robin(1, five, 2, results=["W"])

    def test_audit_fixes_player_props_not_merged(self):
        def prop(book, player, over, under):
            return dict(key=book, markets=[dict(key="player_points", outcomes=[
                dict(name="Over", description=player, point=20.5, price=over),
                dict(name="Under", description=player, point=20.5, price=under)])])
        e = dict(id="e1", away_team="A", home_team="H", commence_time="2030-01-01T00:00:00Z",
                 bookmakers=[prop("x", "P1", 2.4, 1.5), prop("y", "P2", 1.5, 2.4)])
        self.assertEqual(t.find_arbs([e]), [])

    def test_parse_field_bounds_and_shapes(self):
        for bad in ("inf", "-inf", "nan", "1e999"):
            with self.assertRaises(ValueError):
                t.parse_field("num", bad)
        with self.assertRaises(ValueError):
            t.parse_field("list", ",".join(["-110"] * 51))
        self.assertEqual(len(t.parse_field("list", ",".join(["-110"] * 50))), 50)
        self.assertEqual(t.parse_field("list", "1\n2"), [1.0, 2.0])
        self.assertEqual(t.parse_field("list", "1,,2, "), [1.0, 2.0])
        self.assertIsNone(t.parse_field("opt", "  "))
        self.assertEqual(t.parse_field("text", "nfl"), "nfl")

    def test_scalar_boundaries(self):
        self.assertEqual(t.to_decimal(100), 2.0)
        self.assertEqual(t.to_decimal(-100), 2.0)
        self.assertEqual(t.to_american(2.0), 100)
        with self.assertRaises(ValueError):
            t.to_american(1)
        self.assertEqual(t.parlay(0, [2.0])["payout"], 0)
        self.assertAlmostEqual(t.parlay(10, [2.0, 2.0], boost=50)["payout"], 10 + 45)
        with self.assertRaises(ValueError):
            t.hedge_pair(2, 2, 10, 10)
        for cents in (0, 100):
            with self.assertRaises(ValueError):
                t.prediction_market(cents)
        self.assertIsInstance(t.prediction_market(65)["american"], int)
        self.assertEqual(t.prediction_market(65)["prob_pct"], 65.0)
        with self.assertRaises(ValueError):
            t.poisson(2, 1.5)
        with self.assertRaises(ValueError):
            t.poisson(-1, 1)
        self.assertEqual(t.kelly(1, 2.0, 40)["fraction_pct"], 0)
        self.assertAlmostEqual(t.kelly(.25, 2.5, 50, bankroll=1000)["wager"], 41.6667, places=3)

    def test_arb_hand_computed(self):
        self.assertIsNone(t.arb([2.0, 2.0]))
        self.assertAlmostEqual(t.arb([2.1, 2.1])["margin_pct"], 5.0)
        self.assertIsNotNone(t.arb([1.99, 2.04]))
        r = t.arb([2.5, 2.0], 90)  # inverse sum 0.9
        self.assertAlmostEqual(r["margin_pct"], 100 / 9)
        self.assertAlmostEqual(r["stakes"][0], 40)
        self.assertAlmostEqual(r["stakes"][1], 50)
        self.assertAlmostEqual(r["profit"], 10)

    def test_finders_sorting_bankroll_and_sharp_rules(self):
        small, big = ev({"x": (2.2, 1.7), "y": (1.7, 2.2)}), ev({"x": (2.5, 1.6), "y": (1.6, 2.5)})
        small["id"], big["id"] = "small", "big"
        found = t.find_arbs([small, big], bankroll=200)
        self.assertEqual([a["event"] for a in found], ["big", "small"])      # biggest margin first
        self.assertAlmostEqual(sum(l["stake"] for l in found[0]["legs"]), 200)
        self.assertEqual(found[0]["game"], "A @ H")
        one_sided = ev({"x": (2.2, 1.7)})
        one_sided["bookmakers"][0]["markets"][0]["outcomes"].pop()
        self.assertEqual(t.find_arbs([one_sided]), [])
        self.assertEqual(t.find_ev([one_sided], sharp="x"), [])
        e = ev({"pinnacle": (1.91, 1.91), "s1": (2.1, 1.7), "s2": (2.3, 1.7)})
        found = t.find_ev([e], min_ev=0)
        self.assertTrue(all(r["book"] != "pinnacle" for r in found))
        self.assertEqual([r["ev_pct"] for r in found], sorted((r["ev_pct"] for r in found), reverse=True))
        top = found[0]
        self.assertEqual((top["book"], top["price"]), ("s2", 2.3))
        self.assertAlmostEqual(top["fair_prob"], .5, places=6)
        self.assertEqual(t.find_ev([ev({"pinnacle": (2.0, 2.0), "s": (2.0, 1.5)})], min_ev=0)[0]["ev_pct"], 0)

    def test_half_point_asymmetric_market(self):
        d = t.to_decimal
        r = t.half_point("NFL", 3, d(-150), d(130))
        self.assertAlmostEqual(r["same"]["fair_prob_pct"], 57.98, places=2)  # the devigged market price
        self.assertEqual((r["minus_half"]["line"], r["plus_half"]["line"]), (2.5, 3.5))
        self.assertLess(r["same"]["fair_american"], 0)                        # favorite
        self.assertGreater(r["minus_half"]["fair_prob_pct"], r["same"]["fair_prob_pct"])
        self.assertGreater(r["same"]["fair_prob_pct"], r["plus_half"]["fair_prob_pct"])
        self.assertNotEqual(t.half_point("NBA", 3, d(-150), d(130))["minus_half"]["fair_prob_pct"],
                            r["minus_half"]["fair_prob_pct"])                 # league changes the spread
        ml = t.spread_to_moneyline("nfl", -3)                                 # lower-case, negative spread
        self.assertEqual(ml, t.spread_to_moneyline("NFL", 3))
        self.assertLess(ml["favorite_fair_american"], 0)
        self.assertGreater(ml["underdog_fair_american"], 0)

    def test_prep_every_exchange_rate(self):
        for book, price in (("betfair_ex_eu", 1.95), ("betfair_ex_uk", 1.95), ("betfair_ex_au", 1.94), ("matchbook", 1.98)):
            net = t.prep([ev({book: (2.0, 2.0)})])[0]["bookmakers"][0]["markets"][0]["outcomes"][0]["price"]
            self.assertAlmostEqual(net, price)

    def test_fetch_odds_url_and_key_handling(self):
        from unittest import mock
        with mock.patch.object(t, "get_json", return_value=([], {"x-requests-remaining": "9"})) as g:
            data, remaining = t.fetch_odds(sport="s_1", api_key="K")
            url = g.call_args[0][0]
            self.assertEqual((data, remaining), ([], "9"))
            self.assertIn("/sports/s_1/odds?", url)
            self.assertIn("apiKey=K", url)
            self.assertIn("oddsFormat=decimal", url)
            with mock.patch.dict(os.environ, {"ODDS_API_KEY": "ENV"}):
                t.fetch_odds(api_key="EXPLICIT")
                self.assertIn("apiKey=EXPLICIT", g.call_args[0][0])
            with mock.patch.dict(os.environ, {}, clear=True):
                with self.assertRaises(ValueError):
                    t.fetch_odds()

    def test_every_calculator_default_matches_a_captured_value(self):
        def run(name):
            c = t.CALCULATORS[name]
            return c["run"]({k: t.parse_field(kind, default) for k, _, kind, default in c["fields"]})
        r = run("hedge")
        self.assertEqual((f"{r['stake_b']:.2f}", f"{r['profit']:.2f}", f"{r['profit_pct']:.2f}"), ("157.14", "42.86", "14.29"))
        self.assertEqual(f"{run('ev')['expected_value']:.2f}", "2.50")
        r = run("kelly")
        self.assertEqual((f"{r['ev_pct']:.2f}", f"{r['fraction_pct']:.2f}", f"{r['wager']:.2f}"), ("25.00", "4.17", "208.33"))
        self.assertEqual(run("novig"), {"side_1": "57.98% (-138)", "side_2": "42.02% (+138)"})
        r = run("bonus")
        self.assertEqual((f"{r['hedge_stake']:.2f}", f"{r['profit']:.2f}"), ("137.50", "62.50"))
        r = run("roundrobin")
        self.assertEqual((f"{r['max_win']:.2f}", f"{r['total_risk']:.2f}"), ("61.42", "5.00"))
        self.assertEqual(f"{run('hold')['hold_pct']:.2f}", "4.76")
        self.assertEqual(f"{run('poisson')['exactly']:.2f}", "21.38")
        self.assertEqual(f"{run('implied')['probability_pct']:.2f}", "66.67")
        self.assertEqual(run("market")["fractional"], "7/13")
        self.assertEqual(f"{run('odds')['decimal']:.2f}", "2.50")
        self.assertEqual(f"{run('parlay')['american']:.2f}", "1331.82")
        self.assertIn("minus_half", run("halfpoint"))
        self.assertIn("favorite_win_pct", run("spreadml"))

    def test_screen_row_fields(self):
        prop = dict(id="e9", away_team="A", home_team="H", commence_time="2030-01-01T00:00:00Z",
                    bookmakers=[dict(key="x", markets=[dict(key="player_points", outcomes=[
                        dict(name="Over", description="P1", point=20.5, price=1.9),
                        dict(name="Under", description="P1", point=20.5, price=1.9)])])])
        row = next(r for r in t.screen([prop]) if r["outcome"] == "Over")
        self.assertEqual((row["game"], row["start"], row["point"], row["description"], row["market"]),
                         ("A @ H", "2030-01-01T00:00:00Z", 20.5, "P1", "player_points"))
        self.assertEqual(row["best"], dict(book="x", price=1.9))

    def test_spreads_pair_across_signs(self):
        def spreads(books):
            return dict(id="s1", sport_key="americanfootball_nfl", away_team="A", home_team="H", commence_time="2030-01-01T00:00:00Z",
                        bookmakers=[dict(key=k, last_update=now_iso(), markets=[dict(key="spreads", outcomes=[
                            dict(name="H", point=-3.5, price=h), dict(name="A", point=3.5, price=a)])])
                                    for k, (h, a) in books.items()])
        found = t.find_arbs([spreads({"x": (2.2, 1.7), "y": (1.7, 2.2)})])
        self.assertEqual(len(found), 1)                       # H -3 at x pairs with A +3 at y
        self.assertEqual({l["book"] for l in found[0]["legs"]}, {"x", "y"})
        self.assertEqual(found[0]["point"], -3.5)

    def test_opposing_spread_configurations_are_independent(self):
        event = ev({})
        event['sport_key'] = 'americanfootball_nfl'
        event['bookmakers'] = [dict(key=book, last_update=now_iso(), markets=[dict(key='spreads', outcomes=[
            dict(name=name, point=point, price=price) for name, point, price in outcomes])])
            for book, outcomes in [
                ('pinnacle', [('H', -3.5, 1.9), ('A', 3.5, 1.9), ('H', 3.5, 1.8), ('A', -3.5, 2.0)]),
                ('soft', [('H', -3.5, 2.2), ('A', 3.5, 2.2), ('H', 3.5, 2.2), ('A', -3.5, 2.2)])]]
        rows = t.find_ev([event], min_ev=-100)
        self.assertEqual(len(rows), 4)
        for row in rows:
            sharp = (1.9, 1.9) if (row['outcome'], row['point']) in {('H', -3.5), ('A', 3.5)} else (1.8, 2.0)
            expected = t.devig_power(sharp)[0 if row['outcome'] == 'H' else 1]
            self.assertAlmostEqual(row['fair_prob'], expected)
        arbs = t.find_arbs([event])
        self.assertEqual(len(arbs), 2)
        self.assertEqual({frozenset((leg['outcome'], leg['point']) for leg in a['legs']) for a in arbs},
                         {frozenset({('H', -3.5), ('A', 3.5)}), frozenset({('H', 3.5), ('A', -3.5)})})

    def test_scan_bankroll_zero_and_nonfinite(self):
        from unittest.mock import patch
        from openparlay.web import App
        app = App(db=":memory:", payouts_dir=".", archive_dir=".")
        with patch.object(t, "fetch_odds", return_value=([ev({"x": (2.2, 2.2)})], "1")):
            self.assertEqual(app.tools_scan({"bankroll": 0})["arbs"][0]["profit"], 0)
            for value in (float("nan"), float("inf"), -1):
                with self.assertRaises(ValueError):
                    app.tools_scan({"bankroll": value})

    def test_arbitrage_requires_exhaustive_compatible_outcomes(self):
        def market(key, outcomes, sport="basketball_nba"):
            event = ev({"x": (2.2, 2.2)})
            event["sport_key"] = sport
            event["bookmakers"][0]["markets"] = [dict(key=key, outcomes=[dict(name=n, point=p, price=4.0) for n, p in outcomes])]
            return event

        self.assertEqual(t.find_arbs([market("h2h", [("A", None), ("H", None)], "soccer_epl")]), [])
        self.assertEqual(t.find_arbs([market("h2h", [("A", None), ("H", None)]) | {"sport_key": "unknown"}]), [])
        self.assertEqual(t.find_arbs([market("player_points", [("Over", 3.5), ("Under", 3.5)])]), [])
        self.assertEqual(t.find_arbs([market("spreads", [("A", 3.5), ("H", 3.5)])]), [])
        self.assertEqual(t.find_arbs([market("spreads", [("A", 3), ("H", -3)])]), [])
        self.assertEqual(t.find_arbs([market("totals", [("Over", 200), ("Under", 200)])]), [])
        self.assertEqual(t.find_arbs([market("totals", [("Over", 200.25), ("Under", 200.25)])]), [])
        self.assertEqual(len(t.find_arbs([market("totals", [("Over", 200.5), ("Under", 200.5)])])), 1)
        self.assertEqual(len(t.find_arbs([market("h2h", [("A", None), ("H", None), ("Draw", None)], "soccer_epl")])), 1)
        for value in (-1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                t.find_arbs([], value)

    def test_soccer_ev_requires_complete_sharp_h2h(self):
        event = ev({"pinnacle": (2.1, 3.0), "soft": (2.3, 3.2)})
        event["sport_key"] = "soccer_epl"
        self.assertEqual(t.find_ev([event], min_ev=-100), [])
        event["bookmakers"][1]["markets"][0]["outcomes"].append(dict(name="Draw", price=3.4))
        self.assertEqual(t.find_ev([event], min_ev=-100), [])
        event["bookmakers"][0]["markets"][0]["outcomes"].append(dict(name="Draw", price=3.2))
        rows = t.find_ev([event], min_ev=-100)
        self.assertEqual({row["outcome"] for row in rows}, {"A", "H", "Draw"})
        fair = t.devig_power([2.1, 3.0, 3.2])
        self.assertAlmostEqual(next(row["fair_prob"] for row in rows if row["outcome"] == "Draw"), fair[2])

    def test_soccer_ev_excludes_incomplete_soft_books(self):
        event = ev({"pinnacle": (2.1, 3.0), "complete": (2.3, 3.2),
                    "no_home": (2.3, 3.2), "no_away": (2.3, 3.2), "no_draw": (2.3, 3.2)})
        event["sport_key"] = "soccer_epl"
        for book in event["bookmakers"][:-1]:
            book["markets"][0]["outcomes"].append(dict(name="Draw", price=3.4))
        for book, missing in zip(event["bookmakers"][2:4], ("H", "A")):
            book["markets"][0]["outcomes"] = [o for o in book["markets"][0]["outcomes"] if o["name"] != missing]
        rows = t.find_ev([event], min_ev=-100)
        self.assertEqual({(row["book"], row["outcome"]) for row in rows},
                         {("complete", outcome) for outcome in ("H", "A", "Draw")})

    def test_arb_profit_and_ev_guards(self):
        big = ev({"x": (2.5, 1.6), "y": (1.6, 2.5)})          # inverse sum 0.8
        found = t.find_arbs([big], bankroll=200)
        self.assertAlmostEqual(found[0]["profit"], 50)
        self.assertAlmostEqual(found[0]["margin_pct"], 25)
        # sharp book quoting only one side: nothing to devig against
        half = ev({"pinnacle": (1.91, 1.91), "s1": (2.1, 1.7)})
        half["bookmakers"][0]["markets"][0]["outcomes"].pop()
        self.assertEqual(t.find_ev([half], min_ev=-100), [])
        # a market with a single outcome cannot be devigged either
        single = ev({"pinnacle": (1.91, 1.91), "s": (2.0, 2.0)})
        for b in single["bookmakers"]:
            b["markets"][0]["outcomes"].pop()
        self.assertEqual(t.find_ev([single], min_ev=-100), [])
        # the sharp book is never compared against itself, even when every row is allowed
        rows = t.find_ev([ev({"pinnacle": (1.91, 1.91), "s1": (2.1, 1.7)})], min_ev=-100)
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(r["book"] == "s1" for r in rows))

    def test_calculator_wiring_with_non_default_inputs(self):
        def run(name, **over):
            c = t.CALCULATORS[name]
            raw = {k: default for k, _, _, default in c["fields"]}
            raw.update(over)
            return c["run"]({k: t.parse_field(kind, raw[k]) for k, _, kind, _ in c["fields"]})
        d = t.to_decimal
        self.assertAlmostEqual(run("kelly", bankroll="1000")["wager"], 41.6667, places=3)
        self.assertEqual(run("roundrobin", at_most="1")["total_risk"], 25)          # C(5,2)+C(5,3)+C(5,4)
        lost = run("roundrobin", results="l, w, w, w, w")
        self.assertEqual(lost["simulated_result"], t.round_robin(1, [d(-110)] * 5, 4, results=list("LWWWW"))["simulated_result"])
        self.assertNotEqual(lost["simulated_result"], lost["max_win"])
        hp = run("halfpoint", league="NFL", spread="3", fave="-150", dog="+130")
        self.assertIn("57.98%", hp["same"])                                         # favorite side, not the dog
        self.assertIn("(-138)", hp["same"])
        self.assertTrue(hp["minus_half"].startswith("line +2.5"))
        dflt = run("halfpoint")
        self.assertEqual(dflt["plus_half"], "line +1.5: 49.42% (+102)")               # signs are printed
        self.assertEqual(run("odds", american="", prob="40")["decimal"], 2.5)
        self.assertEqual(run("implied")["decimal"], 1.5)
        nba = run("spreadml", league="NBA", spread="3")
        self.assertEqual(nba["favorite_win_pct"], t.spread_to_moneyline("NBA", 3)["favorite_win_pct"])
        self.assertNotEqual(nba["favorite_win_pct"], t.spread_to_moneyline("NFL", 3)["favorite_win_pct"])
        self.assertAlmostEqual(run("parlay", boost="50")["profit"], 133.1818 * 1.5, places=3)

    def test_library_inputs_raise_value_error_not_zero_division(self):
        d = t.to_decimal
        bad_calls = [
            lambda: t.hedge_pair(2, 2, stake_a=0),
            lambda: t.hedge_pair(2, 2, stake_a=-5),
            lambda: t.hedge_pair(1.0, 2, stake_a=5),
            lambda: t.kelly(1, 1.0, 50),
            lambda: t.kelly(-1, 2.5, 60),
            lambda: t.kelly(1, 2, 150),
            lambda: t.kelly(1, 2, 50, bankroll=-1),
            lambda: t.expected_value(10, 2, 150),
            lambda: t.expected_value(-10, 2, 50),
            lambda: t.odds_convert(prob=0),
            lambda: t.odds_convert(prob=100),
            lambda: t.implied_probability(0),
            lambda: t.hold([0, 2]),
            lambda: t.hold([]),
            lambda: t.devig([0, 2]),
            lambda: t.devig([]),
            lambda: t.devig_power([2.0]),
            lambda: t.no_vig([2.0]),
            lambda: t.arb([]),
            lambda: t.arb([3.0]),                      # one outcome is not an arbitrage
            lambda: t.arb([2.1, 2.1], bankroll=-100),
            lambda: t.parlay(-1, [2.0]),
            lambda: t.parlay(10, [0.5, 4.0]),          # a leg at or below 1 is not a price
            lambda: t.parlay(float("nan"), [2.0]),
            lambda: t.parlay(10, [float("inf")]),
            lambda: t.bonus_conversion(0, 3.0, 1.5),
            lambda: t.bonus_conversion(100, 3.0, 1.0),
        ]
        for i, call in enumerate(bad_calls):
            with self.assertRaises(ValueError, msg=f"bad call #{i}"):
                call()
        self.assertEqual(t.kelly(1, 2, 100)["fraction_pct"], 100)          # boundaries stay valid
        self.assertEqual(t.kelly(0, 2.5, 60)["fraction_pct"], 0)
        self.assertEqual(t.expected_value(10, 2, 0), -10)

    def test_round_robin_zero_stake_is_allowed(self):
        r = t.round_robin(0, [2.0] * 5, 2)
        self.assertEqual((r["max_win"], r["total_risk"], r["simulated_result"]), (0, 0, 0))

    def test_prep_result_does_not_alias_input(self):
        e = ev({"x": (2.0, 2.0), "matchbook": (2.0, 2.0)})
        out = t.prep([e])
        out[0]["bookmakers"][0]["markets"][0]["outcomes"][0]["price"] = 99
        out[0]["bookmakers"][1]["markets"][0]["outcomes"][0]["price"] = 99
        self.assertEqual(e["bookmakers"][0]["markets"][0]["outcomes"][0]["price"], 2.0)
        self.assertEqual(e["bookmakers"][1]["markets"][0]["outcomes"][0]["price"], 2.0)

    def test_page_tab_ids_are_unique(self):
        import re
        from pathlib import Path
        html = (Path(t.__file__).with_name("tools.html")).read_text(encoding="utf-8")
        scans = re.search(r"const SCANS = \{(.*?)\};", html).group(1)
        scan_ids = re.findall(r'"([\w-]+)":', scans)
        self.assertEqual(len(scan_ids), 3)
        self.assertFalse(set(scan_ids) & set(t.CALCULATORS))  # a shared id shows two panels at once
        static = re.findall(r'<section id="([\w-]+)"', html)
        self.assertEqual(sorted(static), sorted(scan_ids))
        self.assertEqual(len(static), len(set(static)))

    def test_lay_markets_are_not_treated_as_back_prices(self):
        e = ev({"x": (2.2, 1.7), "y": (1.7, 2.2)})
        for b in e["bookmakers"]:
            b["markets"][0]["key"] = "h2h_lay"
        self.assertEqual(t.find_arbs([e]), [])
        self.assertEqual(t.find_ev([e], sharp="x"), [])
        self.assertEqual(t.screen([e]), [])

    def test_find_ev_against_sharp(self):
        events = [ev({"pinnacle": (1.91, 1.91), "soft": (2.1, 1.7)})]
        found = t.find_ev(events, min_ev=1)
        self.assertEqual(len(found), 1)
        self.assertEqual((found[0]["book"], found[0]["outcome"]), ("soft", "A"))
        self.assertAlmostEqual(found[0]["ev_pct"], (0.5 * 2.1 - 1) * 100)

    def test_screen_orders_best_first(self):
        rows = t.screen([ev({"x": (2.0, 1.8), "y": (2.2, 1.7)})])
        a = next(r for r in rows if r["outcome"] == "A")
        self.assertEqual(a["best"]["book"], "y")


if __name__ == "__main__":
    unittest.main()
