import json
import math
import tempfile
import unittest
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

from openparlay.domain import History, Prediction, Prop
from openparlay.market import MarketQuote, consensus, parse_quotes
from openparlay.model import project
from openparlay.optimizer import Entry, conflicting_lines, optimize
from openparlay.parlay import (MIN_PAIRS, JointModel, bivariate_cdf, cap_portfolio, estimate_correlations,
                               kelly_fraction, pair_table, read_parlay, simulated_table)
from openparlay.payouts import PayoutTable
from openparlay.providers import normalize_props, read_history
from openparlay.tracking import Tracker, wilson_interval


NOW = datetime(2026, 9, 14, 12, tzinfo=timezone.utc)


def prop(identifier="p1", **changes):
    fields = dict(prop_id=identifier, player_id=identifier, player_name=identifier,
                  league="MLB", team=identifier, game_id=identifier,
                  market="Strikeouts", line=5.5, start_time=NOW + timedelta(hours=2),
                  observed_at=NOW, odds_type="standard", status="pre_game", is_promo=False)
    fields.update(changes)
    return Prop(**fields)


def history(p, values):
    return [History(p.player_id, p.league, p.market, f"past-{i}",
                    NOW - timedelta(days=len(values) - i), float(value))
            for i, value in enumerate(values)]


class ProjectionTests(unittest.TestCase):
    def test_recency_weighting_tracks_changed_role_without_using_future_games(self):
        p = prop()
        rows = history(p, [0]*20 + [10]*10)
        baseline = project(p, rows, as_of=NOW)
        weighted = project(p, rows, as_of=NOW, half_life_games=5)
        self.assertGreater(weighted.mean, baseline.mean)
        self.assertGreater(weighted.p_more, baseline.p_more)
        self.assertLess(weighted.effective_sample_size, weighted.sample_size)
        future = History(p.player_id, p.league, p.market, "future", NOW, 1000)
        self.assertEqual(weighted, project(p, rows+[future], as_of=NOW, half_life_games=5))
        with self.assertRaises(ValueError):
            project(p, rows, as_of=NOW, half_life_games=0)

    def test_all_three_leagues_use_separate_history(self):
        p = prop()
        rows = history(p, [7] * 10)
        rows += history(replace(p, league="NBA"), [2] * 10)
        rows += history(replace(p, league="NFL"), [4] * 10)
        for league, expected in [("MLB", 7), ("NBA", 2), ("NFL", 4)]:
            with self.subTest(league=league):
                self.assertEqual(project(replace(p, league=league), rows, as_of=NOW).mean, expected)

    def test_future_results_do_not_leak_into_probabilities(self):
        p = prop()
        rows = history(p, [7] * 10)
        rows.append(History(p.player_id, p.league, p.market, "future", NOW, 0))
        result = project(p, rows, as_of=NOW)
        self.assertEqual(result.sample_size, 10)
        self.assertAlmostEqual(result.p_more, 11 / 12)
        self.assertAlmostEqual(result.mean, 7)

    def test_pushes_are_separate_from_losses(self):
        p = prop(line=5)
        result = project(p, history(p, [5] * 4 + [6] * 6), as_of=NOW)
        self.assertAlmostEqual(result.p_push, 4 / 12)
        self.assertAlmostEqual(result.p_more, 7 / 12)
        self.assertAlmostEqual(result.p_less, 1 / 12)
        self.assertAlmostEqual(result.p_more + result.p_less + result.p_push, 1)

    def test_insufficient_or_different_market_history_has_no_prediction(self):
        p = prop()
        rows = history(p, [7] * 9) + history(replace(p, market="Hits"), [1] * 20)
        self.assertIsNone(project(p, rows, as_of=NOW))

    def test_window_uses_most_recent_games_even_when_unsorted(self):
        p = prop()
        result = project(p, list(reversed(history(p, [0] * 10 + [7] * 10))),
                         as_of=NOW, window=10)
        self.assertEqual(result.mean, 7)


class OptimizerTests(unittest.TestCase):
    def prediction(self, p, probability):
        result = project(p, history(p, [7] * 10), as_of=NOW)
        return replace(result, p_more=probability, p_less=1 - probability, p_push=0)

    def test_optimum_obeys_player_game_and_team_constraints(self):
        predictions = [self.prediction(prop("a"), .8),
                       self.prediction(prop("b", game_id="a"), .9),
                       self.prediction(prop("c"), .7),
                       self.prediction(prop("d", player_id="b"), .85)]
        result = optimize(predictions, size=2, count=2, as_of=NOW)
        self.assertEqual({p.prop.prop_id for p in result.entries[0].picks}, {"a", "d"})
        self.assertAlmostEqual(result.entries[0].all_win_probability, .68)
        for entry in result.entries:
            self.assertEqual(len({p.prop.player_id for p in entry.picks}), 2)
            self.assertEqual(len({p.prop.game_id for p in entry.picks}), 2)

    def test_started_stale_and_nonstandard_props_are_excluded(self):
        invalid = [prop("a", start_time=NOW),
                   prop("b", observed_at=NOW - timedelta(minutes=16)),
                   prop("c", odds_type="demon"), prop("d", is_promo=True),
                   prop("e", status="in_progress"),
                   prop("f", observed_at=NOW + timedelta(minutes=1)),
                   prop("g", line=0), prop("h", line=5.3)]
        result = optimize([self.prediction(p, .8) for p in invalid] +
                          [self.prediction(prop("ok"), .8)], size=2, as_of=NOW)
        self.assertEqual(result.entries, [])

    def test_conflicting_active_lines_are_flagged(self):
        props = [prop("a", player_id="x", game_id="g"), prop("b", player_id="x", game_id="g", line=6.5),
                 prop("c", player_id="x", game_id="g", line=7.5, odds_type="demon"), prop("d")]
        self.assertEqual(conflicting_lines(props, as_of=NOW), {"a", "b", "c"})
        self.assertEqual(conflicting_lines(props[::2] + props[3:], as_of=NOW), set())

    def test_same_team_cannot_form_an_entry(self):
        result = optimize([self.prediction(prop("a", team="X"), .8),
                           self.prediction(prop("b", team="X"), .8)], size=2, as_of=NOW)
        self.assertEqual(result.entries, [])

    def test_less_side_is_selected(self):
        result = optimize([self.prediction(prop("a"), .2),
                           self.prediction(prop("b"), .3)], size=2, as_of=NOW)
        self.assertEqual([p.side for p in result.entries[0].picks], ["less", "less"])
        self.assertAlmostEqual(result.entries[0].all_win_probability, .56)


class ParlayTests(unittest.TestCase):
    PAYOUT = PayoutTable("2-pick", 2, {"2,0": 3, "1,1": 1, "0,2": 1, "1,0": 0, "0,1": 0, "0,0": 0})

    def leg(self, identifier, win=.6, push=0.0, side="more", team=None, game="g", market="pitcher_strikeouts"):
        lose = 1-win-push
        return Prediction(prop(identifier, team=team or identifier, game_id=game, market=market), None,
                          win if side == "more" else lose, lose if side == "more" else win, push, 0,
                          NOW-timedelta(minutes=1), selected_side=side,
                          market_comparison=dict(p_more=.5, probability=.5, edge=0.0, books=["a", "b"],
                                                 book_spread=0, bid_ask=0))

    def correlated(self, rho=.3, pairs=5000):
        return JointModel({("batter_hits", "pitcher_strikeouts", "opponent"): dict(rho=rho, raw=rho, pairs=pairs)})

    def pitcher_and_batter(self, **batter):
        return [self.leg("a", market="pitcher_strikeouts"), self.leg("b", market="batter_hits", **batter)]

    def test_bivariate_cdf_matches_closed_form_at_the_median(self):
        for rho in (-.6, -.2, 0, .3, .6):
            self.assertAlmostEqual(bivariate_cdf(0, 0, rho), .25+math.asin(rho)/(2*math.pi), places=6)

    def test_pair_table_is_a_distribution_and_matches_marginals(self):
        table = pair_table(.5, .1, .6, .05, .4)
        self.assertAlmostEqual(sum(table.values()), 1)
        self.assertGreater(table[(2, 0)], .5*.6)
        independent = pair_table(.5, .1, .6, .05, 0)
        self.assertAlmostEqual(independent[(2, 0)], .3)
        self.assertAlmostEqual(independent[(0, 2)], .005)
        self.assertAlmostEqual(independent[(1, 1)], .5*.05+.1*.6)
        self.assertAlmostEqual(independent[(0, 0)], .4*.35)

    def test_simulation_agrees_with_exact_pair_math(self):
        exact = pair_table(.6, 0.0, .6, 0.0, .3)
        rhos = ((1.0, .3, 0.0), (.3, 1.0, 0.0), (0.0, 0.0, 1.0))
        simulated = simulated_table(((.6, 0.0), (.6, 0.0), (.999999, 0.0)), rhos)
        self.assertAlmostEqual(simulated[(3, 0)], exact[(2, 0)], places=2)

    def test_correlation_raises_or_lowers_hit_chance_by_side(self):
        joint = self.correlated()
        same = self.pitcher_and_batter()
        self.assertGreater(joint.distribution(same)[(2, 0)], .36)
        opposite = self.pitcher_and_batter(side="less")
        self.assertLess(joint.distribution(opposite)[(2, 0)], .36)
        both_less = [self.leg("a", side="less"), self.leg("b", side="less", market="batter_hits")]
        self.assertAlmostEqual(joint.distribution(both_less)[(2, 0)], joint.distribution(same)[(2, 0)])

    def test_different_games_stay_independent(self):
        picks = [self.leg("a", game="g1"), self.leg("b", game="g2", market="batter_hits")]
        self.assertAlmostEqual(self.correlated().distribution(picks)[(2, 0)], .36)
        self.assertAlmostEqual(self.PAYOUT.expected_from(self.correlated().distribution(picks)),
                               self.PAYOUT.expected_return(picks))

    def test_correlations_are_estimated_by_team_relation_and_shrunk(self):
        rows = []
        for player, team, market, sign in (("p", "A", "pitcher_strikeouts", 1), ("b", "B", "batter_hits", -1)):
            for game in range(400):
                rows.append(History(player, "MLB", market, f"g{game}", NOW-timedelta(days=500-game),
                                    5+sign*(1 if game % 2 else -1), team=team))
        estimate = estimate_correlations(rows)[("batter_hits", "pitcher_strikeouts", "opponent")]
        self.assertEqual(estimate["pairs"], 400)
        self.assertAlmostEqual(estimate["raw"], -1)
        self.assertAlmostEqual(estimate["rho"], -.6)
        thin = [r for r in rows if int(r.game_id[1:]) < 20]
        self.assertAlmostEqual(estimate_correlations(thin)[("batter_hits", "pitcher_strikeouts", "opponent")]["rho"],
                               -20/120)
        self.assertEqual(estimate_correlations([replace(r, team=None) for r in rows]), {})

    def test_same_game_entries_need_a_known_correlation_and_the_joint_price(self):
        legs = self.pitcher_and_batter()
        base = dict(as_of=NOW, payouts=self.PAYOUT, min_probability=0, require_edge=False)
        self.assertEqual(optimize(legs, **base).entries, [])
        self.assertEqual(optimize(legs, joint=JointModel(), **base).entries, [])
        self.assertEqual(optimize(legs, joint=self.correlated(pairs=MIN_PAIRS-1), **base).entries, [])
        [entry] = optimize(legs, joint=self.correlated(), **base).entries
        expected = self.correlated().distribution(legs)
        self.assertAlmostEqual(entry.all_win_probability, expected[(2, 0)])
        self.assertAlmostEqual(entry.expected_return, self.PAYOUT.expected_from(expected))

    def test_third_leg_from_one_game_is_not_suggested(self):
        legs = self.pitcher_and_batter()+[self.leg("c", market="batter_hits")]
        result = optimize(legs, as_of=NOW, size=3, count=1, min_probability=0, require_edge=False,
                          payouts=PayoutTable("3", 3, {f"{w},{u}": 9 if w == 3 else 0
                                                       for w in range(4) for u in range(4-w)}),
                          joint=self.correlated())
        self.assertEqual(result.entries, [])

    def test_kelly_matches_closed_form_and_refuses_negative_edges(self):
        self.assertAlmostEqual(kelly_fraction([(3, .5), (0, .5)]), .25, places=6)
        self.assertEqual(kelly_fraction([(3, .3), (0, .7)]), 0)
        self.assertEqual(kelly_fraction([(3, 1/3), (0, 2/3)]), 0)

    def test_reading_reports_hit_range_stake_and_verdict(self):
        legs = [self.leg("a", win=.72, game="g1"), self.leg("b", win=.72, game="g2")]
        reading = read_parlay(legs, joint=JointModel(), now=NOW, payouts=self.PAYOUT, bankroll=1000)
        self.assertEqual(reading["verdict"], "plus_ev")
        self.assertAlmostEqual(reading["hit_probability"], .72**2)
        low, high = reading["hit_range"]
        self.assertLess(low, reading["hit_probability"])
        self.assertGreater(high, reading["hit_probability"])
        self.assertAlmostEqual(reading["profit_probability"]+reading["refund_probability"]+reading["loss_probability"], 1)
        full = kelly_fraction([(3, .67**2), (0, 1-.67**2)])
        self.assertAlmostEqual(reading["full_kelly_fraction"], full, places=6)
        self.assertAlmostEqual(reading["stake_fraction"], min(.02, full/4))
        self.assertAlmostEqual(reading["stake"], 1000*reading["stake_fraction"])
        capped = read_parlay(legs, joint=JointModel(), now=NOW, payouts=self.PAYOUT, bankroll=1000, max_stake=1)
        self.assertEqual(capped["stake"], 1)
        self.assertEqual(reading["variance"]["horizon_entries"], 200)

    def test_reading_stakes_nothing_without_an_edge_after_the_haircut(self):
        legs = [self.leg("a", win=.6, game="g1"), self.leg("b", win=.6, game="g2")]
        reading = read_parlay(legs, joint=JointModel(), now=NOW, payouts=self.PAYOUT, bankroll=1000)
        self.assertEqual(reading["verdict"], "thin_edge")
        self.assertEqual(reading["stake"], 0)

    def test_reading_blocks_unplayable_slips_and_widens_for_uncertainty(self):
        legs = [self.leg("a", win=.72, game="g1"), self.leg("b", win=.72, game="g2")]
        base = read_parlay(legs, joint=JointModel(), now=NOW, payouts=self.PAYOUT)
        pending = read_parlay(legs, joint=JointModel(), now=NOW, payouts=self.PAYOUT,
                              context=dict(a=dict(flags=["lineup_pending"])))
        self.assertGreater(pending["hit_range"][1], base["hit_range"][1])
        blocked = read_parlay(legs, joint=JointModel(), now=NOW, payouts=self.PAYOUT,
                              context=dict(a=dict(blocked="not_in_lineup")), bankroll=100)
        self.assertEqual(blocked["verdict"], "blocked")
        self.assertEqual(blocked["stake"], 0)
        same_team = [self.leg("a", team="X", game="g1"), self.leg("b", team="X", game="g2")]
        self.assertEqual(read_parlay(same_team, joint=JointModel(), now=NOW)["verdict"], "blocked")
        unknown = read_parlay(self.pitcher_and_batter(), joint=JointModel(), now=NOW)
        self.assertTrue(unknown["warnings"])

    def test_reading_stakes_nothing_when_books_do_not_confirm(self):
        legs = [self.leg("a", win=.72, game="g1"), self.leg("b", win=.72, game="g2")]
        reading = read_parlay(legs, joint=JointModel(), now=NOW, payouts=self.PAYOUT, bankroll=1000, min_books=3)
        self.assertEqual(reading["verdict"], "unconfirmed")
        self.assertEqual(reading["stake"], 0)
        self.assertIn("too_few_books", reading["legs"][0]["flags"])
        self.assertEqual(len(reading["warnings"]), 2)
        losing = [self.leg("a", win=.3, game="g1"), self.leg("b", win=.3, game="g2")]
        self.assertEqual(read_parlay(losing, joint=JointModel(), now=NOW, payouts=self.PAYOUT, min_books=3)["verdict"],
                         "no_edge")

    def test_portfolio_cap_scales_stakes_together(self):
        readings = cap_portfolio([dict(stake_fraction=.04, stake=40), dict(stake_fraction=.02, stake=20)], bankroll=1000)
        self.assertAlmostEqual(sum(r["stake_fraction"] for r in readings), .05)
        self.assertAlmostEqual(readings[0]["stake"], 1000*.05*2/3)

    def test_parlay_report_compares_predicted_and_actual_hit_rates(self):
        a, b = self.leg("a", win=.7, game="g1"), self.leg("b", win=.7, game="g2")
        entry = Entry((a, b), .49, .47, payout_name="2-pick")
        with Tracker(":memory:") as tracker:
            tracker.record([a, b], [entry], as_of=NOW, config=dict(payouts=self.PAYOUT.to_dict()))
            tracker.record([a, b], [entry], as_of=NOW+timedelta(minutes=1), config=dict(payouts=self.PAYOUT.to_dict()))
            self.assertEqual(tracker.parlay_report(as_of=NOW+timedelta(hours=1))["pending"], 1)
            tracker.settle([dict(prop_id="a", status="final", value=7), dict(prop_id="b", status="final", value=7)],
                           as_of=NOW+timedelta(hours=4))
            report = tracker.report()
        parlays = report["parlays"]
        self.assertEqual((parlays["settled"], parlays["pending"]), (1, 0))
        self.assertAlmostEqual(parlays["predicted_hit_rate"], .49)
        self.assertEqual(parlays["actual_hit_rate"], 1)
        self.assertEqual(parlays["actual_roi"], 2)
        self.assertFalse(parlays["enough_data"])
        self.assertIsNone(parlays["calibrated"])
        self.assertEqual(report["by_side"]["more"]["wins"], 2)

    def test_wilson_interval_contains_the_rate(self):
        self.assertIsNone(wilson_interval(0, 0))
        low, high = wilson_interval(50, 100)
        self.assertAlmostEqual(low, .4038, places=3)
        self.assertAlmostEqual(high, .5962, places=3)


class MarketWeightTests(unittest.TestCase):
    def quote(self, book, probability, **extra):
        return MarketQuote("p1", "MLB", "p1", "Strikeouts", 5.5, book, NOW, 1/probability, 1/(1-probability), **extra)

    def test_sharp_books_outweigh_soft_books(self):
        market = consensus(prop(), [self.quote("pinnacle", .6), self.quote("softbook", .5)], as_of=NOW)
        self.assertAlmostEqual(market["p_more"], (3*.6+.5)/4)
        self.assertAlmostEqual(market["book_spread"], .1)

    def test_depth_and_spread_are_carried_from_quotes(self):
        market = consensus(prop(), [self.quote("kalshi", .6, spread=.02, depth=40), self.quote("x", .6)], as_of=NOW)
        self.assertEqual((market["bid_ask"], market["depth"]), (.02, 40))

    def test_snapshots_without_liquidity_keep_their_saved_form(self):
        self.assertNotIn("spread", self.quote("x", .6).to_dict())
        self.assertEqual(parse_quotes([self.quote("x", .6, spread=.02).to_dict()])[0].spread, .02)


class ProviderTests(unittest.TestCase):
    def test_apify_schema_and_missing_game_fallback(self):
        row = dict(projectionId="123", playerName="Example Pitcher", playerTeam="ABC",
                   league="MLB", statType="Strikeouts", lineScore=5.5,
                   oddsType="standard", status="pre_game", isPromo=False, isCombo=False,
                   startTime="2026-09-14T14:00:00Z", scrapedAt="2026-09-14T12:00:00Z",
                   opponent="ABC @ XYZ")
        parsed = normalize_props([row], source="apify")
        self.assertEqual(parsed[0].line, 5.5)
        self.assertEqual(parsed[0].game_id, "MLB:2026-09-14T14:00:00+00:00:ABC @ XYZ")
        self.assertEqual(parsed[0].player_id, "name:example pitcher")

    def test_missing_timestamp_and_nonfinite_lines_fail(self):
        row = prop().to_dict()
        for updates in [dict(observed_at=None), dict(line="NaN"), dict(game_id=""),
                        dict(is_promo="false"), dict(start_time="2026-09-14T14:00:00")]:
            with self.subTest(updates=updates), self.assertRaises(ValueError):
                normalize_props([{**row, **updates}], source="normalized")

    def test_conflicting_duplicate_prop_ids_fail(self):
        rows = [prop().to_dict(), prop(line=6.5).to_dict()]
        with self.assertRaises(ValueError):
            normalize_props(rows, source="normalized")

    def test_apify_live_flag_prevents_pregame_eligibility_and_null_ids_fail(self):
        row = dict(projectionId="123", playerName="Example Pitcher", playerTeam="ABC",
                   league="MLB", statType="Strikeouts", lineScore=5.5, oddsType="standard",
                   status="pre_game", isPromo=False, isLive=True,
                   startTime="2026-09-14T14:00:00Z", scrapedAt="2026-09-14T12:00:00Z",
                   gameId="game-1")
        parsed = normalize_props([row], source="apify")
        self.assertEqual(parsed[0].status, "in_progress")
        with self.assertRaises(ValueError):
            normalize_props([{**row, "projectionId": None}], source="apify")

    def test_duplicate_history_games_fail(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "history.csv"
            path.write_text("player_id,league,market,game_id,completed_at,value\n"
                            "p1,MLB,Strikeouts,g1,2026-09-13T20:00:00Z,7\n"
                            "p1,MLB,Strikeouts,g1,2026-09-13T20:00:00Z,7\n")
            with self.assertRaises(ValueError):
                read_history(path)


class TrackingTests(unittest.TestCase):
    def test_line_movement_preserves_first_prediction_and_conflicting_results(self):
        with Tracker(":memory:") as tracker:
            p = prop(line=5.5)
            tracker.record([project(p, history(p, [7] * 10), as_of=NOW)], [],
                           as_of=NOW, config={})
            moved = replace(p, line=6.5)
            tracker.record([project(moved, history(p, [7] * 10), as_of=NOW)], [],
                           as_of=NOW + timedelta(minutes=1), config={})
            result = [dict(prop_id="p1", value=6, status="final")]
            self.assertEqual(tracker.settle(result, as_of=NOW + timedelta(hours=4)), 1)
            self.assertEqual(tracker.settle(result, as_of=NOW + timedelta(hours=4)), 0)
            self.assertEqual(tracker.report()["wins"], 1)
            with self.assertRaises(ValueError):
                tracker.settle([dict(prop_id="p1", value=5, status="final")],
                               as_of=NOW + timedelta(hours=4))
            self.assertEqual(tracker.report()["wins"], 1)

    def test_persistence_settlement_and_brier_do_not_double_count_reruns(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "predictions.sqlite3"
            p = prop()
            prediction = project(p, history(p, [7] * 10), as_of=NOW)
            with Tracker(path) as tracker:
                tracker.record([prediction], [], as_of=NOW, config={})
                tracker.record([prediction], [], as_of=NOW + timedelta(minutes=1), config={})
                tracker.settle([dict(prop_id="p1", value=8, status="final")],
                               as_of=NOW + timedelta(hours=4))
            with Tracker(path) as tracker:
                report = tracker.report()
                self.assertEqual(report["scored"], 1)
                self.assertEqual(report["wins"], 1)
                self.assertAlmostEqual(report["brier_score"], 1 / 144)
                self.assertEqual(report["stored_predictions"], 2)

    def test_push_and_void_are_excluded_from_binary_brier(self):
        with Tracker(":memory:") as tracker:
            predictions = [project(p, history(p, [7] * 10), as_of=NOW)
                           for p in [prop("push", line=5), prop("void")]]
            tracker.record(predictions, [], as_of=NOW, config={})
            tracker.settle([dict(prop_id="push", value=5, status="final"),
                            dict(prop_id="void", status="void")],
                           as_of=NOW + timedelta(hours=4))
            report = tracker.report()
            self.assertIsNone(report["brier_score"])
            self.assertEqual(report["pushes"], 1)
            self.assertEqual(report["voids"], 1)

    def test_bad_settlement_batch_is_atomic(self):
        with Tracker(":memory:") as tracker:
            p = prop()
            tracker.record([project(p, history(p, [7] * 10), as_of=NOW)], [],
                           as_of=NOW, config={})
            with self.assertRaises(ValueError):
                tracker.settle([dict(prop_id="p1", value=8, status="final"),
                                dict(prop_id="unknown", value=2, status="final")],
                               as_of=NOW + timedelta(hours=4))
            self.assertEqual(tracker.report()["pending"], 1)


if __name__ == "__main__":
    unittest.main()
