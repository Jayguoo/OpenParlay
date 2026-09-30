import math
import unittest
from dataclasses import replace
from datetime import timedelta

from test_pipeline import NOW, prop, history
from openparlay.metrics import probability_metrics, HistogramCalibrator
from openparlay.market import MarketQuote, compare_market, closing_value
from openparlay.payouts import PayoutTable
from openparlay.model import project
from openparlay.optimizer import optimize
from openparlay.tracking import Tracker


def quote(p, **changes):
    data = dict(player_id=p.player_id, league=p.league, game_id=p.game_id, market=p.market,
                line=p.line, book="example", observed_at=NOW,
                over_decimal=2.0, under_decimal=2.0)
    data.update(changes)
    return MarketQuote(**data)


def payouts():
    return PayoutTable("synthetic 2-pick", 2,
                       {"0,0": 0, "1,0": 0, "2,0": 3,
                        "0,1": 0, "1,1": 1.5, "0,2": 1})


class MetricsTests(unittest.TestCase):
    def test_proper_scores_and_reliability_use_probabilities(self):
        result = probability_metrics([(.8, 1), (.8, 0), (.2, 0), (.2, 1)])
        self.assertAlmostEqual(result["brier_score"], .34)
        self.assertAlmostEqual(result["log_loss"], -.5 * math.log(.16))
        self.assertAlmostEqual(result["expected_calibration_error"], .3)
        self.assertEqual(sum(b["count"] for b in result["calibration_bins"]), 4)
        self.assertAlmostEqual(result["brier_skill_vs_coinflip"], -.36)

    def test_empty_and_extreme_predictions_are_explicit(self):
        self.assertIsNone(probability_metrics([])["log_loss"])
        self.assertGreater(probability_metrics([(1, 0)])["log_loss"], 30)
        for p in [float("nan"), -.1, 1.1]:
            with self.assertRaises(ValueError):
                probability_metrics([(p, 1)])

    def test_histogram_calibration_shrinks_overconfidence(self):
        calibrated = HistogramCalibrator.fit([(.8, 1), (.8, 0)] * 10, strength=20)
        self.assertAlmostEqual(calibrated.predict(.8), .65)
        self.assertEqual(calibrated.predict(.2), .2)
        self.assertEqual(HistogramCalibrator.from_dict(calibrated.to_dict()).predict(.8), .65)


class MarketTests(unittest.TestCase):
    def test_removes_margin_and_matches_exact_event_and_line(self):
        p = prop()
        prediction = project(p, history(p, [7] * 10), as_of=NOW)
        quotes = [quote(p, over_decimal=1.8, under_decimal=2.0),
                  quote(p, book="wrong-line", line=6.5, over_decimal=1.1),
                  quote(p, book="future", observed_at=NOW + timedelta(seconds=1)),
                  quote(p, book="stale", observed_at=NOW - timedelta(minutes=16))]
        result = compare_market(prediction, quotes, as_of=NOW)
        self.assertAlmostEqual(result.market_comparison["p_more"], 10 / 19)
        self.assertEqual(result.market_comparison["books"], ["example"])
        self.assertAlmostEqual(result.market_comparison["edge"], 11 / 12 - 10 / 19)

    def test_clv_uses_same_line_and_fixed_side_before_kickoff(self):
        p = prop()
        prediction = compare_market(project(p, history(p, [7] * 10), as_of=NOW),
                                    [quote(p)], as_of=NOW)
        closing = [quote(p, observed_at=p.start_time - timedelta(minutes=1),
                         over_decimal=1.5, under_decimal=2.25),
                   quote(p, observed_at=p.start_time + timedelta(seconds=1),
                         over_decimal=1.01, under_decimal=10)]
        result = closing_value(prediction.to_dict(), closing, as_of=p.start_time)
        self.assertAlmostEqual(result["probability_clv"], .1)
        self.assertIsNone(closing_value(prediction.to_dict(), closing, as_of=NOW))
        self.assertIsNone(closing_value(prediction.to_dict(),
                                       [replace(closing[0], line=6.5)], as_of=p.start_time))

    def test_invalid_odds_are_rejected(self):
        with self.assertRaises(ValueError):
            quote(prop(), over_decimal=1)


class EntryEVTests(unittest.TestCase):
    def test_fragile_positive_ev_is_rejected_under_probability_stress(self):
        picks = [self.prediction("a", .6), self.prediction("b", .6)]
        self.assertGreater(payouts().expected_return(picks), 0)
        result = optimize(picks, as_of=NOW, payouts=payouts(), probability_haircut=.05)
        self.assertEqual(result.entries, [])
        strong = [self.prediction("a", .8), self.prediction("b", .8)]
        result = optimize(strong, as_of=NOW, payouts=payouts(), probability_haircut=.05)
        self.assertAlmostEqual(result.entries[0].stress_expected_return, .6875)

    def test_known_correlated_pairs_are_excluded_above_limit(self):
        picks = [self.prediction("a", .9), self.prediction("b", .9), self.prediction("c", .8)]
        result = optimize(picks, as_of=NOW, payouts=payouts(), count=1,
                          correlations={frozenset(("a", "b")): -.8}, max_correlation=.2)
        self.assertNotEqual({p.prop.prop_id for p in result.entries[0].picks}, {"a", "b"})

    def test_entry_portfolio_caps_player_and_game_exposure(self):
        picks = [self.prediction(str(i), .9-i*.01) for i in range(8)]
        result = optimize(picks, as_of=NOW, payouts=payouts(), count=3, max_exposure=1)
        self.assertEqual(len(result.entries), 3)
        identifiers = [p.prop.player_id for e in result.entries for p in e.picks]
        self.assertEqual(len(identifiers), len(set(identifiers)))

    def prediction(self, identifier, win=.55, push=0):
        p = prop(identifier)
        result = replace(project(p, history(p, [7] * 10), as_of=NOW),
                         p_more=win, p_less=1-win-push, p_push=push)
        return compare_market(result, [quote(p)], as_of=NOW)

    def test_negative_ev_is_not_recommended_despite_positive_leg_edges(self):
        picks = [self.prediction("a"), self.prediction("b")]
        self.assertAlmostEqual(payouts().expected_return(picks), -.0925)
        result = optimize(picks, as_of=NOW, payouts=payouts())
        self.assertEqual(result.entries, [])

    def test_ev_prices_push_outcomes(self):
        picks = [self.prediction("a", .6, .1), self.prediction("b", .6, .1)]
        self.assertAlmostEqual(payouts().expected_return(picks), .27)
        result = optimize(picks, as_of=NOW, payouts=payouts())
        self.assertAlmostEqual(result.entries[0].expected_return, .27)

    def test_missing_market_or_payout_outcomes_cannot_imply_positive_ev(self):
        p = prop()
        unknown = project(p, history(p, [7] * 10), as_of=NOW)
        result = optimize([unknown, self.prediction("b", .8)], as_of=NOW, payouts=payouts())
        self.assertEqual(result.entries, [])
        with self.assertRaises(ValueError):
            PayoutTable("incomplete", 2, {"2,0": 3})

    def test_search_does_not_drop_only_independent_game_before_eligibility(self):
        picks = [replace(self.prediction(f"a{i}", .9),
                         prop=prop(f"a{i}", game_id="same")) for i in range(60)]
        picks.append(self.prediction("b", .8))
        result = optimize(picks, as_of=NOW)
        self.assertTrue(result.entries)

    def test_correlation_only_breaks_equal_ev_ties(self):
        picks = [self.prediction("a", .8), self.prediction("b", .8), self.prediction("c", .8)]
        correlations = {frozenset(("a", "b")): .9, frozenset(("a", "c")): .1,
                        frozenset(("b", "c")): .5}
        result = optimize(picks, as_of=NOW, payouts=payouts(), count=1, correlations=correlations)
        self.assertEqual({p.prop.prop_id for p in result.entries[0].picks}, {"a", "c"})
        self.assertAlmostEqual(result.entries[0].expected_return, .92)


class InputTimingTests(unittest.TestCase):
    def test_old_or_late_available_history_is_not_used(self):
        p = prop()
        old = [replace(row, completed_at=row.completed_at-timedelta(days=3650))
               for row in history(p, [7]*10)]
        self.assertIsNone(project(p, old, as_of=NOW))
        delayed = [replace(row, available_at=NOW + timedelta(hours=1))
                   for row in history(p, [7]*10)]
        self.assertIsNone(project(p, delayed, as_of=NOW))


class ReportingTests(unittest.TestCase):
    def saved_entry(self, tracker):
        from openparlay.optimizer import Entry
        picks = tuple(project(p, history(p, [7]*10), as_of=NOW) for p in (prop("a"), prop("b")))
        return tracker.record(picks, [Entry(picks, .8)], as_of=NOW, config={})

    def test_confirmed_wagers_track_actual_profit_and_do_not_count_suggestions(self):
        with Tracker(":memory:") as tracker:
            run = self.saved_entry(tracker)
            self.assertEqual(tracker.wager_report()["confirmed_wagers"], 0)
            self.assertTrue(tracker.record_wager("ticket-1", run, 0, 10, placed_at=NOW, as_of=NOW))
            self.assertFalse(tracker.record_wager("ticket-1", run, 0, 10, placed_at=NOW, as_of=NOW))
            pending = tracker.wager_report(as_of=NOW, initial_bankroll=100)
            self.assertEqual(pending["open_stake"], 10)
            self.assertEqual(pending["available_bankroll"], 90)
            self.assertIsNone(pending["roi"])
            later = NOW+timedelta(hours=4)
            tracker.settle_wager("ticket-1", 30, settled_at=later, as_of=later)
            report = tracker.wager_report(as_of=later, initial_bankroll=100)
            self.assertEqual(report["net_profit"], 20)
            self.assertEqual(report["roi"], 2)
            self.assertEqual(report["available_bankroll"], 120)
            self.assertEqual(tracker.wager_report(as_of=NOW)["open_stake"], 10)

    def test_conflicting_wagers_and_invalid_times_cannot_change_ledger(self):
        with Tracker(":memory:") as tracker:
            run = self.saved_entry(tracker)
            tracker.record_wager("ticket-1", run, 0, 10, placed_at=NOW, as_of=NOW)
            for stake in (0, -1, float("nan"), 20):
                with self.assertRaises(ValueError):
                    tracker.record_wager("ticket-1", run, 0, stake, placed_at=NOW, as_of=NOW)
            with self.assertRaises(ValueError):
                tracker.record_wager("ticket-2", run, 99, 10, placed_at=NOW, as_of=NOW)
            with self.assertRaises(ValueError):
                tracker.record_wager("ticket-2", run, 0, 10, placed_at=NOW+timedelta(hours=3),
                                     as_of=NOW+timedelta(hours=4))
            with self.assertRaises(ValueError):
                tracker.settle_wager("ticket-1", 30, settled_at=NOW-timedelta(seconds=1), as_of=NOW)
            self.assertEqual(tracker.wager_report()["confirmed_wagers"], 1)

    def test_actual_refunds_and_losses_are_included_in_roi_and_drawdown(self):
        with Tracker(":memory:") as tracker:
            run = self.saved_entry(tracker)
            for i, returned in enumerate((30, 0, 10)):
                tracker.record_wager(str(i), run, 0, 10, placed_at=NOW, as_of=NOW)
                later = NOW+timedelta(hours=i+4)
                tracker.settle_wager(str(i), returned, settled_at=later, as_of=later)
            report = tracker.wager_report()
            self.assertEqual(report["net_profit"], 10)
            self.assertAlmostEqual(report["roi"], 1/3)
            self.assertEqual(report["max_realized_drawdown"], 10)
            with self.assertRaises(ValueError):
                tracker.settle_wager("0", 31, settled_at=later, as_of=later)

    def test_late_imported_settlement_does_not_leak_into_historical_ledger(self):
        with Tracker(":memory:") as tracker:
            run = self.saved_entry(tracker)
            tracker.record_wager("a", run, 0, 10, placed_at=NOW, as_of=NOW)
            tracker.settle_wager("a", 30, settled_at=NOW+timedelta(hours=4),
                                 as_of=NOW+timedelta(days=2))
            self.assertEqual(tracker.wager_report(as_of=NOW+timedelta(days=1))["net_profit"], 0)
            self.assertEqual(tracker.wager_report(as_of=NOW+timedelta(days=3))["net_profit"], 20)

    def test_pregame_void_can_be_recorded(self):
        p = prop()
        with Tracker(":memory:") as tracker:
            tracker.record([project(p, history(p, [7]*10), as_of=NOW)], [], as_of=NOW, config={})
            tracker.settle([dict(prop_id=p.prop_id, status="void")], as_of=NOW+timedelta(hours=1))
            self.assertEqual(tracker.report()["voids"], 1)

    def test_selected_report_uses_saved_entry_line_and_adds_log_loss(self):
        from openparlay.optimizer import Entry
        p = prop(line=5.5)
        first = project(p, history(p, [7]*10), as_of=NOW)
        later = project(replace(p, line=6.5), history(p, [7]*10), as_of=NOW)
        with Tracker(":memory:") as tracker:
            tracker.record([first], [], as_of=NOW, config={})
            tracker.record([later], [Entry((later,), later.probability)],
                           as_of=NOW+timedelta(minutes=1), config={})
            tracker.settle([dict(prop_id=p.prop_id, status="final", value=6)],
                           as_of=NOW+timedelta(hours=4))
            report = tracker.report(scope="selected")
            self.assertEqual(report["losses"], 1)
            self.assertAlmostEqual(report["log_loss"], -math.log(1/12))
            self.assertEqual(sum(b["count"] for b in report["calibration_bins"]), 1)

    def test_imported_closing_quotes_leave_original_market_snapshot_unchanged(self):
        p = prop()
        prediction = compare_market(project(p, history(p, [7]*10), as_of=NOW), [quote(p)], as_of=NOW)
        closing = quote(p, observed_at=p.start_time-timedelta(minutes=1),
                        over_decimal=1.5, under_decimal=2.25)
        with Tracker(":memory:") as tracker:
            tracker.record([prediction], [], as_of=NOW, config={})
            tracker.save_market([quote(p), closing], as_of=p.start_time)
            report = tracker.report(as_of=p.start_time)
            self.assertAlmostEqual(report["clv"]["mean_probability_clv"], .1)
            self.assertEqual(tracker.report(as_of=NOW)["clv"]["count"], 0)
            with self.assertRaises(ValueError):
                tracker.save_market([replace(closing, over_decimal=1.6)], as_of=p.start_time)


if __name__ == "__main__":
    unittest.main()
