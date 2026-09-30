import json
import tempfile
import unittest
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

from openparlay.domain import History, Prop
from openparlay.model import project
from openparlay.optimizer import optimize
from openparlay.providers import normalize_props, read_history
from openparlay.tracking import Tracker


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
                   prop("f", observed_at=NOW + timedelta(minutes=1))]
        result = optimize([self.prediction(p, .8) for p in invalid] +
                          [self.prediction(prop("ok"), .8)], size=2, as_of=NOW)
        self.assertEqual(result.entries, [])

    def test_same_team_cannot_form_an_entry(self):
        result = optimize([self.prediction(prop("a", team="X"), .8),
                           self.prediction(prop("b", team="X"), .8)], size=2, as_of=NOW)
        self.assertEqual(result.entries, [])

    def test_less_side_is_selected(self):
        result = optimize([self.prediction(prop("a"), .2),
                           self.prediction(prop("b"), .3)], size=2, as_of=NOW)
        self.assertEqual([p.side for p in result.entries[0].picks], ["less", "less"])
        self.assertAlmostEqual(result.entries[0].all_win_probability, .56)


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
