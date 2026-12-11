import json
import csv
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from datetime import datetime, timedelta, timezone
from unittest.mock import patch
from urllib.error import HTTPError

from openparlay.providers import fetch_apify
from openparlay.cli import example_data, example_archive, example_payouts, run_pipeline
from openparlay.domain import History
from openparlay.tracking import Tracker


ROOT = Path(__file__).resolve().parents[1]


def command(*args):
    return subprocess.run([sys.executable, "-m", "openparlay", *args], cwd=ROOT,
                          capture_output=True, text=True)


class CommandTests(unittest.TestCase):
    def test_wager_commands_preserve_profit_after_database_reopen(self):
        from openparlay.model import project
        from openparlay.optimizer import Entry
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory)/"ledger.sqlite3"
            now = datetime.now(timezone.utc)-timedelta(days=1)
            props, history = example_data(now, leagues=("MLB",), per_league=2)
            picks = tuple(project(p, history, as_of=now) for p in props)
            with Tracker(database) as tracker:
                run = tracker.record(picks, [Entry(picks, .6)], as_of=now, config={})
            result = command("record-wager", "--db", str(database), "--wager-id", "example-ticket",
                             "--run-id", run, "--entry-index", "0", "--stake", "10", "--placed-at", now.isoformat())
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue(json.loads(result.stdout)["recorded"])
            result = command("settle-wager", "--db", str(database), "--wager-id", "example-ticket",
                             "--gross-return", "30", "--settled-at", (now+timedelta(hours=4)).isoformat())
            self.assertEqual(result.returncode, 0, result.stderr)
            report = command("wager-report", "--db", str(database), "--initial-bankroll", "100")
            self.assertEqual(report.returncode, 0, report.stderr)
            data = json.loads(report.stdout)
            self.assertEqual(data["net_profit"], 20)
            self.assertEqual(data["available_bankroll"], 120)
            invalid = command("record-wager", "--db", str(database), "--wager-id", "bad",
                              "--run-id", run, "--entry-index", "9", "--stake", "10", "--placed-at", now.isoformat())
            self.assertEqual(invalid.returncode, 1)
            self.assertNotIn("Traceback", invalid.stderr)

    def test_demo_runs_all_three_leagues_and_scores_without_persisting_real_picks(self):
        result = command("demo")
        self.assertEqual(result.returncode, 0, result.stderr)
        data = json.loads(result.stdout)
        self.assertTrue(data["synthetic"])
        self.assertEqual(set(data["leagues"]), {"MLB", "NBA", "NFL"})
        self.assertEqual(len(data["entries"]), 5)
        self.assertGreater(data["report"]["scored"], 0)
        self.assertIsNotNone(data["report"]["brier_score"])

    def test_file_to_predictions_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            now_result = command("schema")
            self.assertEqual(now_result.returncode, 0, now_result.stderr)
            schema = json.loads(now_result.stdout)
            props = root / "props.json"
            history = root / "history.csv"
            database = root / "predictions.sqlite3"
            props.write_text(json.dumps(schema["example_props"]))
            history.write_text(schema["example_history_csv"])
            result = command("generate", "--lines", str(props), "--history", str(history),
                             "--db", str(database), "--league", "MLB")
            self.assertEqual(result.returncode, 0, result.stderr)
            data = json.loads(result.stdout)
            self.assertEqual(data["entries"], [])
            self.assertEqual(data["status"], "research_only")
            self.assertEqual(data["leagues"], ["MLB"])
            report = command("report", "--db", str(database))
            self.assertEqual(json.loads(report.stdout)["pending"], 2)

    def test_settlement_cli_persists_results_and_league_reports(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "predictions.sqlite3"
            results_path = Path(directory) / "results.json"
            past = datetime.now(timezone.utc) - timedelta(days=2)
            props, history = example_data(past)
            with Tracker(database) as tracker:
                run_pipeline(props, history, tracker, now=past)
            results_path.write_text(json.dumps([dict(prop_id=p.prop_id, status="final",
                                                    value=int(p.line) + 2) for p in props]))
            result = command("settle", "--results", str(results_path), "--db", str(database))
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout)["newly_settled_props"], 9)
            result = command("report", "--db", str(database), "--league", "NFL")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout)["wins"], 3)

    def test_bad_input_returns_actionable_error_without_traceback(self):
        result = command("generate", "--lines", "missing.json", "--history", "missing.csv")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("error:", result.stderr)
        self.assertNotIn("Traceback", result.stderr)

    def test_report_does_not_create_an_empty_database_for_a_typo(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "missing.sqlite3"
            result = command("report", "--db", str(path))
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(path.exists())

    def test_backtest_export_then_live_pricing_and_market_import(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            now = datetime.now(timezone.utc)
            props, histories, results, quotes, validation, testing = example_archive(now)
            results = [{**row, "value": 7} for row in results]
            for name, data in [("archive", [p.to_dict() for p in props]), ("results", results),
                               ("odds", [q.to_dict() for q in quotes]),
                               ("payouts", example_payouts().to_dict())]:
                (root / f"{name}.json").write_text(json.dumps(data))
            with (root / "history.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(History.__dataclass_fields__))
                writer.writeheader()
                for row in histories:
                    writer.writerow({**row.__dict__, "completed_at": row.completed_at.isoformat()})
            model_path = root / "model.json"
            result = command("backtest", "--lines", str(root/"archive.json"),
                             "--history", str(root/"history.csv"), "--results", str(root/"results.json"),
                             "--market-odds", str(root/"odds.json"), "--payouts", str(root/"payouts.json"),
                             "--validation-start", validation.isoformat(), "--test-start", testing.isoformat(),
                             "--min-samples", "10", "--min-validation-days", "5",
                             "--model-output", str(model_path))
            self.assertEqual(result.returncode, 0, result.stderr)
            data = json.loads(result.stdout)
            self.assertEqual(data["test"]["count"], 20)
            self.assertGreater(data["simulation"]["priced_settled_entries"], 0)
            live = json.loads(command("schema").stdout)
            (root/"live.json").write_text(json.dumps(live["example_props"]))
            (root/"live.csv").write_text(live["example_history_csv"])
            (root/"live-odds.json").write_text(json.dumps(live["example_market_quotes"]))
            database = root/"live.sqlite3"
            result = command("generate", "--lines", str(root/"live.json"), "--history", str(root/"live.csv"),
                             "--market-odds", str(root/"live-odds.json"), "--model", str(model_path),
                             "--payouts", str(root/"payouts.json"), "--db", str(database))
            self.assertEqual(result.returncode, 0, result.stderr)
            data = json.loads(result.stdout)
            self.assertEqual(data["status"], "entries_generated")
            self.assertGreater(data["entries"][0]["expected_return"], 0)
            result = command("import-market", "--quotes", str(root/"live-odds.json"), "--db", str(database))
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout)["new_quotes"], 0)
            result = command("report", "--db", str(database), "--scope", "selected")
            self.assertEqual(json.loads(result.stdout)["pending"], 2)

    def test_backtest_demo_is_labeled_synthetic_for_each_sport(self):
        for league in ("MLB", "NBA", "NFL"):
            with self.subTest(league=league):
                result = command("backtest-demo", "--league", league)
                self.assertEqual(result.returncode, 0, result.stderr)
                data = json.loads(result.stdout)
                self.assertTrue(data["synthetic"])
                self.assertEqual(data["model_artifact"]["segment"][0], league)
                self.assertEqual(data["test"]["count"], 20)


class Response:
    def __init__(self, items, total, remaining=None):
        self.payload = json.dumps(items).encode()
        self.headers = {"X-Apify-Pagination-Total": str(total), "x-requests-remaining": remaining}

    def read(self):
        return self.payload

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass


class ApifyTests(unittest.TestCase):
    def test_fetch_consumes_all_pages_and_uses_header_auth(self):
        def respond(request, timeout):
            self.assertEqual(request.get_header("Authorization"), "Bearer test-token")
            self.assertNotIn("test-token", request.full_url)
            if "offset=0" in request.full_url:
                return Response([{"id": 1}], 2)
            if "offset=1" in request.full_url:
                return Response([{"id": 2}], 2)
            self.fail("Unexpected pagination request")

        with patch.dict(os.environ, {"APIFY_TOKEN": "test-token"}), \
                patch("openparlay.providers.urlopen", side_effect=respond):
            self.assertEqual(fetch_apify("example", page_size=1), [{"id": 1}, {"id": 2}])

    def test_auth_failure_does_not_expose_response_or_token(self):
        with patch("openparlay.providers.urlopen", side_effect=HTTPError(
                "https://example.invalid", 401, "secret body", {}, None)):
            with self.assertRaises(ValueError) as caught:
                fetch_apify("example")
        self.assertIn("401", str(caught.exception))
        self.assertNotIn("secret body", str(caught.exception))


class FreeSourceTests(unittest.TestCase):
    NOW = datetime(2026, 10, 5, 12, tzinfo=timezone.utc)

    def respond(self, request, timeout):
        url = request.full_url
        start = (self.NOW + timedelta(hours=6)).isoformat()
        if url.startswith("https://api.the-odds-api.com/v4/sports/baseball_mlb/events?"):
            return Response([dict(id="ev1", commence_time=start, home_team="Detroit Tigers",
                                  away_team="Oakland Athletics"),
                             dict(id="ev0", commence_time=self.NOW.isoformat(), home_team="x", away_team="y")], 0)
        if "/teams?" in url:
            return Response({"teams": [dict(id=116, name="Detroit Tigers", abbreviation="DET"),
                                       dict(id=133, name="Athletics", abbreviation="ATH")]}, 0)
        if "/schedule?" in url:
            game = dict(gamePk=900, gameDate=start, officialDate="2026-10-05",
                        teams=dict(home=dict(team=dict(id=116)), away=dict(team=dict(id=133))))
            played = dict(game, gamePk=899, gameDate=self.NOW.isoformat())
            return Response({"dates": [{"games": [played, game]}]}, 0)
        if url.startswith("https://api.elections.kalshi.com/trade-api/v2/markets?"):
            self.assertIn("series_ticker=KXMLBKS", url)
            ladder = dict(event_ticker="KXMLBKS-26OCT051400ATHDET", strike_type="greater",
                          title="Tarik Skubal: 8+ strikeouts?", floor_strike=7.5,
                          yes_bid_dollars="0.4400", yes_ask_dollars="0.4600",
                          yes_bid_size_fp="10.00", yes_ask_size_fp="5.00")
            return Response(dict(cursor="", markets=[
                ladder, dict(ladder, yes_bid_dollars="0.3000"),
                dict(ladder, yes_bid_size_fp="0.00"),
                dict(ladder, event_ticker="KXMLBKS-26OCT041400ATHDET")]), 0)
        if "/teams/116/roster" in url:
            return Response({"roster": [{"person": dict(id=669373, fullName="Tarik Skubal")}]}, 0)
        if "/teams/133/roster" in url:
            return Response({"roster": [{"person": dict(id=1, fullName="José Pérez Jr.")}]}, 0)
        if "/events/ev1/odds?" in url:
            self.assertIn("bookmakers=prizepicks%2Cdraftkings", url)
            observed = self.NOW.isoformat()
            outcomes = [dict(name="Over", description="Tarik Skubal", price=1.9, point=7.5),
                        dict(name="Under", description="Tarik Skubal", price=1.9, point=7.5),
                        dict(name="Over", description="Jose Perez", price=1.8, point=4.5),
                        dict(name="Over", description="Unknown Guy", price=1.8, point=4.5)]
            market = dict(key="pitcher_strikeouts", last_update=observed, outcomes=outcomes)
            return Response(dict(bookmakers=[dict(key="prizepicks", markets=[market]),
                                             dict(key="draftkings", markets=[market])]), 0, remaining="490")
        if "/people/669373/stats?" in url:
            self.assertIn("gameType=", url)
            if "gameType=R" not in url or "season=2026" not in url:
                return Response({"stats": []}, 0)
            splits = [dict(date="2026-09-20", game=dict(gamePk=10), stat=dict(gamesStarted=1, strikeOuts=9)),
                      dict(date="2026-09-25", game=dict(gamePk=11), stat=dict(gamesStarted=0, strikeOuts=2)),
                      dict(date="2026-10-05", game=dict(gamePk=12), stat=dict(gamesStarted=1, strikeOuts=3))]
            return Response({"stats": [{"splits": splits}]}, 0)
        self.fail(f"Unexpected request {url}")

    def test_odds_api_maps_prizepicks_lines_and_books_to_rosters(self):
        from openparlay.providers import fetch_mlb_history, fetch_odds_api
        with patch.dict(os.environ, {"ODDS_API_KEY": "k"}), \
                patch("openparlay.providers.urlopen", side_effect=self.respond):
            props, quotes, skipped, remaining = fetch_odds_api(books=("prizepicks", "draftkings"), now=self.NOW)
            self.assertEqual([(p.player_id, p.team, p.line, p.game_id) for p in props],
                             [("mlb:669373", "DET", 7.5, "mlb:900"), ("mlb:1", "ATH", 4.5, "mlb:900")])
            self.assertEqual([(q["player_id"], q["book"], q["line"]) for q in quotes],
                             [("mlb:669373", "draftkings", 7.5)])
            self.assertEqual(skipped, {"game_started": 1, "unmatched_player": 2})
            self.assertEqual(remaining, "490")
            history = fetch_mlb_history(props[:1], seasons=[2026], now=self.NOW)
        self.assertEqual([(r.game_id, r.value) for r in history], [("10", 9.0)])

    def test_kalshi_ladder_becomes_two_sided_quote_on_the_same_game(self):
        from openparlay.market import parse_quotes
        from openparlay.providers import fetch_kalshi
        with patch("openparlay.providers.urlopen", side_effect=self.respond):
            quotes, skipped = fetch_kalshi(now=self.NOW)
        self.assertEqual(skipped, {"thin_or_wide_market": 2, "unmatched_player_or_game": 1})
        [q] = parse_quotes(quotes)
        self.assertEqual((q.player_id, q.game_id, q.line, q.book, q.observed_at),
                         ("mlb:669373", "mlb:900", 7.5, "kalshi", self.NOW))
        self.assertAlmostEqual(q.p_more, .45)

    def test_market_only_builds_positive_ev_entry_from_kalshi_prices(self):
        from openparlay.domain import Prop
        from openparlay.market import MarketQuote
        from openparlay.payouts import PayoutTable
        now, start = self.NOW, self.NOW + timedelta(hours=3)
        props = [Prop(f"p{i}", f"mlb:{i}", f"P{i}", "MLB", f"T{i}", f"mlb:{i}", "pitcher_strikeouts", 6.5,
                      start, now - timedelta(minutes=5)) for i in range(3)]
        quotes = [MarketQuote("mlb:0", "MLB", "mlb:0", "pitcher_strikeouts", 6.5, "kalshi",
                              now - timedelta(minutes=1), 1/.71, 1/.31),
                  MarketQuote("mlb:1", "MLB", "mlb:1", "pitcher_strikeouts", 6.5, "kalshi",
                              now - timedelta(minutes=1), 1/.31, 1/.71)]
        payouts = PayoutTable(**json.loads((ROOT / "payouts" / "prizepicks-power-2.json").read_text()))
        with Tracker(":memory:") as tracker:
            output = run_pipeline(props, [], tracker, now=now, quotes=quotes, payouts=payouts, market_only=True)
        self.assertEqual(output["status"], "market_only_entries")
        self.assertEqual(output["skipped"], {"no_fresh_market": 1})
        [entry] = output["entries"]
        self.assertEqual([(p["prop"]["prop_id"], p["side"]) for p in entry["picks"]], [("p0", "more"), ("p1", "less")])
        self.assertAlmostEqual(entry["expected_return"], 3 * (.71/1.02) ** 2 - 1)
        with Tracker(":memory:") as tracker, self.assertRaises(ValueError):
            run_pipeline(props, [], tracker, now=now, quotes=quotes, market_only=True)

    def test_market_only_prices_whole_number_line_from_adjacent_rungs(self):
        from dataclasses import replace
        from openparlay.domain import Prop
        from openparlay.market import MarketQuote, market_outcomes
        now = self.NOW
        prop = Prop("p", "mlb:1", "P", "MLB", "T", "mlb:1", "pitcher_strikeouts", 7,
                    now + timedelta(hours=3), now)
        rung = MarketQuote("mlb:1", "MLB", "mlb:1", "pitcher_strikeouts", 6.5, "kalshi", now, 1/.6, 1/.4)
        quotes = [rung, replace(rung, line=7.5, over_decimal=1/.4, under_decimal=1/.6)]
        p_more, p_less, p_push, market = market_outcomes(prop, quotes, as_of=now)
        self.assertAlmostEqual(p_more, .4)
        self.assertAlmostEqual(p_less, .4)
        self.assertAlmostEqual(p_push, .2)
        self.assertAlmostEqual(market["p_more"], .5)
        self.assertIsNone(market_outcomes(prop, quotes[:1], as_of=now))
        self.assertIsNone(market_outcomes(prop, [replace(quotes[1], line=6.5), replace(rung, line=7.5)], as_of=now))

    def test_model_and_market_only_paths_agree_on_market_probability_and_ev(self):
        from dataclasses import replace
        from openparlay.domain import Prediction, Prop
        from openparlay.market import MarketQuote, compare_market
        from openparlay.payouts import PayoutTable
        now, start = self.NOW, self.NOW + timedelta(hours=3)
        props = [Prop(f"p{i}", f"mlb:{i}", f"P{i}", "MLB", f"T{i}", f"mlb:{i}", "pitcher_strikeouts", 6,
                      start, now - timedelta(minutes=5)) for i in range(2)]
        quotes = []
        for i in range(2):
            rung = MarketQuote(f"mlb:{i}", "MLB", f"mlb:{i}", "pitcher_strikeouts", 5.5, "kalshi",
                               now - timedelta(minutes=1), 1/.6, 1/.4)
            quotes += [rung, replace(rung, line=6.5, over_decimal=1/.45, under_decimal=1/.55)]
        payouts = PayoutTable(**json.loads((ROOT / "payouts" / "prizepicks-power-2.json").read_text()))
        with Tracker(":memory:") as tracker:
            output = run_pipeline(props, [], tracker, now=now, quotes=quotes, payouts=payouts,
                                  market_only=True, probability_haircut=0)
        conditional = .45 / .85
        for p in output["predictions"]:
            self.assertAlmostEqual(p["p_more"] + p["p_less"] + p["p_push"], 1)
            self.assertAlmostEqual(p["p_push"], .15)
            self.assertAlmostEqual(p["conditional_probability"], conditional)
            self.assertAlmostEqual(p["market_comparison"]["probability"], conditional)
            self.assertAlmostEqual(p["market_comparison"]["p_more"], conditional)
        model = Prediction(props[0], 6.2, .5, .4, .1, 30, now - timedelta(days=1))
        compared = compare_market(model, quotes, as_of=now)
        self.assertEqual(compared.side, "more")
        self.assertAlmostEqual(compared.market_comparison["probability"], conditional)
        self.assertAlmostEqual(compared.market_comparison["edge"], .5 / .9 - conditional)
        self.assertEqual(output["entries"], [])
        legs = [Prediction(p, None, .45, .4, .15, 0, now, selected_side="more") for p in props]
        self.assertAlmostEqual(payouts.expected_return(legs), 3 * .45**2 + 2 * .45 * .15 + .15**2 - 1)

    def mlb_game(self, state="Preview", detail="Scheduled", starters=(10, 20), home=(1, 2), away=(3,)):
        side = lambda pitcher: dict(probablePitcher=dict(id=pitcher)) if pitcher else {}
        return dict(gamePk=900, status=dict(abstractGameState=state, detailedState=detail),
                    teams=dict(home=side(starters[0]), away=side(starters[1])),
                    lineups=dict(homePlayers=[dict(id=i) for i in home], awayPlayers=[dict(id=i) for i in away]),
                    weather=dict(condition="Clear", temp="45", wind="18 mph, Out To CF"),
                    officials=[dict(official=dict(fullName="Ump One"), officialType="Home Plate")])

    def mlb_prop(self, person, market="batter_hits"):
        from openparlay.domain import Prop
        return Prop(f"p{person}", f"mlb:{person}", f"P{person}", "MLB", "T", "mlb:900", market, .5,
                    self.NOW + timedelta(hours=3), self.NOW)

    def context(self, props, game):
        from openparlay.providers import fetch_mlb_context
        with patch("openparlay.providers.urlopen", return_value=Response({"dates": [{"games": [game]}]}, 0)):
            return fetch_mlb_context(props)

    def test_news_blocks_players_who_cannot_play_and_flags_the_unconfirmed(self):
        props = [self.mlb_prop(1), self.mlb_prop(9), self.mlb_prop(10, "pitcher_strikeouts"),
                 self.mlb_prop(11, "pitcher_strikeouts")]
        context = self.context(props, self.mlb_game())
        self.assertIn("lineup_confirmed", context["p1"]["flags"])
        self.assertEqual(context["p1"]["info"]["batting_order"], 1)
        self.assertEqual(context["p1"]["info"]["umpire"], "Ump One")
        self.assertIn("strong_wind_out", context["p1"]["flags"])
        self.assertIn("cold", context["p1"]["flags"])
        self.assertEqual(context["p9"]["blocked"], "not_in_lineup")
        self.assertIn("starter_confirmed", context["p10"]["flags"])
        self.assertEqual(context["p11"]["blocked"], "not_probable_starter")
        pending = self.context(props, self.mlb_game(starters=(10, None), away=()))
        self.assertIsNone(pending["p9"]["blocked"])
        self.assertIn("lineup_pending", pending["p9"]["flags"])
        self.assertIsNone(pending["p11"]["blocked"])
        self.assertIn("starter_unconfirmed", pending["p11"]["flags"])
        off = self.context(props, self.mlb_game(state="Final", detail="Postponed: Rain"))
        self.assertEqual(off["p1"]["blocked"], "game_called_off")

    def test_results_come_from_final_games_and_missing_stats_void(self):
        from openparlay.providers import fetch_mlb_results
        def respond(game):
            def handler(request, timeout):
                if "/schedule?" in request.full_url:
                    return Response({"dates": [{"games": [game]}]}, 0)
                if "/people/1/" in request.full_url and "gameType=R" in request.full_url:
                    # Dated today: the forecast cutoff would hide this stat, but a final game counts.
                    return Response({"stats": [{"splits": [dict(date=self.NOW.date().isoformat(), game=dict(gamePk=900),
                                                                stat=dict(hits=2))]}]}, 0)
                return Response({"stats": []}, 0)
            return handler
        props = [self.mlb_prop(1), self.mlb_prop(2)]
        with patch("openparlay.providers.urlopen", side_effect=respond(self.mlb_game())):
            self.assertEqual(fetch_mlb_results(props, now=self.NOW), [])
        with patch("openparlay.providers.urlopen", side_effect=respond(self.mlb_game(state="Final", detail="Final"))):
            self.assertEqual(fetch_mlb_results(props, now=self.NOW),
                             [dict(prop_id="p1", status="final", value=2.0), dict(prop_id="p2", status="void")])
        with patch("openparlay.providers.urlopen", side_effect=respond(self.mlb_game(state="Final", detail="Postponed"))):
            self.assertEqual([r["status"] for r in fetch_mlb_results(props, now=self.NOW)], ["void", "void"])

    def test_pipeline_drops_blocked_legs_flags_moved_lines_and_compares_formats(self):
        from openparlay.domain import Prop
        from openparlay.market import MarketQuote
        from openparlay.payouts import PayoutTable
        now, start = self.NOW, self.NOW + timedelta(hours=3)
        props = [Prop(f"p{i}", f"mlb:{i}", f"P{i}", "MLB", f"T{i}", f"mlb:{i}", "pitcher_strikeouts", 6.5,
                      start, now) for i in range(3)]
        def quotes(probability, at):
            return [MarketQuote(p.player_id, "MLB", p.game_id, p.market, 6.5, "kalshi", at, 1/probability, 1/(1-probability))
                    for p in props]
        two = PayoutTable(**json.loads((ROOT/"payouts"/"prizepicks-power-2.json").read_text()))
        three = PayoutTable(**json.loads((ROOT/"payouts"/"prizepicks-power-3.json").read_text()))
        with Tracker(":memory:") as tracker:
            first = run_pipeline(props, [], tracker, now=now, quotes=quotes(.68, now - timedelta(minutes=1)),
                                 payouts=two, market_only=True)
            later = now + timedelta(minutes=5)
            fresh = [Prop(p.prop_id, p.player_id, p.player_name, "MLB", p.team, p.game_id, p.market, p.line, start, later)
                     for p in props]
            output = run_pipeline(fresh, [], tracker, now=later, quotes=quotes(.75, later - timedelta(minutes=1)),
                                  payouts=two, market_only=True,
                                  context=dict(p2=dict(blocked="not_in_lineup", flags=[], info={})), bankroll=1000,
                                  format_tables=[two, three])
        self.assertFalse(first["predictions"][0]["market_comparison"]["stale_signal"])
        self.assertEqual(output["skipped"], {"not_in_lineup": 1})
        market = output["predictions"][0]["market_comparison"]
        self.assertTrue(market["stale_signal"])
        self.assertAlmostEqual(market["market_move"], .07)
        self.assertAlmostEqual(market["line_age_minutes"], 5)
        [entry] = output["entries"]
        self.assertEqual(entry["reading"]["verdict"], "plus_ev")
        self.assertGreater(entry["reading"]["stake"], 0)
        self.assertEqual([f["size"] for f in output["formats"]], [2, 3])
        self.assertIsNotNone(output["formats"][0]["expected_return"])
        self.assertIsNone(output["formats"][1]["expected_return"])

    def test_only_legs_several_books_agree_on_can_be_suggested(self):
        from openparlay.domain import Prop
        from openparlay.market import MarketQuote
        from openparlay.payouts import PayoutTable
        now, start = self.NOW, self.NOW + timedelta(hours=3)
        props = [Prop(f"p{i}", f"mlb:{i}", f"P{i}", "MLB", f"T{i}", f"mlb:{i}", "pitcher_strikeouts", 6.5,
                      start, now) for i in range(4)]
        prices = dict(p0=dict(pinnacle=.74, draftkings=.72, fanduel=.73),
                      p1=dict(pinnacle=.71, draftkings=.70, fanduel=.72),
                      p2=dict(pinnacle=.80, draftkings=.70, fanduel=.75),  # Too far apart.
                      p3=dict(pinnacle=.80, draftkings=.80))  # Too few books.
        quotes = [MarketQuote(p.player_id, "MLB", p.game_id, p.market, 6.5, book, now - timedelta(minutes=1),
                              1/price, 1/(1-price))
                  for p in props for book, price in prices[p.prop_id].items()]
        payouts = PayoutTable(**json.loads((ROOT / "payouts" / "prizepicks-power-2.json").read_text()))
        with Tracker(":memory:") as tracker:
            output = run_pipeline(props, [], tracker, now=now, quotes=quotes, payouts=payouts, market_only=True,
                                  min_books=3, max_book_spread=.04)
        self.assertEqual(output["unconfirmed"], {"books_disagree": 1, "too_few_books": 1})
        [entry] = output["entries"]
        self.assertEqual({p["prop"]["prop_id"] for p in entry["picks"]}, {"p0", "p1"})
        self.assertEqual(entry["reading"]["verdict"], "plus_ev")
        market = entry["picks"][0]["market_comparison"]
        self.assertEqual(set(market["book_prices"]), {"pinnacle", "draftkings", "fanduel"})
        with Tracker(":memory:") as tracker, self.assertRaises(ValueError):
            run_pipeline(props, [], tracker, now=now, quotes=quotes, payouts=payouts, market_only=True, min_books=0)

    def test_whole_number_lines_compare_books_quoting_both_rungs(self):
        from dataclasses import replace
        from openparlay.domain import Prop
        from openparlay.market import MarketQuote, book_agreement, market_outcomes
        now = self.NOW
        prop = Prop("p", "mlb:1", "P", "MLB", "T", "mlb:1", "pitcher_strikeouts", 7, now + timedelta(hours=3), now)
        def rungs(book, below, above):
            low = MarketQuote("mlb:1", "MLB", "mlb:1", "pitcher_strikeouts", 6.5, book, now, 1/below, 1/(1-below))
            return [low, replace(low, line=7.5, over_decimal=1/above, under_decimal=1/(1-above))]
        one_rung = rungs("thirdbook", .6, .4)[:1]
        market = market_outcomes(prop, rungs("a", .6, .4)+rungs("b", .7, .4)+one_rung, as_of=now)[3]
        self.assertEqual(set(market["book_prices"]), {"a", "b"})
        self.assertAlmostEqual(market["book_prices"]["a"], .5)
        self.assertAlmostEqual(market["book_prices"]["b"], .4/.7)
        self.assertAlmostEqual(market["book_spread"], .4/.7-.5)
        self.assertEqual(book_agreement(market, min_books=3, max_spread=1), "too_few_books")
        self.assertEqual(book_agreement(market, min_books=2, max_spread=.05), "books_disagree")
        self.assertIsNone(book_agreement(market, min_books=2, max_spread=.1))

    def test_odds_api_requires_key(self):
        from openparlay.providers import fetch_odds_api
        with patch.dict(os.environ, {}, clear=True), self.assertRaises(ValueError) as caught:
            fetch_odds_api(now=self.NOW)
        self.assertIn("ODDS_API_KEY", str(caught.exception))


class WebTests(unittest.TestCase):
    def test_board_prices_legs_against_break_even_and_history(self):
        from openparlay.domain import Prop
        from openparlay.payouts import PayoutTable
        from openparlay.web import build_board
        now = datetime.now(timezone.utc)
        start = now + timedelta(hours=3)
        props = [Prop(f"p{i}", f"mlb:{i}", f"P{i}", "MLB", f"T{i}", f"mlb:{i}", "pitcher_strikeouts", 6.5,
                      start, now - timedelta(minutes=2)) for i in range(2)]
        quote = dict(player_id="mlb:0", league="MLB", game_id="mlb:0", market="pitcher_strikeouts", line=6.5,
                     book="kalshi", observed_at=(now - timedelta(minutes=1)).isoformat(),
                     over_decimal=1/.62, under_decimal=1/.38)
        history = [History("mlb:0", "MLB", "pitcher_strikeouts", f"g{i}", now - timedelta(days=30 - i), v)
                   for i, v in enumerate([8, 7, 5, 9, 7, 8, 4, 7, 9, 6])]
        payouts = PayoutTable(**json.loads((ROOT / "payouts" / "prizepicks-power-2.json").read_text()))
        board = dict(props=props, quotes=[quote], kalshi_quotes=1, skipped={}, credits_remaining="400")
        with Tracker(":memory:") as tracker:
            result = build_board(board, payouts=payouts, now=now, tracker=tracker, history=history)
        self.assertAlmostEqual(result["break_even"], 3 ** -.5)
        first, second = result["legs"]
        self.assertEqual(first["status"], "priced")
        self.assertAlmostEqual(first["market"]["win"], .62)
        self.assertAlmostEqual(first["market"]["gap"], .62 - 3 ** -.5)
        self.assertEqual((first["model"]["side"], first["model"]["games"]), ("more", 10))
        self.assertAlmostEqual(first["model"]["win"], (7 + 1) / 12)
        self.assertEqual((second["status"], second["market"], second["model"]), ("no_market_price", None, None))

    def test_slip_check_reads_chosen_sides_from_the_latest_board(self):
        from dataclasses import replace
        from openparlay import web
        from openparlay.domain import Prediction, Prop
        from openparlay.parlay import JointModel
        from openparlay.payouts import PayoutTable
        now = datetime.now(timezone.utc)
        props = [Prop(f"p{i}", f"mlb:{i}", f"P{i}", "MLB", f"T{i}", f"g{i}", "pitcher_strikeouts", 6.5,
                      now + timedelta(hours=3), now - timedelta(minutes=1)) for i in range(2)]
        market = dict(p_more=.7, edge=0.0, books=["kalshi"], book_spread=0, bid_ask=0)
        saved = {p.prop_id: Prediction(p, None, .7, .3, 0.0, 0, now, selected_side="more",
                                       market_comparison=market).to_dict() for p in props}
        table = PayoutTable(**json.loads((ROOT / "payouts" / "prizepicks-power-2.json").read_text()))
        app = web.App(db=":memory:", payouts_dir=ROOT / "payouts", archive_dir=ROOT / "archive")
        with self.assertRaises(ValueError):
            app.check(dict(legs=[]))
        app.latest = dict(predictions=saved, at=now, context={}, joint=JointModel(), tables=[table], selected=table,
                          haircut=.05, bankroll=None, max_stake=None, min_books=1, max_book_spread=1.0)
        reading = app.check(dict(legs=[dict(prop_id="p0", side="more"), dict(prop_id="p1", side="less")]))
        self.assertAlmostEqual(reading["hit_probability"], .7*.3)
        self.assertEqual(reading["verdict"], "no_edge")
        for legs in ([dict(prop_id="p0", side="more")], [dict(prop_id="nope", side="more")]*2,
                     [dict(prop_id="p0", side="sideways")]*2):
            with self.subTest(legs=legs), self.assertRaises(ValueError):
                app.check(dict(legs=legs))
        no_table = app.check(dict(legs=[dict(prop_id="p0", side="more"), dict(prop_id="p1", side="more")]))
        self.assertEqual(no_table["payout_name"], table.name)
        app.latest = dict(app.latest, at=now - timedelta(minutes=16))
        with self.assertRaises(ValueError):
            app.check(dict(legs=[dict(prop_id="p0", side="more"), dict(prop_id="p1", side="more")]))

    def test_server_serves_page_and_rejects_cross_site_requests(self):
        import http.client
        from openparlay import web
        app = web.App(db=":memory:", payouts_dir=ROOT / "payouts", archive_dir=ROOT / "archive")
        app.refresh = lambda request: dict(ok=True)
        server = web.Server(("127.0.0.1", 0), None)
        port = server.server_address[1]
        server.RequestHandlerClass = web.handler_for(app, port)
        thread = __import__("threading").Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            def call(method, path, headers=None, body=None):
                connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                connection.request(method, path, body=body, headers=headers or {})
                response = connection.getresponse()
                return response.status, response.read()
            status, page = call("GET", "/")
            self.assertEqual(status, 200)
            self.assertIn(b"OpenParlay", page)
            status, data = call("GET", "/api/config")
            self.assertIn("prizepicks-power-2.json", json.loads(data)["payouts"])
            self.assertEqual(call("POST", "/api/refresh", body="{}")[0], 403)
            self.assertEqual(call("GET", "/", {"Host": "evil.example"})[0], 403)
            status, data = call("POST", "/api/refresh", {"X-OpenParlay": "1", "Content-Type": "application/json"}, "{}")
            self.assertEqual((status, json.loads(data)), (200, {"ok": True}))
            with self.assertRaises(ValueError):
                web.serve(port=port, open_browser=False)
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
