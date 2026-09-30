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
    def __init__(self, items, total):
        self.payload = json.dumps(items).encode()
        self.headers = {"X-Apify-Pagination-Total": str(total)}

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


if __name__ == "__main__":
    unittest.main()
