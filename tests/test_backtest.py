import unittest
from dataclasses import replace
from datetime import timedelta

from test_pipeline import NOW, prop, history
from test_evaluation import quote, payouts
from openparlay.backtest import backtest, apply_model, validate_model


def archive():
    props, histories, results, quotes = [], [], [], []
    for day in range(12):
        for index in range(2):
            now = NOW + timedelta(days=day)
            p = prop(f"{day}-{index}", observed_at=now, start_time=now+timedelta(hours=2))
            props.append(p)
            histories.extend(history(p, [7]*10))
            results.append(dict(prop_id=p.prop_id, status="final", value=7 if day%2 else 0,
                                settled_at=(now+timedelta(hours=4)).isoformat()))
            quotes.extend([quote(p, observed_at=now),
                           quote(p, observed_at=p.start_time-timedelta(minutes=1),
                                 over_decimal=1.5, under_decimal=2.25)])
    return props, histories, results, quotes


class BacktestTests(unittest.TestCase):
    def test_model_that_loses_to_market_cannot_generate_entries(self):
        report = self.run_archive()
        self.assertFalse(report["model_artifact"]["deployment"]["approved"])
        self.assertEqual(report["simulated_entries"], [])
        self.assertIn("market", " ".join(report["model_artifact"]["deployment"]["reasons"]))

    def test_live_pipeline_rejects_unqualified_and_tampered_models(self):
        from openparlay.cli import run_pipeline
        from openparlay.tracking import Tracker
        model = self.run_archive()["model_artifact"]
        now = NOW+timedelta(days=15)
        p = prop("live", observed_at=now, start_time=now+timedelta(hours=2))
        with Tracker(":memory:") as tracker:
            report = run_pipeline([p], history(p, [7]*10), tracker, now=now,
                                  quotes=[quote(p, observed_at=now)], models=[model], payouts=payouts())
            self.assertEqual(report["status"], "model_not_qualified")
            self.assertEqual(report["entries"], [])
            model["deployment"]["approved"] = True
            with self.assertRaises(ValueError):
                run_pipeline([p], history(p, [7]*10), tracker, now=now, models=[model])

    def test_validation_evidence_is_required_and_test_results_do_not_change_it(self):
        props, histories, results, quotes = archive()
        results = [{**r, "value": 7} for r in results]
        args = dict(validation_start=NOW+timedelta(days=4), test_start=NOW+timedelta(days=8),
                    min_samples=4, min_validation_days=3, payouts=payouts())
        good = backtest(props, histories, results, quotes=quotes, **args)
        self.assertTrue(good["model_artifact"]["deployment"]["approved"])
        self.assertGreater(good["model_artifact"]["deployment"]["brier_gain_interval"][0], 0)
        self.assertTrue(good["simulated_entries"])
        changed = [{**r, "value": 0} if int(r["prop_id"].split("-")[0]) >= 8 else r for r in results]
        self.assertEqual(good["model_artifact"], backtest(props, histories, changed, quotes=quotes, **args)["model_artifact"])
        missing = backtest(props, histories, results, **args)
        self.assertFalse(missing["model_artifact"]["deployment"]["approved"])

    def test_qualified_model_expires_before_live_recommendations(self):
        from openparlay.cli import run_pipeline
        from openparlay.tracking import Tracker
        props, histories, results, quotes = archive()
        report = backtest(props, histories, [{**r, "value": 7} for r in results], quotes=quotes,
                          validation_start=NOW+timedelta(days=4), test_start=NOW+timedelta(days=8),
                          min_samples=4, min_validation_days=3)
        now = NOW+timedelta(days=100)
        p = prop("live", observed_at=now, start_time=now+timedelta(hours=2))
        with Tracker(":memory:") as tracker:
            live = run_pipeline([p], history(p, [7]*10), tracker, now=now,
                                quotes=[quote(p, observed_at=now)], models=[report["model_artifact"]], payouts=payouts())
        self.assertEqual(live["status"], "model_not_qualified")
        self.assertIn("model_expired", live["model_blocks"]["MLB/Strikeouts"])

    def test_backtest_applies_same_expiry_policy_as_live_generation(self):
        props, histories, results, quotes = archive()
        report = backtest(props, histories, [{**r, "value": 7} for r in results], quotes=quotes,
                          validation_start=NOW+timedelta(days=4), test_start=NOW+timedelta(days=8),
                          min_samples=4, min_validation_days=3, payouts=payouts(), max_model_days=1)
        self.assertEqual(len(report["simulated_entries"]), 2)
        self.assertEqual(report["simulation"]["expired_model_batches"], 2)

    def test_malformed_optional_model_configuration_returns_value_error(self):
        from copy import deepcopy
        model = self.run_archive()["model_artifact"]
        for field, value in (("format_version", []), ("model_type", [])):
            broken = deepcopy(model)
            broken[field] = value
            with self.assertRaises(ValueError):
                validate_model(broken, as_of=NOW+timedelta(days=20))
        broken = deepcopy(model)
        broken["config"]["half_life_games"] = "5"
        with self.assertRaises(ValueError):
            validate_model(broken, as_of=NOW+timedelta(days=20))

    def test_recency_model_round_trip_preserves_projection_settings(self):
        from openparlay.cli import example_archive
        from openparlay.model import project
        from openparlay.backtest import apply_model
        props, histories, results, quotes, validation, testing = example_archive(NOW)
        report = backtest(props, histories, results, quotes=quotes, validation_start=validation,
                          test_start=testing, min_samples=4, half_life_games=10)
        artifact = report["model_artifact"]
        self.assertEqual(artifact["config"]["half_life_games"], 10)
        p = next(p for p in props if p.observed_at >= testing)
        predicted = project(p, histories, as_of=p.observed_at, **artifact["config"])
        live = apply_model(predicted, artifact, as_of=p.observed_at).to_dict()
        for key in ("p_more", "p_less", "p_push", "effective_sample_size", "model_version"):
            self.assertEqual(live[key], report["test_predictions"][0]["prediction"][key])

    def test_one_busy_day_cannot_substitute_for_independent_validation_days(self):
        props, histories, results, quotes = archive()
        results = [{**r, "value": 7} for r in results]
        report = backtest(props, histories, results, quotes=quotes,
                          validation_start=NOW+timedelta(days=4), test_start=NOW+timedelta(days=8),
                          min_samples=4, min_validation_days=20)
        self.assertFalse(report["model_artifact"]["deployment"]["approved"])
        self.assertEqual(report["model_artifact"]["deployment"]["validation_days"], 4)

    def run_archive(self, results=None):
        props, histories, original, quotes = archive()
        return backtest(props, histories, results or original, quotes=quotes, payouts=payouts(),
                        validation_start=NOW+timedelta(days=4), test_start=NOW+timedelta(days=8),
                        min_samples=4)

    def test_test_outcomes_cannot_change_model_selection_or_predictions(self):
        original = self.run_archive()
        _, _, results, _ = archive()
        changed = [{**r, "value": 0} if int(r["prop_id"].split("-")[0]) >= 8 else r for r in results]
        revised = self.run_archive(changed)
        self.assertEqual(original["model_artifact"], revised["model_artifact"])
        self.assertEqual([p["prediction"] for p in original["test_predictions"]],
                         [p["prediction"] for p in revised["test_predictions"]])
        self.assertEqual(original["test"]["count"], 8)
        self.assertEqual(original["market_comparison"]["paired_count"], 8)
        self.assertEqual(original["clv"]["count"], 8)

    def test_late_training_results_are_not_available_to_calibrator(self):
        _, _, results, _ = archive()
        results[0]["settled_at"] = (NOW+timedelta(days=10)).isoformat()
        report = self.run_archive(results)
        self.assertEqual(report["training_samples"], 7)

    def test_artifact_cannot_be_applied_before_its_selection_cutoff(self):
        from openparlay.model import project
        model = self.run_archive()["model_artifact"]
        p = prop()
        prediction = project(p, history(p, [7]*10), as_of=NOW)
        with self.assertRaises(ValueError):
            apply_model(prediction, model, as_of=NOW)

    def test_insufficient_validation_does_not_export_a_deployable_model(self):
        props, histories, results, quotes = archive()
        report = backtest(props, histories, results, quotes=quotes,
                          validation_start=NOW+timedelta(days=4), test_start=NOW+timedelta(days=8))
        self.assertIsNone(report["model_artifact"])
        self.assertEqual(report["status"], "insufficient_selection_data")
        self.assertEqual(report["simulated_entries"], [])

    def test_same_prop_cannot_be_duplicated_to_inflate_evaluation(self):
        props, histories, results, quotes = archive()
        with self.assertRaises(ValueError):
            backtest(props + [replace(props[0], line=6.5)], histories, results,
                     validation_start=NOW+timedelta(days=4), test_start=NOW+timedelta(days=8))

    def test_malformed_artifact_is_rejected_as_input_error(self):
        with self.assertRaises(ValueError):
            validate_model({"format_version": 1, "model_type": "histogram"}, as_of=NOW)

    def test_pregame_void_is_counted_without_learning_from_it(self):
        _, _, results, _ = archive()
        results[0] = dict(prop_id=results[0]["prop_id"], status="void",
                          settled_at=(NOW+timedelta(hours=1)).isoformat())
        report = self.run_archive(results)
        self.assertEqual(report["training_samples"], 7)


if __name__ == "__main__":
    unittest.main()
