import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import replace

from .domain import number, required_text, timestamp
from .market import closing_value, compare_market
from .metrics import HistogramCalibrator, probability_metrics, market_evidence
from .model import project
from .optimizer import ineligible_reason, optimize


def calibrated_prediction(prediction, calibrator):
    decisive = 1-prediction.p_push
    more = calibrator.predict(prediction.p_more/decisive)
    return replace(prediction, p_more=more*decisive, p_less=(1-more)*decisive,
                   selected_side=None, market_comparison=None)


def model_identity(artifact):
    payload = {key: value for key, value in artifact.items() if key != "model_id"}
    return "empirical-calibration-v3:" + hashlib.sha256(
        json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest()[:16]


def validate_model(artifact, *, as_of):
    required = {"format_version", "model_type", "segment", "selection_cutoff", "fit_cutoff",
                "required_samples", "training_samples", "validation_samples", "config", "calibrator", "model_id"}
    if (not isinstance(artifact, dict) or not required.issubset(artifact)
            or type(artifact.get("format_version")) is not int or artifact["format_version"] not in (1, 2)
            or artifact.get("model_type") not in ("raw", "histogram")):
        raise ValueError("Unsupported model artifact")
    segment = artifact["segment"]
    if not isinstance(segment, list) or len(segment) != 2 or any(not isinstance(v, str) or not v.strip() for v in segment):
        raise ValueError("Invalid model league/market segment")
    if timestamp(artifact["selection_cutoff"]) > timestamp(as_of):
        raise ValueError("Model was selected after this prediction time")
    if timestamp(artifact["fit_cutoff"]) >= timestamp(artifact["selection_cutoff"]):
        raise ValueError("Calibration fit cutoff must precede selection cutoff")
    minimum = artifact.get("required_samples", 100)
    counts = (artifact["training_samples"], artifact["validation_samples"])
    if type(minimum) is not int or minimum < 2 or any(type(n) is not int for n in counts) or min(counts) < minimum:
        raise ValueError("Model has insufficient training or validation evidence")
    config = artifact["config"]
    keys = {"window", "min_games", "max_history_days"}
    if not isinstance(config, dict) or not keys.issubset(config) or set(config)-keys-{"half_life_games"} or any(type(config[k]) is not int for k in keys) or not config["window"] >= config["min_games"] >= 2 or config["max_history_days"] < 1:
        raise ValueError("Invalid model configuration")
    if config.get("half_life_games") is not None and (
            type(config["half_life_games"]) not in (int, float) or number(config["half_life_games"]) <= 0):
        raise ValueError("Invalid model half life")
    HistogramCalibrator.from_dict(artifact["calibrator"])
    required_text(artifact["model_id"], "model_id")
    if artifact["format_version"] == 2:
        evidence = artifact.get("deployment")
        if not isinstance(evidence, dict) or type(evidence.get("approved")) is not bool or not isinstance(evidence.get("reasons"), list):
            raise ValueError("Missing model deployment evidence")
        if artifact["model_id"] != model_identity(artifact):
            raise ValueError("Model content does not match model_id; regenerate the artifact")
    return artifact


def apply_model(prediction, artifact, *, as_of):
    validate_model(artifact, as_of=as_of)
    if artifact.get("segment") != [prediction.prop.league, prediction.prop.market]:
        raise ValueError("Model league/market does not match the prediction")
    if artifact["model_type"] == "histogram":
        prediction = calibrated_prediction(prediction, HistogramCalibrator.from_dict(artifact["calibrator"]))
    return replace(prediction, model_version=artifact["model_id"])


def parse_results(rows, props):
    if not isinstance(rows, list):
        raise ValueError("Backtest results must be a JSON array")
    by_id = {p.prop_id: p for p in props}
    results = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Each result must be an object")
        identifier = required_text(row.get("prop_id"), "prop_id")
        if identifier not in by_id or identifier in results:
            raise ValueError(f"Unknown or duplicate result: {identifier}")
        if row.get("status") not in {"final", "void"}:
            raise ValueError("Results must be final or void")
        settled_at = timestamp(row.get("settled_at"))
        earliest = by_id[identifier].start_time if row["status"] == "final" else by_id[identifier].observed_at
        if settled_at < earliest:
            raise ValueError("Final results must follow game start; voids must follow the prediction")
        results[identifier] = dict(status=row["status"], settled_at=settled_at,
                                  value=number(row.get("value")) if row["status"] == "final" else None)
    return results


def samples_for(predictions, results, *, resolved_before=None):
    samples = []
    for p in predictions:
        result = results.get(p.prop.prop_id)
        if not result or result["status"] != "final" or result["value"] == p.prop.line:
            continue
        if resolved_before is not None and result["settled_at"] >= resolved_before:
            continue
        samples.append((p.p_more/(1-p.p_push), int(result["value"] > p.prop.line)))
    return samples


def backtest(props, history, result_rows, *, validation_start, test_start, quotes=(), payouts=None,
             min_samples=100, window=30, min_games=10, max_history_days=365,
             min_edge=0, min_ev=0, min_validation_days=20, half_life_games=None,
             probability_haircut=.05, max_model_days=90):
    validation_start, test_start = timestamp(validation_start), timestamp(test_start)
    if validation_start >= test_start or type(min_samples) is not int or min_samples < 2:
        raise ValueError("Require ordered validation/test cutoffs and min_samples >= 2")
    market_evidence([], min_samples=min_samples, min_days=min_validation_days)
    if type(max_model_days) is not int or max_model_days < 1:
        raise ValueError("max_model_days must be a positive integer")
    if not 0 <= number(probability_haircut) < 1:
        raise ValueError("probability_haircut must be between zero inclusive and one exclusive")
    if len({p.prop_id for p in props}) != len(props):
        raise ValueError("Use one archived decision snapshot per prop to avoid repeated-outcome bias")
    segments = {(p.league, p.market) for p in props}
    if len(segments) != 1:
        raise ValueError("Backtest one league and market at a time; use --league and --market filters")
    results = parse_results(result_rows, props)
    config = dict(window=window, min_games=min_games, max_history_days=max_history_days)
    if half_life_games is not None:
        config["half_life_games"] = half_life_games
    grouped = defaultdict(list)
    for row in history:
        grouped[(row.player_id, row.league, row.market)].append(row)
    raw, skipped = [], Counter()
    for p in sorted(props, key=lambda p: (p.observed_at, p.prop_id)):
        reason = ineligible_reason(p, as_of=p.observed_at)
        if reason:
            skipped[reason] += 1
            continue
        prediction = project(p, grouped[(p.player_id, p.league, p.market)], as_of=p.observed_at, **config)
        if prediction is None:
            skipped["insufficient_history"] += 1
        else:
            raw.append(prediction)
    training = [p for p in raw if p.prop.observed_at < validation_start]
    validation = [p for p in raw if validation_start <= p.prop.observed_at < test_start]
    testing = [p for p in raw if p.prop.observed_at >= test_start]
    train_samples = samples_for(training, results, resolved_before=validation_start)
    calibrator = HistogramCalibrator.fit(train_samples)
    calibrated_validation = [calibrated_prediction(p, calibrator) for p in validation]
    raw_metrics = probability_metrics(samples_for(validation, results, resolved_before=test_start))
    cal_metrics = probability_metrics(samples_for(calibrated_validation, results, resolved_before=test_start))
    ready = len(train_samples) >= min_samples and raw_metrics["count"] >= min_samples
    chosen, artifact = "raw", None
    if ready:
        if (cal_metrics["expected_calibration_error"] <= raw_metrics["expected_calibration_error"]
                and (cal_metrics["brier_score"], cal_metrics["log_loss"]) <
                    (raw_metrics["brier_score"], raw_metrics["log_loss"])):
            chosen = "histogram"
        evidence_rows = []
        for p in calibrated_validation if chosen == "histogram" else validation:
            outcome = results.get(p.prop.prop_id)
            priced_validation = compare_market(p, quotes, as_of=p.prop.observed_at)
            if (priced_validation.market_comparison and outcome and outcome["status"] == "final"
                    and outcome["settled_at"] < test_start and outcome["value"] != p.prop.line):
                evidence_rows.append((p.p_more/(1-p.p_push), priced_validation.market_comparison["p_more"],
                                      int(outcome["value"] > p.prop.line), p.prop.observed_at.date().isoformat()))
        deployment = market_evidence(evidence_rows, min_samples=min_samples, min_days=min_validation_days)
        artifact = dict(format_version=2, model_type=chosen, calibrator=calibrator.to_dict(),
                        segment=list(next(iter(segments))),
                        deployment=deployment,
                        config=config, fit_cutoff=validation_start.isoformat(),
                        selection_cutoff=test_start.isoformat(), training_samples=len(train_samples),
                        validation_samples=raw_metrics["count"], required_samples=min_samples)
        artifact["model_id"] = model_identity(artifact)
    selected = [apply_model(p, artifact, as_of=p.prop.observed_at) if artifact else p for p in testing]
    priced = [compare_market(p, quotes, as_of=p.prop.observed_at) for p in selected]
    paired_model, paired_market, clv_rows, detailed = [], [], [], []
    for p in priced:
        outcome = results.get(p.prop.prop_id)
        clv = closing_value(p.to_dict(), quotes, as_of=p.prop.start_time)
        if clv:
            clv_rows.append(clv["probability_clv"])
        if p.market_comparison and outcome and outcome["status"] == "final" and outcome["value"] != p.prop.line:
            y = int(outcome["value"] > p.prop.line)
            paired_model.append((p.p_more/(1-p.p_push), y))
            paired_market.append((p.market_comparison["p_more"], y))
        detailed.append(dict(prediction=p.to_dict(), result={**outcome, "settled_at": outcome["settled_at"].isoformat()} if outcome else None,
                             clv=clv))
    simulated, batches = [], defaultdict(list)
    for p in priced:
        batches[p.prop.observed_at].append(p)
    search_truncated, expired_batches = False, 0
    if artifact and artifact["deployment"]["approved"] and payouts:
        for decision_at, batch in sorted(batches.items()):
            if (decision_at-test_start).total_seconds() > max_model_days*86400:
                expired_batches += 1
                continue
            found = optimize(batch, as_of=decision_at, size=payouts.size, count=1, min_probability=0,
                             payouts=payouts, min_edge=min_edge, min_ev=min_ev,
                             probability_haircut=probability_haircut)
            search_truncated |= found.search_truncated
            if not found.entries:
                continue
            entry = found.entries[0]
            outcomes = [results.get(p.prop.prop_id) for p in entry.picks]
            record = dict(as_of=decision_at.isoformat(), entry=entry.to_dict(),
                          realized_net_return=None, status="pending")
            if all(outcomes):
                if any(r["status"] == "void" for r in outcomes):
                    record["status"] = "void_unpriced"
                else:
                    wins = sum((r["value"] > p.prop.line if p.side == "more" else r["value"] < p.prop.line)
                               for p, r in zip(entry.picks, outcomes))
                    pushes = sum(r["value"] == p.prop.line for p, r in zip(entry.picks, outcomes))
                    record.update(status="settled", realized_net_return=payouts.gross_multipliers[f"{wins},{pushes}"]-1)
            simulated.append(record)
    returns = [row["realized_net_return"] for row in simulated if row["realized_net_return"] is not None]
    return dict(status="evaluated" if ready else "insufficient_selection_data", model_artifact=artifact,
                deployment_status="qualified" if artifact and artifact["deployment"]["approved"] else "research_only",
                selected_model=chosen if ready else None, training_samples=len(train_samples), skipped=dict(skipped),
                validation=dict(raw=raw_metrics, histogram=cal_metrics),
                test=probability_metrics(samples_for(selected, results)),
                raw_test=probability_metrics(samples_for(testing, results)),
                market_comparison=dict(paired_count=len(paired_model), model=probability_metrics(paired_model),
                                       market=probability_metrics(paired_market)),
                clv=dict(count=len(clv_rows), mean_probability_clv=sum(clv_rows)/len(clv_rows) if clv_rows else None),
                simulated_entries=simulated, search_truncated=search_truncated,
                simulation=dict(priced_settled_entries=len(returns),
                                expired_model_batches=expired_batches,
                                net_units=sum(returns), roi=sum(returns)/len(returns) if returns else None,
                                pending=sum(r["status"] == "pending" for r in simulated),
                                void_unpriced=sum(r["status"] == "void_unpriced" for r in simulated)),
                test_predictions=detailed,
                policy="Chronological forecasts at observed_at. Fit calibration before validation_start; select by validation Brier with no worsening ECE, log loss breaks ties. Selection excludes outcomes unresolved at test_start. Test outcomes never select or fit the model. Binary scoring excludes ties/voids.",
                simulation_policy="One unit on the highest positive-EV entry per exact observed_at batch, only in the test period and only after passing market validation, until model expiry. EV must remain positive under the probability haircut. Legs need positive market edges. Supply same timestamps for a shared decision board. No repeated prop IDs. Void payouts unpriced and excluded from ROI, with counts shown.",
                limitations=["Historical rows without available_at assume stats were available at completed_at.",
                             "Calibration bins have sampling error; sample counts are not independent-game counts.",
                             "Calibration applies to decisive more/less probabilities; push probabilities remain the empirical baseline.",
                             "No universal Brier threshold or guaranteed profit; market comparisons use only identical matched rows."])
