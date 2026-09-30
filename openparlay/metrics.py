import math
import random
from collections import defaultdict
from dataclasses import dataclass

from .domain import number


def probability(value):
    value = number(value)
    if not 0 <= value <= 1:
        raise ValueError("Probability must be between zero and one")
    return value


def validated_samples(samples):
    rows = []
    for p, outcome in samples:
        if outcome not in (0, 1):
            raise ValueError("Binary outcomes must be zero or one")
        rows.append((probability(p), int(outcome)))
    return rows


def probability_metrics(samples, *, bins=10):
    if not isinstance(bins, int) or not 1 <= bins <= 100:
        raise ValueError("Require 1-100 calibration bins")
    rows = validated_samples(samples)
    groups = [[] for _ in range(bins)]
    for p, y in rows:
        groups[min(int(p * bins), bins - 1)].append((p, y))
    calibration = []
    for index, group in enumerate(groups):
        calibration.append(dict(lower=index / bins, upper=(index + 1) / bins,
                                count=len(group),
                                mean_probability=sum(p for p, _ in group) / len(group) if group else None,
                                observed_rate=sum(y for _, y in group) / len(group) if group else None))
    result = dict(count=len(rows), brier_score=None, log_loss=None,
                  expected_calibration_error=None, brier_skill_vs_coinflip=None,
                  calibration_bins=calibration, log_loss_clip=1e-15)
    if rows:
        brier = sum((p-y)**2 for p, y in rows) / len(rows)
        logloss = -sum(math.log(max(1e-15, min(1-1e-15, p if y else 1-p)))
                       for p, y in rows) / len(rows)
        ece = sum(b["count"] * abs(b["mean_probability"]-b["observed_rate"])
                  for b in calibration if b["count"]) / len(rows)
        result.update(brier_score=brier, log_loss=logloss,
                      expected_calibration_error=ece, brier_skill_vs_coinflip=1-brier/.25)
    return result


def market_evidence(rows, *, min_samples=100, min_days=20):
    if type(min_samples) is not int or min_samples < 2 or type(min_days) is not int or min_days < 2:
        raise ValueError("Evidence requires at least two samples and two validation days")
    groups = defaultdict(list)
    model, market = [], []
    for p, q, y, day in rows:
        p, q = probability(p), probability(q)
        validated_samples([(p, y)])
        groups[day].append((q-y)**2 - (p-y)**2)
        model.append((p, y))
        market.append((q, y))
    model_metrics, market_metrics = probability_metrics(model), probability_metrics(market)
    interval = None
    if len(groups) >= 2:
        blocks = [(sum(group), len(group)) for _, group in sorted(groups.items())]
        rng, samples = random.Random(0), []
        for _ in range(2000):
            drawn = [blocks[rng.randrange(len(blocks))] for _ in blocks]
            samples.append(sum(s for s, _ in drawn)/sum(n for _, n in drawn))
        samples.sort()
        interval = [samples[24], samples[1975]]
    reasons = []
    if len(rows) < min_samples:
        reasons.append("insufficient_matched_market_samples")
    if len(groups) < min_days:
        reasons.append("insufficient_validation_days")
    if interval is None or interval[0] <= 0:
        reasons.append("market_brier_improvement_not_established")
    if not rows or model_metrics["log_loss"] >= market_metrics["log_loss"]:
        reasons.append("market_log_loss_not_improved")
    return dict(approved=not reasons, reasons=reasons, paired_samples=len(rows),
                validation_days=len(groups), required_samples=min_samples, required_days=min_days,
                brier_gain_interval=interval, model=model_metrics, market=market_metrics,
                method="2000 deterministic UTC decision-day block bootstrap resamples; 97.5% percentile interval for two candidate models; approximate, not proof of future edge")


@dataclass(frozen=True)
class HistogramCalibrator:
    counts: tuple
    wins: tuple
    strength: float = 20

    @classmethod
    def fit(cls, samples, *, bins=10, strength=20):
        if not isinstance(bins, int) or not 1 <= bins <= 100 or number(strength) <= 0:
            raise ValueError("Invalid calibration bins or prior strength")
        counts, wins = [0]*bins, [0]*bins
        for p, y in validated_samples(samples):
            index = min(int(p*bins), bins-1)
            counts[index] += 1
            wins[index] += y
        return cls(tuple(counts), tuple(wins), float(strength))

    def predict(self, p):
        p = probability(p)
        index = min(int(p*len(self.counts)), len(self.counts)-1)
        return (self.wins[index] + self.strength*p) / (self.counts[index] + self.strength)

    def to_dict(self):
        return dict(counts=list(self.counts), wins=list(self.wins), strength=self.strength)

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict):
            raise ValueError("Invalid calibration histogram")
        counts, wins = data.get("counts"), data.get("wins")
        if not isinstance(counts, list) or not isinstance(wins, list) or not 1 <= len(counts) <= 100 or len(counts) != len(wins):
            raise ValueError("Invalid calibration histogram")
        if any(type(n) is not int or type(w) is not int or not 0 <= w <= n
               for n, w in zip(counts, wins)) or number(data.get("strength")) <= 0:
            raise ValueError("Invalid calibration counts or strength")
        return cls(tuple(counts), tuple(wins), float(data["strength"]))
