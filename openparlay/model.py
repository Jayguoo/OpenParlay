from datetime import timedelta
import math

from .domain import Prediction, timestamp


def project(prop, history, *, as_of, window=30, min_games=10, max_history_days=365,
            half_life_games=None):
    if min_games < 2 or window < min_games:
        raise ValueError("Require window >= min_games >= 2")
    if not isinstance(max_history_days, int) or max_history_days < 1:
        raise ValueError("max_history_days must be a positive integer")
    if half_life_games is not None and (isinstance(half_life_games, bool) or
            not math.isfinite(half_life_games) or half_life_games <= 0):
        raise ValueError("half_life_games must be positive and finite")
    cutoff = min(timestamp(as_of), prop.start_time)
    rows = [row for row in history
            if (row.player_id, row.league, row.market) == (prop.player_id, prop.league, prop.market)
            and cutoff-timedelta(days=max_history_days) <= row.completed_at < cutoff
            and (row.available_at or row.completed_at) < cutoff and row.game_id != prop.game_id]
    if len({row.game_id for row in rows}) != len(rows):
        raise ValueError(f"Duplicate history games for {prop.player_id} / {prop.market}")
    rows = sorted(rows, key=lambda row: (row.completed_at, row.game_id))[-window:]
    if len(rows) < min_games:
        return None
    weights = [2**(-(len(rows)-1-i)/half_life_games) if half_life_games else 1.0
               for i in range(len(rows))]
    total = sum(weights)
    effective = total**2 / sum(w*w for w in weights)
    if effective + 1e-10 < min_games:
        return None
    weights = [w*effective/total for w in weights]
    more = sum(w for row, w in zip(rows, weights) if row.value > prop.line)
    less = sum(w for row, w in zip(rows, weights) if row.value < prop.line)
    pushes = sum(w for row, w in zip(rows, weights) if row.value == prop.line)
    denominator = effective + 2
    mean = sum(row.value*w for row, w in zip(rows, weights))/effective
    return Prediction(prop, mean, (more + 1) / denominator,
                      (less + 1) / denominator, pushes / denominator, len(rows), rows[-1].completed_at,
                      effective_sample_size=effective)
