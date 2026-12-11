import heapq
import itertools
import math
from collections import Counter, defaultdict
from dataclasses import dataclass, replace

from .domain import timestamp


@dataclass(frozen=True)
class Entry:
    picks: tuple
    all_win_probability: float
    expected_return: float | None = None
    correlation_penalty: float = 0
    payout_name: str | None = None
    stress_expected_return: float | None = None
    probability_haircut: float = 0

    def to_dict(self):
        return {"picks": [pick.to_dict() for pick in self.picks],
                "all_win_probability": self.all_win_probability,
                "expected_return": self.expected_return, "payout_name": self.payout_name,
                "correlation_penalty": self.correlation_penalty,
                "stress_expected_return": self.stress_expected_return,
                "probability_haircut": self.probability_haircut,
                "stress_policy": "Subtract the haircut from each unconditional win probability, move it to losses, and keep pushes fixed; sensitivity scenario, not a confidence bound",
                "assumption": "Independent outcomes across different games, conditional on no voids; same-game legs, when allowed, use pooled correlations in a Gaussian copula; supplied high correlations excluded, other unknown correlations remain unmodeled",
                "ranking": "Expected net return per unit stake; absolute correlation only breaks ties" if self.expected_return is not None else "Research only: probability all picks win; no payout estimate"}


@dataclass
class OptimizationResult:
    entries: list
    eligible_candidates: int
    searched_candidates: int
    search_truncated: bool
    visited_nodes: int


def stressed_picks(picks, haircut):
    stressed = []
    for pick in picks:
        win = max(0, pick.probability-haircut)
        other = 1-win-pick.p_push
        stressed.append(replace(pick, selected_side=pick.side,
                                p_more=win if pick.side == "more" else other,
                                p_less=win if pick.side == "less" else other))
    return stressed


def ineligible_reason(prop, *, as_of, max_age_minutes=15):
    now = timestamp(as_of)
    if prop.line <= 0 or (prop.line * 2) % 1:
        return "invalid_line"
    if prop.start_time <= now:
        return "game_started"
    age = (now - prop.observed_at).total_seconds()
    if age < 0 or age > max_age_minutes * 60:
        return "stale_or_future_snapshot"
    if prop.status != "pre_game":
        return "not_pre_game"
    if prop.odds_type != "standard" or prop.is_promo:
        return "nonstandard_or_promo"
    return None


def conflicting_lines(props, *, as_of, max_age_minutes=15):
    lines = defaultdict(set)
    for p in props:
        if not ineligible_reason(p, as_of=as_of, max_age_minutes=max_age_minutes):
            lines[(p.league, p.player_id, p.game_id, p.market)].add(p.line)
    return {p.prop_id for p in props if len(lines[(p.league, p.player_id, p.game_id, p.market)]) > 1}


def optimize(predictions, *, size=2, count=5, as_of, min_probability=.55,
             max_age_minutes=15, candidate_limit=None, max_nodes=200000,
             payouts=None, min_edge=0, min_ev=0, correlations=None,
             max_correlation=.25, max_exposure=None, probability_haircut=0, require_edge=True, joint=None):
    """With a joint model, up to two legs may share a game when their correlation is known, priced jointly."""
    if size not in range(2, 7) or not 1 <= count <= 100:
        raise ValueError("Entry size must be 2-6 and count must be 1-100")
    if joint and not payouts:
        raise ValueError("Same-game pricing requires a payout table")
    if not 0 <= min_probability < 1 or not math.isfinite(max_age_minutes) or max_age_minutes <= 0:
        raise ValueError("Require 0 <= min_probability < 1 and positive max_age_minutes")
    if (candidate_limit is not None and candidate_limit < size) or max_nodes < 1:
        raise ValueError("candidate_limit must cover the entry size; max_nodes must be positive")
    if not math.isfinite(min_edge) or not math.isfinite(min_ev) or min_edge < 0 or min_ev < 0:
        raise ValueError("Minimum edge and EV must be finite and nonnegative")
    if payouts and payouts.size != size:
        raise ValueError("Payout table size must match entry size")
    correlations = correlations or {}
    if not math.isfinite(max_correlation) or not 0 <= max_correlation <= 1:
        raise ValueError("max_correlation must be between zero and one")
    if not math.isfinite(probability_haircut) or not 0 <= probability_haircut < 1:
        raise ValueError("probability_haircut must be between zero inclusive and one exclusive")
    if max_exposure is not None and (type(max_exposure) is not int or max_exposure < 1):
        raise ValueError("max_exposure must be a positive integer")
    if any(len(pair) != 2 or not math.isfinite(value) or abs(value) > 1
           for pair, value in correlations.items()):
        raise ValueError("Correlations require two prop IDs and a coefficient between -1 and 1")
    candidates = [p for p in predictions if not ineligible_reason(p.prop, as_of=as_of,
                  max_age_minutes=max_age_minutes) and p.probability >= min_probability]
    if payouts:
        candidates = [p for p in candidates if p.market_comparison
                      and (p.market_comparison["edge"] > min_edge or not require_edge)]
    candidates.sort(key=lambda p: (-p.probability, p.prop.prop_id))
    eligible_count = len(candidates)
    if candidate_limit is not None:
        candidates = candidates[:candidate_limit]
    heap, counter = [], itertools.count()
    visited = 0
    truncated = eligible_count > len(candidates)
    searched_count = len(candidates)
    selected_combinations = set()
    heap_limit = 1 if max_exposure else count

    def shares_game(picks):
        return len({(p.prop.league, p.prop.game_id) for p in picks}) < len(picks)

    def entry_return(picks):
        if joint and shares_game(picks):
            return payouts.expected_from(joint.distribution(picks))
        return payouts.expected_return(picks)

    def stressed_return(picks):
        if not payouts:
            return None
        return entry_return(stressed_picks(picks, probability_haircut))

    def search(start, picks, product, players, games, teams, prop_ids):
        nonlocal visited, truncated
        if visited >= max_nodes:
            truncated = True
            return
        visited += 1
        needed = size - len(picks)
        if needed == 0:
            if len(teams) >= 2:
                if frozenset(prop_ids) in selected_combinations:
                    return
                score = entry_return(picks) if payouts else product
                if payouts and score <= min_ev:
                    return
                if payouts and stressed_return(picks) <= min_ev:
                    return
                penalty = sum(abs(correlations.get(frozenset((a.prop.prop_id, b.prop.prop_id)), 0))
                              for a, b in itertools.combinations(picks, 2))
                item = (score, -penalty, next(counter), tuple(picks), product)
                if len(heap) < heap_limit:
                    heapq.heappush(heap, item)
                elif item[:2] > heap[0][:2]:
                    heapq.heapreplace(heap, item)
            return
        if len(candidates) - start < needed:
            return
        bound = product * math.prod(p.probability for p in candidates[start:start + needed])
        if not payouts and len(heap) == heap_limit and bound < heap[0][0]:
            return
        for index in range(start, len(candidates) - needed + 1):
            if visited >= max_nodes:
                truncated = True
                break
            candidate = candidates[index]
            p = candidate.prop
            player, game, team = (p.league, p.player_id), (p.league, p.game_id), (p.league, p.team)
            if player in players or p.prop_id in prop_ids:
                continue
            repeats = games.count(game)
            if repeats >= (2 if joint else 1):
                continue
            if repeats and not all(joint.known(candidate, other) for other in picks
                                   if (other.prop.league, other.prop.game_id) == game):
                continue
            if any(abs(correlations.get(frozenset((p.prop_id, other.prop.prop_id)), 0)) > max_correlation
                   for other in picks):
                continue
            search(index + 1, picks + [candidate], product * candidate.probability,
                   players | {player}, games + (game,), teams | {team}, prop_ids | {p.prop_id})

    entries, player_exposure, game_exposure = [], Counter(), Counter()
    while len(entries) < count:
        search(0, [], 1.0, set(), (), set(), set())
        if not heap:
            break
        for score, penalty, _, picks, product in sorted(heap, reverse=True):
            if joint and shares_game(picks):
                product = joint.distribution(picks).get((size, 0), 0.0)
            entries.append(Entry(picks, product, score if payouts else None, -penalty,
                                 payouts.name if payouts else None, stressed_return(picks), probability_haircut))
            selected_combinations.add(frozenset(p.prop.prop_id for p in picks))
            player_exposure.update((p.prop.league, p.prop.player_id) for p in picks)
            game_exposure.update((p.prop.league, p.prop.game_id) for p in picks)
        if not max_exposure:
            break
        candidates = [p for p in candidates
                      if player_exposure[(p.prop.league, p.prop.player_id)] < max_exposure
                      and game_exposure[(p.prop.league, p.prop.game_id)] < max_exposure]
        heap.clear()
    return OptimizationResult(entries, eligible_count, searched_count, truncated, visited)
