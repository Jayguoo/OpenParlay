"""Joint parlay pricing: same-game correlation, hit probability, stake sizing, and variance."""
import itertools
import math
import random
from collections import defaultdict
from functools import lru_cache
from statistics import NormalDist

from .market import book_agreement
from .optimizer import ineligible_reason, stressed_picks

NORMAL = NormalDist()
MIN_PAIRS = 200  # Pooled same-game observations needed before a correlation is trusted.
SHRINKAGE = 100  # Pulls thin correlation estimates toward zero.
MAX_RHO = .6
# Heuristic per-leg probability error, in probability points. Not fitted; compare with parlay calibration.
BASE_LEG_ERROR, SINGLE_BOOK_ERROR, LINEUP_PENDING_ERROR = .02, .02, .03
KNOWN_CORRELATION_ERROR, UNKNOWN_CORRELATION_ERROR = .05, .15
PER_ENTRY_CAP, PORTFOLIO_CAP = .02, .05


def estimate_correlations(history):
    """Pool same-game correlations by market pair and team relation from per-player standardized stats."""
    players = defaultdict(list)
    for row in history:
        players[(row.league, row.player_id, row.market)].append(row)
    games = defaultdict(list)
    for (league, player, market), rows in players.items():
        if len(rows) < 10:
            continue
        mean = sum(r.value for r in rows)/len(rows)
        sd = math.sqrt(sum((r.value-mean)**2 for r in rows)/len(rows))
        if sd:
            for r in rows:
                if r.team:
                    games[(league, r.game_id)].append((player, market, r.team, (r.value-mean)/sd))
    totals = defaultdict(lambda: [0, 0.0, 0.0, 0.0])
    for rows in games.values():
        for a, b in itertools.combinations(rows, 2):
            if a[0] == b[0]:
                continue
            first, second = (a, b) if a[1] <= b[1] else (b, a)
            total = totals[(first[1], second[1], "same_team" if a[2] == b[2] else "opponent")]
            total[0] += 1
            total[1] += first[3]*second[3]
            total[2] += first[3]**2
            total[3] += second[3]**2
    estimates = {}
    for key, (pairs, xy, xx, yy) in totals.items():
        raw = xy/math.sqrt(xx*yy) if xx and yy else 0.0
        estimates[key] = dict(rho=max(-MAX_RHO, min(MAX_RHO, raw*pairs/(pairs+SHRINKAGE))), raw=raw, pairs=pairs)
    return estimates


def bivariate_cdf(a, b, rho):
    """P(X<a, Y<b) for standard normals, by integrating Plackett's identity over the correlation."""
    base = NORMAL.cdf(a)*NORMAL.cdf(b)
    if not rho:
        return base

    def density(r):
        scale = 1-r*r
        return math.exp(-(a*a-2*r*a*b+b*b)/(2*scale))/(2*math.pi*math.sqrt(scale))

    steps = 32
    width = rho/steps
    area = density(0)+density(rho)+sum((4 if i % 2 else 2)*density(i*width) for i in range(1, steps))
    return base+area*width/3


def threshold(p):
    return NORMAL.inv_cdf(min(1-1e-12, max(1e-12, p)))


@lru_cache(maxsize=65536)
def pair_table(win_a, push_a, win_b, push_b, rho):
    """Exact (wins, pushes) distribution for two legs under a Gaussian copula."""
    win_cut_a, lose_cut_a = threshold(1-win_a), threshold(1-win_a-push_a)
    win_cut_b, lose_cut_b = threshold(1-win_b), threshold(1-win_b-push_b)

    def above(a, b):
        return bivariate_cdf(-a, -b, rho)

    win_win = above(win_cut_a, win_cut_b)
    win_push = above(win_cut_a, lose_cut_b)-win_win
    push_win = above(lose_cut_a, win_cut_b)-win_win
    push_push = above(lose_cut_a, lose_cut_b)-win_win-win_push-push_win
    win_lose = win_a-win_win-win_push
    lose_win = win_b-win_win-push_win
    push_lose = push_a-push_win-push_push
    lose_push = push_b-win_push-push_push
    cells = {(2, 0): win_win, (1, 1): win_push+push_win, (0, 2): push_push,
             (1, 0): win_lose+lose_win, (0, 1): push_lose+lose_push}
    cells = {key: max(0.0, value) for key, value in cells.items()}
    cells[(0, 0)] = max(0.0, 1-sum(cells.values()))
    total = sum(cells.values())
    return {key: value/total for key, value in cells.items()}


def cholesky(matrix):
    size = len(matrix)
    lower = [[0.0]*size for _ in range(size)]
    for i in range(size):
        for j in range(i+1):
            value = matrix[i][j]-sum(lower[i][k]*lower[j][k] for k in range(j))
            if i == j:
                if value <= 1e-9:
                    return None
                lower[i][i] = math.sqrt(value)
            else:
                lower[i][j] = value/lower[j][j]
    return lower


@lru_cache(maxsize=1024)
def simulated_table(legs, rhos, draws=40000):
    """Deterministic Monte Carlo distribution for three or more legs from one game."""
    size = len(legs)
    scale = 1.0
    while True:
        matrix = [[1.0 if i == j else rhos[i][j]*scale for j in range(size)] for i in range(size)]
        lower = cholesky(matrix)
        if lower:
            break
        scale *= .9
    cuts = [(threshold(1-win), threshold(1-win-push)) for win, push in legs]
    rng = random.Random(0)
    counts = defaultdict(int)
    for _ in range(draws):
        shocks = [rng.gauss(0, 1) for _ in range(size)]
        wins = pushes = 0
        for i in range(size):
            value = sum(lower[i][k]*shocks[k] for k in range(i+1))
            if value > cuts[i][0]:
                wins += 1
            elif value > cuts[i][1]:
                pushes += 1
        counts[(wins, pushes)] += 1
    return {key: count/draws for key, count in counts.items()}


def combine(first, second):
    result = defaultdict(float)
    for (wins_a, pushes_a), chance_a in first.items():
        for (wins_b, pushes_b), chance_b in second.items():
            result[(wins_a+wins_b, pushes_a+pushes_b)] += chance_a*chance_b
    return dict(result)


class JointModel:
    def __init__(self, estimates=None):
        self.estimates = estimates or {}

    def estimate(self, a, b):
        if (a.prop.league, a.prop.game_id) != (b.prop.league, b.prop.game_id):
            return None
        first, second = sorted((a.prop.market, b.prop.market))
        relation = "same_team" if a.prop.team == b.prop.team else "opponent"
        return self.estimates.get((first, second, relation))

    def known(self, a, b):
        estimate = self.estimate(a, b)
        return bool(estimate and estimate["pairs"] >= MIN_PAIRS)

    def rho(self, a, b):
        """Correlation between the two picks winning: stats move together, so opposite sides flip the sign."""
        if not self.known(a, b):
            return 0.0
        return self.estimate(a, b)["rho"]*(1 if a.side == b.side else -1)

    def distribution(self, picks):
        clusters = defaultdict(list)
        for pick in picks:
            clusters[(pick.prop.league, pick.prop.game_id)].append(pick)
        result = {(0, 0): 1.0}
        for cluster in clusters.values():
            legs = [(pick.probability, pick.p_push) for pick in cluster]
            if len(cluster) == 1:
                win, push = legs[0]
                table = {(1, 0): win, (0, 1): push, (0, 0): max(0.0, 1-win-push)}
            elif len(cluster) == 2:
                table = pair_table(*legs[0], *legs[1], self.rho(*cluster))
            else:
                rhos = tuple(tuple(1.0 if a is b else self.rho(a, b) for b in cluster) for a in cluster)
                table = simulated_table(tuple(legs), rhos)
            result = combine(result, table)
        return result


def kelly_fraction(outcomes):
    """Full-Kelly stake fraction for (gross multiplier, probability) outcomes, by bisection on log growth."""
    def growth_slope(f):
        return sum(p*(m-1)/(1+f*(m-1)) for m, p in outcomes if p)

    if growth_slope(0) <= 0:
        return 0.0
    low, high = 0.0, 1-1e-9
    if growth_slope(high) > 0:
        return high
    for _ in range(60):
        middle = (low+high)/2
        if growth_slope(middle) > 0:
            low = middle
        else:
            high = middle
    return low


def variance_profile(outcomes, stake_fraction, *, entries=200, paths=500):
    mean = sum(p*m for m, p in outcomes)
    sd = math.sqrt(max(0.0, sum(p*(m-mean)**2 for m, p in outcomes)))
    losing = min(1.0, sum(p for m, p in outcomes if m < 1))
    streak = None
    if 0 < losing < 1:
        streak = max(1, round(math.log(entries*(1-losing))/-math.log(losing)))
    drawdown = None
    if stake_fraction > 0:
        multipliers, chances = zip(*outcomes)
        rng = random.Random(0)
        hits = 0
        for _ in range(paths):
            bankroll = peak = 1.0
            for m in rng.choices(multipliers, chances, k=entries):
                bankroll *= 1+stake_fraction*(m-1)
                peak = max(peak, bankroll)
                if bankroll <= .75*peak:
                    hits += 1
                    break
        drawdown = hits/paths
    return dict(return_sd_per_unit=sd, losing_probability=losing, typical_worst_losing_streak=streak,
                drawdown_25pct_probability=drawdown, horizon_entries=entries,
                basis="Haircut probabilities at the suggested stake; assumes every entry looks like this one")


def read_parlay(picks, *, joint, now, payouts=None, haircut=.05, context=None, bankroll=None,
                fraction=.25, max_stake=None, max_age_minutes=15, min_books=1, max_book_spread=1.0):
    """Produce the full reading for a set of legs: hit chance, range, value, stake, variance, and warnings."""
    context = context or {}
    size = len(picks)
    distribution = joint.distribution(picks)
    independent = JointModel().distribution(picks)
    hit = distribution.get((size, 0), 0.0)
    legs, blocked, warnings, error, unconfirmed = [], [], [], 0.0, False
    for pick in picks:
        p = pick.prop
        info = context.get(p.prop_id, {})
        flags = list(info.get("flags", []))
        reason = ineligible_reason(p, as_of=now, max_age_minutes=max_age_minutes) or info.get("blocked")
        if reason:
            blocked.append(f"{p.player_name}: {reason}")
        market = pick.market_comparison or {}
        if market.get("stale_signal"):
            flags.append("line_lagging")
        agreement = (book_agreement(market, min_books=min_books, max_spread=max_book_spread)
                     if market else "too_few_books")
        if agreement:
            unconfirmed = True
            flags.append(agreement)
            warnings.append(f"{p.player_name}: " + (
                f"needs {min_books} books at this exact line" if agreement == "too_few_books"
                else f"books are more than {100*max_book_spread:g} points apart"))
        variance = BASE_LEG_ERROR**2+(market.get("book_spread", 0)/2)**2+(market.get("bid_ask", 0)/2)**2
        if len(market.get("books", [])) < 2:
            variance += SINGLE_BOOK_ERROR**2
        if "lineup_pending" in flags or "starter_unconfirmed" in flags:
            variance += LINEUP_PENDING_ERROR**2
        leg_error = math.sqrt(variance)
        if pick.probability > 0:
            error += (leg_error/pick.probability)**2
        legs.append(dict(prop_id=p.prop_id, player=p.player_name, market=p.market, line=p.line, side=pick.side,
                         win=pick.probability, push=pick.p_push, error=leg_error, flags=flags,
                         books=market.get("books", []), depth=market.get("depth"),
                         book_prices=market.get("book_prices", {}), book_spread=market.get("book_spread"),
                         minutes_to_start=(p.start_time-now).total_seconds()/60, info=info.get("info", {})))
    pairs = []
    for a, b in itertools.combinations(picks, 2):
        if (a.prop.league, a.prop.game_id) != (b.prop.league, b.prop.game_id):
            continue
        estimate = joint.estimate(a, b)
        known = joint.known(a, b)
        error += (KNOWN_CORRELATION_ERROR if known else UNKNOWN_CORRELATION_ERROR)**2
        if not known:
            warnings.append(f"Not enough same-game data for {a.prop.player_name} + {b.prop.player_name}; treated as independent")
        pairs.append(dict(a=a.prop.player_name, b=b.prop.player_name, rho=joint.rho(a, b), known=known,
                          pairs=estimate["pairs"] if estimate else 0))
    if len({p.prop.player_id for p in picks}) != size:
        blocked.append("The same player appears twice")
    if len({(p.prop.league, p.prop.team) for p in picks}) < 2:
        blocked.append("Entries need players from at least two teams")
    spread = 1.96*math.sqrt(error)
    reading = dict(size=size, hit_probability=hit,
                   hit_range=[hit*math.exp(-spread), min(1.0, hit*math.exp(spread))],
                   independent_hit_probability=independent.get((size, 0), 0.0), same_game_pairs=pairs,
                   legs=legs, blocked=blocked, warnings=warnings, verdict="blocked" if blocked else "no_payout",
                   range_note="Heuristic range from book disagreement, spreads, and lineup status; not a statistical confidence interval")
    if payouts is None or payouts.size != size:
        return reading
    gross = payouts.gross_multipliers
    outcomes = [(gross[f"{w},{u}"], p) for (w, u), p in distribution.items()]
    stressed = joint.distribution(stressed_picks(picks, haircut))
    stressed_outcomes = [(gross[f"{w},{u}"], p) for (w, u), p in stressed.items()]
    expected, stress = sum(m*p for m, p in outcomes)-1, sum(m*p for m, p in stressed_outcomes)-1
    full_kelly = kelly_fraction(stressed_outcomes) if stress > 0 and not blocked and not unconfirmed else 0.0
    stake_fraction = min(PER_ENTRY_CAP, fraction*full_kelly)
    stake = bankroll*stake_fraction if bankroll else None
    if stake is not None and max_stake is not None:
        stake = min(stake, max_stake)
        stake_fraction = stake/bankroll
    reading.update(payout_name=payouts.name, expected_return=expected, stress_expected_return=stress,
                   profit_probability=sum(p for m, p in outcomes if m > 1),
                   refund_probability=sum(p for m, p in outcomes if m == 1),
                   loss_probability=sum(p for m, p in outcomes if m < 1),
                   full_kelly_fraction=full_kelly, stake_fraction=stake_fraction, stake=stake,
                   variance=variance_profile(stressed_outcomes, stake_fraction))
    if not blocked:
        reading["verdict"] = ("no_edge" if expected <= 0 else "unconfirmed" if unconfirmed
                              else "plus_ev" if stress > 0 else "thin_edge")
    return reading


def cap_portfolio(readings, *, bankroll=None, cap=PORTFOLIO_CAP):
    """Scale simultaneous stakes so that one run never risks more than the cap in total."""
    total = sum(r.get("stake_fraction", 0) for r in readings)
    if total > cap:
        for r in readings:
            r["stake_fraction"] *= cap/total
            if bankroll:
                r["stake"] = bankroll*r["stake_fraction"]
    return readings
