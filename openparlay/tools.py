"""Betting tools: odds conversion, parlay/hedge calculators, odds screen, arbitrage and +EV finders.

Pure functions over The Odds API v4 event shape (decimal odds), so they test without network.
"""
import json
import os
from functools import lru_cache
from math import exp, floor
from pathlib import Path
from urllib.parse import urlencode

from .providers import ODDS_API, get_json


def to_decimal(american):
    a = float(american)
    if a == 0 or -100 < a < 100:
        raise ValueError("American odds must be <= -100 or >= +100")
    return a / 100 + 1 if a > 0 else 100 / -a + 1


def to_american(decimal):
    if decimal <= 1:
        raise ValueError("Decimal odds must be > 1")
    return (decimal - 1) * 100 if decimal >= 2 else -100 / (decimal - 1)


def _prices(decimals, minimum=1):
    """Validate decimal prices: finite, > 1, and at least `minimum` of them."""
    from math import isfinite
    if len(decimals) < minimum or any(not isfinite(d) or d <= 1 for d in decimals):
        raise ValueError(f"Need at least {minimum} valid decimal price(s), each greater than 1")


def _amount(value, name, positive=False):
    from math import isfinite
    if not isfinite(value) or value < 0 or (positive and value == 0):
        raise ValueError(f"{name} must be {'greater than' if positive else 'at least'} 0")


def parlay(stake, decimals, boost=None):
    """Boost (percent) applies to profit only, as on OddsJam's calculator."""
    _prices(decimals)
    _amount(stake, "Stake")
    total = 1.0
    for d in decimals:
        total *= d
    payout = stake * total
    profit = payout - stake
    if boost is not None:
        profit *= 1 + boost / 100
    return dict(decimal=total, american=to_american(total), payout=stake + profit, profit=profit)


def hedge_pair(decimal_a, decimal_b, stake_a=None, stake_b=None):
    """Two-sided calculator: set one stake, the other follows so both sides pay out equally."""
    if (stake_a is None) == (stake_b is None):
        raise ValueError("Give exactly one stake")
    _prices([decimal_a, decimal_b])
    _amount(stake_a if stake_a is not None else stake_b, "Stake", positive=True)
    payout = stake_a * decimal_a if stake_a is not None else stake_b * decimal_b
    stake_a, stake_b = payout / decimal_a, payout / decimal_b
    total = stake_a + stake_b
    # OddsJam reports profit % relative to payout, not total stake
    return dict(stake_a=stake_a, stake_b=stake_b, payout=payout, total_stake=total,
                profit=payout - total, profit_pct=(payout - total) / payout * 100)


# ponytail: NBA/NCAAF/NCAAB use a normal model of the final margin, sd = rough public league averages (no key-number
# effects there). NFL uses an empirical spread-conditioned margin table instead, see _nfl_margins below.
MARGIN_SD = {"NFL": 13.5, "NCAAF": 16.0, "NBA": 12.0, "NCAAB": 11.0}


def _sd(league):
    if league.upper() not in MARGIN_SD:
        raise ValueError("League must be one of " + ", ".join(MARGIN_SD))
    return MARGIN_SD[league.upper()]


def _fair_american(p):
    return to_american(1 / p)


# NFL margin table: openparlay/margins.json, derived from nflverse/nfldata data/games.csv
# (https://github.com/nflverse/nfldata, CC BY 4.0, columns spread_line/home_score/away_score), 1999-2026.
# Bucket s = round-half-up |closing spread| (2.5 and 3.0 -> 3), holding the favorite's final-margin counts; thin
# buckets (<300 games) are pooled with neighbours (see margins.json "meta"). Counts are per-game, not smoothed.
@lru_cache(maxsize=1)
def _nfl_margins():
    with open(Path(__file__).with_name("margins.json"), encoding="utf-8") as f:
        raw = json.load(f)["buckets"]
    table = {int(s): {int(m): n for m, n in b["margins"].items()} for s, b in raw.items()}
    # Raw bucket win rates are not quite monotone in spread (sampling noise, e.g. 5 vs 6), so the moneyline uses
    # pool-adjacent-violators isotonic smoothing of P(fav win), weighted by pooled sample size.
    blocks = []  # [weighted_sum, weight, count]
    for s in sorted(table):
        t = table[s]
        n = sum(t.values())
        blocks.append([(sum(c for m, c in t.items() if m > 0) + .5 * t.get(0, 0)), n, 1])
        while len(blocks) > 1 and blocks[-2][0] / blocks[-2][1] > blocks[-1][0] / blocks[-1][1]:
            x = blocks.pop()
            blocks[-1] = [blocks[-1][0] + x[0], blocks[-1][1] + x[1], blocks[-1][2] + x[2]]
    iso = [b[0] / b[1] for b in blocks for _ in range(b[2])]
    return table, iso


def _nfl_bucket(spread):
    """Margin counts {margin: n} for supported |spread| values."""
    table, _ = _nfl_margins()
    top = max(table)
    if abs(spread) > top:
        raise ValueError(f"NFL spread magnitude must not exceed {top}")
    s = floor(abs(spread) + .5)
    return table[s], s


def _cover(counts, line, theta=0.0):
    """P(favorite wins the bet at `line`), pushes removed, under counts tilted by exp(theta * margin)."""
    win = push = tot = 0.0
    for m, n in counts.items():
        w = n * exp(theta * m)
        tot += w
        if m > line:
            win += w
        elif m == line:
            push += w
    return win / (tot - push)


def _half_point_nfl(spread, p):
    """Calibration: exponentially tilt the bucket's margin counts, w(m) ~ n(m) * exp(theta * m), and solve theta by
    bisection so the price at the given line equals the devigged market price p. A tilt shifts the mean margin but
    leaves mass on the integers, so the 3 and 7 spikes survive; a plain shift of one distribution would erase them."""
    counts, _ = _nfl_bucket(spread)
    line = abs(spread)
    lo, hi = -4.0, 4.0
    if not _cover(counts, line, lo) < p < _cover(counts, line, hi):
        return None
    for _ in range(100):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if _cover(counts, line, mid) < p else (lo, mid)
    theta = (lo + hi) / 2
    return {label: _cover(counts, line + d, theta) for label, d in (("minus_half", -.5), ("same", 0), ("plus_half", .5))}


def half_point(league, spread, fave_decimal, dog_decimal):
    """Fair price of the favorite at spread-0.5, spread, spread+0.5, anchored to the devigged market price.

    NFL: empirical spread-conditioned margins, tilted to match the market price (see _half_point_nfl); a negative
    spread is treated as the same favorite line. Other leagues, and NFL prices outside the tilt range: normal model.
    """
    from statistics import NormalDist
    sd, z = _sd(league), NormalDist()
    p = devig([fave_decimal, dog_decimal])[0]
    probs, model = None, "normal approximation"
    if league.upper() == "NFL":
        probs = _half_point_nfl(spread, p)
        if probs:
            model = f"empirical NFL margins (nflverse, bucket {_nfl_bucket(spread)[1]}), calibrated to market price"
    if probs is None:
        line = abs(spread)
        mu = line - sd * z.inv_cdf(1 - p)  # median margin implied by the market price
        probs = {label: 1 - z.cdf((line + d - mu) / sd) for label, d in
                 (("minus_half", -.5), ("same", 0), ("plus_half", .5))}
    if spread < 0:
        probs["minus_half"], probs["plus_half"] = probs["plus_half"], probs["minus_half"]
    return {label: dict(line=spread + d, fair_prob_pct=probs[label] * 100, fair_american=_fair_american(probs[label]),
                        model=model) for label, d in (("minus_half", -.5), ("same", 0), ("plus_half", .5))}


def spread_to_moneyline(league, spread):
    from statistics import NormalDist
    sd = _sd(league)
    if league.upper() == "NFL":
        table, iso = _nfl_margins()
        bucket = _nfl_bucket(spread)[1]
        p, model = iso[bucket], f"empirical NFL margins (nflverse, bucket {bucket}, isotonic-smoothed)"
    else:
        p, model = NormalDist().cdf(abs(spread) / sd), "normal approximation"
    return dict(favorite_win_pct=p * 100, favorite_fair_american=_fair_american(p),
                underdog_fair_american=_fair_american(1 - p), model=model)


MAX_GAMES, MAX_PARLAYS, MAX_LIST, MAX_COUNT = 15, 50_000, 50, 1000


def round_robin(stake, decimals, size, at_most=False, results=None):
    """Every `size`-leg parlay of the games (or sizes 2..size when at_most), `stake` each.

    results: per game "W"/"L"/"P" for the simulated outcome; a loss kills a parlay, a push drops the leg.
    """
    from itertools import combinations
    from math import comb
    n = len(decimals)
    results = results or ["W"] * n
    if len(results) != n or any(r not in ("W", "L", "P") for r in results):
        raise ValueError("Results must be one of W, L, P per game")
    if not 2 <= size <= n:
        raise ValueError("Parlay size must be between 2 and the number of games")
    if stake < 0:
        raise ValueError("Stake must be >= 0")
    sizes = range(2, size + 1) if at_most else [size]
    if n > MAX_GAMES or sum(comb(n, k) for k in sizes) > MAX_PARLAYS:
        raise ValueError(f"Too many parlays: use at most {MAX_GAMES} games and {MAX_PARLAYS:,} combinations")
    risk = best = actual = 0.0
    for k in sizes:
        for combo in combinations(range(n), k):
            risk += stake
            best += stake * (_product(decimals[i] for i in combo) - 1)
            if any(results[i] == "L" for i in combo):
                actual -= stake
            else:
                actual += stake * (_product(decimals[i] for i in combo if results[i] == "W") - 1)
    return dict(max_win=best, total_risk=risk, simulated_result=actual)


def _product(values):
    total = 1.0
    for v in values:
        total *= v
    return total


def odds_convert(american=None, decimal=None, prob=None):
    given = [x for x in (american, decimal, prob) if x is not None]
    if len(given) != 1:
        raise ValueError("Fill in exactly one of American, decimal or probability")
    if prob is not None and not 0 < prob < 100:
        raise ValueError("Probability must be between 0 and 100")
    d = to_decimal(american) if american is not None else decimal if decimal is not None else 100 / prob
    _prices([d])
    return dict(american=to_american(d), decimal=d, probability_pct=100 / d)


def prediction_market(cents):
    """Contract price in cents -> odds in every format. Fractional is reduced, as on OddsJam."""
    from fractions import Fraction
    if not 0 < cents < 100:
        raise ValueError("Price must be between 0 and 100 cents")
    decimal = 100 / cents
    frac = ((100 - Fraction(str(cents))) / Fraction(str(cents))).limit_denominator(1000)
    return dict(american=round(to_american(decimal)), decimal=decimal, fractional=f"{frac.numerator}/{frac.denominator}",
                prob_pct=float(cents))


def implied_probability(decimal):
    _prices([decimal])
    return 100 / decimal


def hold(decimals):
    """Hold == vig: overround of the implied probabilities, in percent."""
    _prices(decimals, minimum=2)
    return (sum(1 / d for d in decimals) - 1) * 100


def poisson(mean, k):
    from math import exp, lgamma, log
    if not (0 <= mean <= MAX_COUNT and 0 <= k <= MAX_COUNT) or int(k) != k:
        raise ValueError(f"Mean must be 0..{MAX_COUNT} and the count a whole number 0..{MAX_COUNT}")
    k = int(k)
    # log space: exp(-mean) alone underflows to 0 for large means
    pmf = [exp(-mean + i * log(mean) - lgamma(i + 1)) if mean else float(i == 0) for i in range(k + 1)]
    exactly, at_most = pmf[k], sum(pmf)
    return dict(exactly=exactly * 100, at_most=at_most * 100, at_least=(1 - at_most + exactly) * 100)


def _percent(value, name):
    if not 0 <= value <= 100:
        raise ValueError(f"{name} must be between 0 and 100")


def expected_value(wager, decimal, win_pct):
    _prices([decimal])
    _amount(wager, "Wager")
    _percent(win_pct, "Win probability")
    p = win_pct / 100
    return p * wager * (decimal - 1) - (1 - p) * wager


def kelly(multiplier, decimal, win_pct, bankroll=5000.0):
    _prices([decimal])
    _amount(multiplier, "Kelly multiplier")
    _amount(bankroll, "Bankroll")
    _percent(win_pct, "Win probability")
    b, p = decimal - 1, win_pct / 100
    fraction = max(0.0, (b * p - (1 - p)) / b) * multiplier
    return dict(ev_pct=(p * decimal - 1) * 100, fraction_pct=fraction * 100, wager=fraction * bankroll)


def no_vig(decimals):
    _prices(decimals, minimum=2)
    fair = devig(decimals)
    return [dict(prob_pct=p * 100, american=round(to_american(1 / p))) for p in fair]


def bonus_conversion(free_amount, free_decimal, hedge_decimal):
    """Free bet stake isn't returned on a win, so it pays only profit; hedge the other side to equalize."""
    _prices([free_decimal, hedge_decimal])
    _amount(free_amount, "Free play amount", positive=True)
    win = free_amount * (free_decimal - 1)
    hedge_stake = win / hedge_decimal
    profit = win - hedge_stake
    return dict(hedge_stake=hedge_stake, profit=profit, profit_pct=profit / free_amount * 100)


def devig(decimals):
    """Multiplicative devig -> fair probabilities. ponytail: overstates longshot prob; add power/Shin if it matters."""
    _prices(decimals, minimum=2)
    implied = [1 / d for d in decimals]
    total = sum(implied)
    return [p / total for p in implied]


def devig_power(decimals):
    """Power devig: find k with sum((1/d)^k) == 1. Shrinks longshots more than multiplicative devig does."""
    _prices(decimals, minimum=2)
    implied = [1 / d for d in decimals]
    if sum(implied) <= 1:  # no vig to remove: just normalize
        return devig(decimals)
    lo, hi = 1.0, 2.0
    while sum(p ** hi for p in implied) > 1 and hi < 1e6:  # grow the bracket until it contains the root
        lo, hi = hi, hi * 2
    for _ in range(100):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if sum(p ** mid for p in implied) > 1 else (lo, mid)
    return [p ** ((lo + hi) / 2) for p in implied]


EXCHANGE_COMMISSION = {
    # 5% illustrative base; residence and rewards vary: https://support.betfair.com/app/answers/detail/412-exchange-what-is-the-market-base-rate (2026-12-02)
    "betfair_ex_eu": .05,
    # 5% illustrative base; rewards vary: https://support.betfair.com/app/answers/detail/412-exchange-what-is-the-market-base-rate (2026-12-02)
    "betfair_ex_uk": .05,
    # 6% sports base; NRL and racing higher: https://www.betfair.com.au/hub/help/commissions-charges (2026-12-02)
    "betfair_ex_au": .06,
    # 2% or 4% depending on customer: https://www.matchbook.com/page/getting_started/placing-bets-on-matchbook (2026-12-02)
    "matchbook": .02,
}

# US bookmaker regions us and us2, excluding us_ex exchanges: https://the-odds-api.com/sports-odds-data/bookmaker-apis.html (2026-12-02)
US_BOOKS = (
    "betonlineag", "betmgm", "betrivers", "betus", "bovada", "williamhill_us",
    "circasports", "draftkings", "fanatics", "fanduel", "lowvig", "mybookieag",
    "ballybet", "betanysports", "betparx", "betwhale", "courtside", "espnbet",
    "fliff", "hardrockbet", "hardrockbet_az", "hardrockbet_fl", "hardrockbet_oh", "rebet",
)
EXCHANGE_BOOKS = tuple(EXCHANGE_COMMISSION)


def prep(events, books=None, commission=True):
    """Copy events, keep only `books` (if given), and net exchange commission off winnings."""
    import copy
    out = []
    for ev in events:
        bks = []
        for bk in ev.get("bookmakers", []):
            if books and bk["key"] not in books:
                continue
            bk = copy.deepcopy(bk)  # the result never aliases the caller's data
            rate = EXCHANGE_COMMISSION.get(bk["key"], 0) if commission else 0
            for m in bk["markets"] if rate else ():
                for o in m["outcomes"]:
                    o["price"] = 1 + (o["price"] - 1) * (1 - rate)
            bks.append(bk)
        out.append(dict(ev, bookmakers=bks))
    return out


def ev_pct(decimal, fair_prob):
    return (fair_prob * decimal - 1) * 100


def arb(best_decimals, bankroll=100.0):
    """best_decimals: best price per mutually exclusive outcome. Returns stakes if guaranteed profit exists."""
    _prices(best_decimals, minimum=2)  # one outcome is not an arbitrage
    _amount(bankroll, "Bankroll")
    inv = [1 / d for d in best_decimals]
    total = sum(inv)
    if total >= 1:
        return None
    return dict(margin_pct=(1 / total - 1) * 100, stakes=[bankroll * p / total for p in inv],
                profit=bankroll / total - bankroll)


def screen(events):
    """Per event/market/outcome: every book's price, best first."""
    rows = []
    for ev in events:
        grid = {}
        for bk in ev.get("bookmakers", []):
            for mk in bk.get("markets", []):
                if mk["key"].endswith("_lay"):  # exchange lay prices are not back bets
                    continue
                for o in mk["outcomes"]:
                    key = (mk["key"], o["name"], o.get("point"), o.get("description"))
                    grid.setdefault(key, []).append(dict(book=bk["key"], price=o["price"]))
        for (market, name, point, desc), prices in grid.items():
            prices.sort(key=lambda p: -p["price"])
            rows.append(dict(event=ev["id"], game=f'{ev["away_team"]} @ {ev["home_team"]}',
                             start=ev["commence_time"], market=market, outcome=name, point=point,
                             description=desc, best=prices[0], prices=prices))
    return rows


def _two_sided(ev, market):
    """Yield (point, {outcome: {book: price}}) groups where each point has the same outcome set."""
    groups = {}
    for bk in ev.get("bookmakers", []):
        for mk in bk.get("markets", []):
            if mk["key"] != market:
                continue
            for o in mk["outcomes"]:
                pt = o.get("point")
                if market == "spreads":
                    if o["name"] not in {ev["home_team"], ev["away_team"]}:
                        continue
                    if pt is not None and o["name"] == ev["away_team"]:
                        pt = -pt
                # player props share a point across players, so the description (player) is part of the key
                groups.setdefault((pt, o.get("description")), {}).setdefault((o["name"], o.get("point")), {})[bk["key"]] = o["price"]
    return groups


ARB_CAVEATS = [
    "Indicative only: verify every leg's live price and limit before betting.",
    "Matching teams, market and line does not prove identical settlement rules across books "
    "(voids/pushes, shortened or suspended games, pitcher changes, overtime handling).",
]


def _quote_time(value):
    """Aware UTC datetime from an ISO-8601 string, or None if missing/unparseable/naive."""
    from datetime import datetime, timezone
    if not isinstance(value, str):
        return None
    try:
        dt = datetime.fromisoformat(value.strip().replace("Z", "+00:00").replace("z", "+00:00"))
    except ValueError:
        return None
    return dt.astimezone(timezone.utc) if dt.tzinfo else None


def _fresh_markets(ev, now, max_age):
    """Copy of ev keeping only markets with a parseable, non-stale timestamp, plus {(book, market): age_s}."""
    ages, books = {}, []
    for bk in ev.get("bookmakers", []):
        kept = []
        for mk in bk.get("markets", []):
            # the market's own timestamp is the most specific; fall back to the bookmaker's
            ts = _quote_time(mk.get("last_update")) or _quote_time(bk.get("last_update"))
            if ts is None:
                continue
            age = (now - ts).total_seconds()
            if age > max_age or age < -60:  # stale, or a clock-skewed future stamp
                continue
            ages[(bk["key"], mk["key"])] = max(age, 0.0)
            kept.append(mk)
        books.append(dict(bk, markets=kept))
    return dict(ev, bookmakers=books), ages


def _h2h_expected(ev):
    teams = {ev["home_team"], ev["away_team"]}
    sport = ev.get("sport_key", "")
    if len(teams) != 2:
        return None
    if sport.startswith("soccer_"):
        return teams | {"Draw"}
    if sport in {"basketball_nba", "basketball_wnba", "basketball_ncaab", "baseball_mlb"}:
        return teams
    return None


def find_arbs(events, bankroll=100.0, max_age_seconds=300, max_spread_seconds=120, now=None):
    """Two/three-way arbs across books. Quotes need a parseable last_update no older than max_age_seconds,
    and the chosen legs must be within max_spread_seconds of each other. Every result is indicative."""
    from datetime import datetime, timezone
    from math import isfinite
    _amount(bankroll, "Bankroll")
    for name, v in (("max_age_seconds", max_age_seconds), ("max_spread_seconds", max_spread_seconds)):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not isfinite(v) or v < 0:
            raise ValueError(f"{name} must be a non-negative number")
    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        raise ValueError("now must be timezone-aware")
    out = []
    for ev in events:
        ev, ages = _fresh_markets(ev, now, max_age_seconds)
        for market in {m["key"] for b in ev.get("bookmakers", []) for m in b.get("markets", [])
                       if m["key"] in {"h2h", "spreads", "totals"}}:
            for (pt, desc), outcomes in _two_sided(ev, market).items():
                names = {name for name, _ in outcomes}
                teams = {ev["home_team"], ev["away_team"]}
                sport = ev.get("sport_key", "")
                if desc is not None or len(teams) != 2:
                    continue
                if market == "h2h":
                    # Only explicit known settlement formats establish whether a draw is possible.
                    expected = _h2h_expected(ev)
                    if expected is None:
                        continue
                    if pt is not None or names != expected or len(outcomes) != len(expected):
                        continue
                    if sport.startswith("soccer_"):
                        complete_books = set.intersection(*(set(prices) for prices in outcomes.values()))
                        outcomes = {key: {book: price for book, price in prices.items() if book in complete_books}
                                    for key, prices in outcomes.items()}
                        if not complete_books:
                            continue
                else:
                    if not (sport.startswith("soccer_") or sport in {"americanfootball_nfl", "americanfootball_ncaaf", "basketball_nba", "basketball_wnba", "basketball_ncaab", "baseball_mlb"}):
                        continue
                    if not isinstance(pt, (int, float)) or not isfinite(pt) or pt % 1 != .5:
                        continue
                    if market == "totals":
                        if names != {"Over", "Under"} or len(outcomes) != 2:
                            continue
                    elif names != teams or len(outcomes) != 2 or sum(point for _, point in outcomes) != 0:
                        continue
                best = {k: max(v.items(), key=lambda kv: kv[1]) for k, v in outcomes.items()}
                result = arb([p for _, p in best.values()], bankroll)
                if result:
                    leg_ages = [ages[(b, market)] for b, _ in best.values()]
                    if max(leg_ages) - min(leg_ages) > max_spread_seconds:
                        continue  # ponytail: no search for a closer-in-time leg combination
                    out.append(dict(event=ev["id"], game=f'{ev["away_team"]} @ {ev["home_team"]}', market=market,
                                    point=pt, description=desc,
                                    legs=[dict(outcome=k[0], point=k[1], book=b, price=p, stake=s, age_seconds=ages[(b, market)])
                                                    for (k, (b, p)), s in zip(best.items(), result["stakes"])],
                                    margin_pct=result["margin_pct"], profit=result["profit"],
                                    oldest_age_seconds=max(leg_ages), quote_spread_seconds=max(leg_ages) - min(leg_ages),
                                    indicative=True, caveats=list(ARB_CAVEATS)))
    return sorted(out, key=lambda a: -a["margin_pct"])


def find_ev(events, sharp="pinnacle", min_ev=0.0):
    """+EV: compare each soft book's price to the devigged sharp book price on the same outcome."""
    out = []
    for ev in events:
        for market in {m["key"] for b in ev.get("bookmakers", []) for m in b.get("markets", [])
                       if not m["key"].endswith("_lay")}:
            for (pt, desc), outcomes in _two_sided(ev, market).items():
                keys = [k for k, v in outcomes.items() if sharp in v]
                if market == "h2h" and ev.get("sport_key", "").startswith("soccer_"):
                    expected = _h2h_expected(ev)
                    if expected is None or pt is not None or desc is not None or {k[0] for k in keys} != expected or len(keys) != len(expected):
                        continue
                    complete_books = set.intersection(*(set(outcomes[k]) for k in keys))
                    outcomes = {k: {book: price for book, price in prices.items() if book in complete_books}
                                for k, prices in outcomes.items()}
                if len(keys) != len(outcomes) or len(outcomes) < 2:
                    continue
                fair = dict(zip(keys, devig_power([outcomes[k][sharp] for k in keys])))
                for k, prices in outcomes.items():
                    for book, price in prices.items():
                        if book == sharp:
                            continue
                        e = ev_pct(price, fair[k])
                        if e >= min_ev:
                            out.append(dict(event=ev["id"], game=f'{ev["away_team"]} @ {ev["home_team"]}',
                                            market=market, description=desc, outcome=k[0], point=k[1],
                                            book=book, price=price,
                                            fair_prob=fair[k], ev_pct=e))
    return sorted(out, key=lambda r: -r["ev_pct"])


def fetch_odds(*, sport="americanfootball_nfl", markets=("h2h", "spreads", "totals"),
               regions=("us", "eu"), api_key=None):
    key = api_key or os.environ.get("ODDS_API_KEY")
    if not key:
        raise ValueError("Set ODDS_API_KEY (free key from https://the-odds-api.com)")
    query = urlencode(dict(apiKey=key, regions=",".join(regions), markets=",".join(markets),
                           oddsFormat="decimal", dateFormat="iso"))
    data, headers = get_json(f"{ODDS_API}/sports/{sport}/odds?{query}", service="Odds API")
    return data, headers.get("x-requests-remaining")


ODDS_FORMATS = ("american", "decimal", "fractional")


def odds_to_american(raw, odds_format="american"):
    """One odds entry in the given format -> American odds (float). Decimal and fractional must be valid prices."""
    import re
    from fractions import Fraction
    from math import isfinite
    if odds_format == "american":
        return float(raw)
    s = str(raw).strip().lower()
    if odds_format == "fractional":
        if s in ("evs", "evens", "even"):
            d = 2.0
        else:
            m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)", s)
            if not m or Fraction(m.group(2)) == 0:
                raise ValueError("Fractional odds look like 5/2")
            frac = Fraction(m.group(1)) / Fraction(m.group(2))
            if frac <= 0:
                raise ValueError("Fractional odds must be positive, like 5/2")
            d = 1 + float(frac)
    else:
        d = float(s)
    if not isfinite(d) or d <= 1:
        raise ValueError("Decimal odds must be > 1")
    return to_american(d)


def format_odds(decimal, odds_format):
    """Decimal price -> odds in the chosen format (fractional is reduced, as on OddsJam)."""
    from fractions import Fraction
    if odds_format == "decimal":
        return decimal
    if odds_format == "fractional":
        frac = Fraction(decimal - 1).limit_denominator(1000)
        return f"{frac.numerator}/{frac.denominator}"
    return to_american(decimal)


def convert_output(name, out, odds_format):
    """Re-express American odds in a calculator result (`*american` keys and '(+138)' text) in `odds_format`."""
    import re
    if odds_format == "american" or name in ("odds", "market"):
        return out

    def text(m):
        shown = format_odds(to_decimal(m.group(1)), odds_format)
        return f"({shown:.2f})" if odds_format == "decimal" else f"({shown})"

    res = {}
    for k, v in out.items():
        if k.endswith("american") and isinstance(v, (int, float)):
            k = k[:-len("american")] + odds_format
            v = format_odds(to_decimal(v), odds_format)
        elif isinstance(v, str):
            v = re.sub(r"\(([+-]\d+)\)", text, v)
        res.setdefault(k, v)
    return res


def parse_field(kind, raw, odds_format="american", odds=False):
    """Form field -> value. num/odds: float; list: floats; opt: float or None.

    With odds=True, entries are read in `odds_format` and returned as American odds.
    """
    from math import isfinite

    def number(x):
        if odds and odds_format != "american":
            x = odds_to_american(x, odds_format)
        v = float(x)
        if not isfinite(v):
            raise ValueError("Enter a finite number")
        return v

    if kind == "list":
        values = [number(x) for x in str(raw).replace("\n", ",").split(",") if x.strip()]
        if len(values) > MAX_LIST:
            raise ValueError(f"At most {MAX_LIST} values")
        return values
    if kind == "text":
        return str(raw)
    if kind == "opt":
        return None if str(raw).strip() == "" else number(raw)
    return number(raw)


def _d(american):
    return to_decimal(american)


# (calculator, field key) pairs holding odds, read in the chosen odds format; the 4-tuple fields stay unchanged.
ODDS_FIELDS = {("parlay", "odds"), ("hedge", "odds_a"), ("hedge", "odds_b"), ("ev", "odds"), ("kelly", "odds"),
               ("novig", "a"), ("novig", "b"), ("bonus", "free"), ("bonus", "hedge"), ("roundrobin", "odds"),
               ("halfpoint", "fave"), ("halfpoint", "dog"), ("hold", "a"), ("hold", "b"), ("implied", "odds")}

# name -> title, fields (key, label, kind, default), run(values) -> dict. Defaults mirror OddsJam's examples.
CALCULATORS = {
    "parlay": dict(title="Parlay", fields=[("stake", "Stake", "num", "10"),
                                           ("odds", "Odds (American, comma-separated)", "list", "+150, -110, +200"),
                                           ("boost", "Profit boost % (optional)", "opt", "")],
                   run=lambda v: parlay(v["stake"], [_d(x) for x in v["odds"]], v["boost"])),
    "hedge": dict(title="Hedge / Arbitrage", fields=[("odds_a", "Bet 1 odds", "num", "+200"),
                                                    ("odds_b", "Bet 2 odds", "num", "-110"),
                                                    ("stake_a", "Bet 1 stake (set one)", "opt", "100"),
                                                    ("stake_b", "Bet 2 stake (set one)", "opt", "")],
                  run=lambda v: hedge_pair(_d(v["odds_a"]), _d(v["odds_b"]), v["stake_a"], v["stake_b"])),
    "ev": dict(title="Expected value", fields=[("wager", "Wager", "num", "50"), ("odds", "Odds", "num", "-110"),
                                              ("win", "Win probability %", "num", "55")],
               run=lambda v: dict(expected_value=expected_value(v["wager"], _d(v["odds"]), v["win"]))),
    "kelly": dict(title="Kelly criterion", fields=[("multiplier", "Kelly multiplier", "num", "0.25"),
                                                  ("odds", "Odds", "num", "+150"), ("win", "Win %", "num", "50"),
                                                  ("bankroll", "Bankroll", "num", "5000")],
                  run=lambda v: kelly(v["multiplier"], _d(v["odds"]), v["win"], v["bankroll"])),
    "novig": dict(title="No-vig fair odds", fields=[("a", "Side 1 odds", "num", "-150"),
                                                   ("b", "Side 2 odds", "num", "+130")],
                  run=lambda v: {f"side_{i + 1}": f"{s['prob_pct']:.2f}% ({s['american']:+d})"
                                 for i, s in enumerate(no_vig([_d(v["a"]), _d(v["b"])]))}),
    "bonus": dict(title="Bonus bet conversion", fields=[("amount", "Free play amount", "num", "100"),
                                                       ("free", "Free play odds", "num", "+200"),
                                                       ("hedge", "Hedge odds", "num", "-220")],
                  run=lambda v: bonus_conversion(v["amount"], _d(v["free"]), _d(v["hedge"]))),
    "roundrobin": dict(title="Round robin",
                       fields=[("stake", "Stake per parlay", "num", "1"),
                               ("odds", "Game odds (American, comma-separated)", "list", "-110, -110, -110, -110, -110"),
                               ("size", "Parlay size", "num", "4"),
                               ("at_most", "At most (1 = sizes 2..N, 0 = exactly)", "num", "0"),
                               ("results", "Simulated results W/L/P (optional)", "text", "")],
                       run=lambda v: round_robin(v["stake"], [_d(x) for x in v["odds"]], int(v["size"]),
                                                 bool(v["at_most"]), v["results"].replace(",", " ").upper().split() or None)),
    "halfpoint": dict(title="Half point (approx.)",
                      fields=[("league", "League (NFL/NCAAF/NBA/NCAAB)", "text", "NBA"),
                              ("spread", "Favorite spread", "num", "1"),
                              ("fave", "Fave price", "num", "-115"), ("dog", "Dog price", "num", "-105")],
                      run=lambda v: {k: f"line {r['line']:+g}: {r['fair_prob_pct']:.2f}% ({r['fair_american']:+.0f})"
                                     for k, r in half_point(v["league"], v["spread"], _d(v["fave"]),
                                                            _d(v["dog"])).items()}),
    "spreadml": dict(title="Spread to moneyline (approx.)",
                     fields=[("league", "League (NFL/NCAAF/NBA/NCAAB)", "text", "NFL"),
                             ("spread", "Favorite spread", "num", "3")],
                     run=lambda v: spread_to_moneyline(v["league"], v["spread"])),
    "odds": dict(title="Odds converter",
                 fields=[("american", "American", "opt", "+150"), ("decimal", "Decimal", "opt", ""),
                         ("prob", "Probability %", "opt", "")],
                 run=lambda v: odds_convert(v["american"], v["decimal"], v["prob"])),
    "hold": dict(title="Hold / vig", fields=[("a", "Bet 1 odds", "num", "-110"), ("b", "Bet 2 odds", "num", "-110")],
                 run=lambda v: dict(hold_pct=hold([_d(v["a"]), _d(v["b"])]))),
    "poisson": dict(title="Poisson", fields=[("mean", "Expected average", "num", "2.5"), ("k", "Proposition", "num", "3")],
                    run=lambda v: poisson(v["mean"], v["k"])),
    "implied": dict(title="Implied probability", fields=[("odds", "Odds", "num", "-200")],
                    run=lambda v: dict(probability_pct=implied_probability(_d(v["odds"])),
                                       decimal=_d(v["odds"]))),
    "market": dict(title="Prediction market converter", fields=[("cents", "Price (cents)", "num", "65")],
                   run=lambda v: prediction_market(v["cents"])),
}
