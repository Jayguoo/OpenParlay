from dataclasses import asdict, dataclass, replace
from datetime import timedelta

from .domain import LEAGUES, Prop, number, required_text, timestamp

# Relative trust in each book's price. A judgment call, not a fitted value; unlisted books count as 1.
BOOK_WEIGHTS = {"pinnacle": 3.0, "circasports": 3.0, "betonlineag": 2.0, "kalshi": 2.0}
# A leg is confirmed when this many books price its exact line within this many probability points.
DEFAULT_MIN_BOOKS, DEFAULT_MAX_BOOK_SPREAD = 3, .04


def book_agreement(market, *, min_books, max_spread):
    """Return why the books fail to confirm a price, or None when they agree."""
    if len(market.get("book_prices") or market["books"]) < min_books:
        return "too_few_books"
    if market["book_spread"] > max_spread:
        return "books_disagree"
    return None


@dataclass(frozen=True)
class MarketQuote:
    player_id: str
    league: str
    game_id: str
    market: str
    line: float
    book: str
    observed_at: object
    over_decimal: float
    under_decimal: float
    spread: float | None = None
    depth: float | None = None

    def __post_init__(self):
        for field in ("player_id", "league", "game_id", "market", "book"):
            object.__setattr__(self, field, required_text(getattr(self, field), field))
        if self.league not in LEAGUES:
            raise ValueError("Unsupported market league")
        for field in ("line", "over_decimal", "under_decimal"):
            object.__setattr__(self, field, number(getattr(self, field)))
        if min(self.over_decimal, self.under_decimal) <= 1:
            raise ValueError("Decimal odds must be greater than one")
        for field in ("spread", "depth"):
            if getattr(self, field) is not None:
                object.__setattr__(self, field, number(getattr(self, field)))
        object.__setattr__(self, "observed_at", timestamp(self.observed_at))

    @property
    def p_more(self):
        over, under = 1/self.over_decimal, 1/self.under_decimal
        return over/(over+under)

    def to_dict(self):
        # Omit unset optional fields so a re-imported snapshot still matches its saved payload.
        data = {key: value for key, value in asdict(self).items()
                if value is not None or key not in ("spread", "depth")}
        return {**data, "observed_at": self.observed_at.isoformat()}


def parse_quotes(rows):
    if not isinstance(rows, list):
        raise ValueError("Market quotes must be a JSON array")
    quotes, seen = [], {}
    for index, row in enumerate(rows):
        try:
            q = MarketQuote(**row)
            key = (q.player_id, q.league, q.game_id, q.market, q.line, q.book, q.observed_at)
            if key in seen:
                if seen[key] != q:
                    raise ValueError("Conflicting quote at the same timestamp")
                continue
            seen[key] = q
            quotes.append(q)
        except (TypeError, ValueError) as error:
            raise ValueError(f"Market quote {index+1}: {error}") from error
    return quotes


def consensus(prop, quotes, *, as_of, max_age_minutes=15, books=None):
    cutoff = timestamp(as_of)
    latest = {}
    for q in quotes:
        if (q.player_id, q.league, q.game_id, q.market, q.line) != (
                prop.player_id, prop.league, prop.game_id, prop.market, prop.line):
            continue
        if books is not None and q.book not in books:
            continue
        if not cutoff-timedelta(minutes=max_age_minutes) <= q.observed_at <= cutoff or q.observed_at >= prop.start_time:
            continue
        if q.book not in latest or latest[q.book].observed_at < q.observed_at:
            latest[q.book] = q
    if not latest:
        return None
    weights = {book: BOOK_WEIGHTS.get(book, 1.0) for book in latest}
    prices = [q.p_more for q in latest.values()]
    depths = [q.depth for q in latest.values() if q.depth is not None]
    return dict(p_more=sum(weights[book]*q.p_more for book, q in latest.items())/sum(weights.values()),
                books=sorted(latest), quotes=[latest[book].to_dict() for book in sorted(latest)],
                book_prices={book: latest[book].p_more for book in sorted(latest)},
                book_spread=max(prices)-min(prices), bid_ask=max(q.spread or 0 for q in latest.values()),
                depth=min(depths) if depths else None,
                method="Sharpness-weighted mean of each book's latest margin-removed two-sided quote; conditional on no tie")


def market_outcomes(prop, quotes, *, as_of, max_age_minutes=15, books=None):
    """Return (p_more, p_less, p_push, market) from quotes at the line, or from the
    adjacent half-point rungs when the line is a whole number; None if unavailable."""
    if prop.line % 1:
        market = consensus(prop, quotes, as_of=as_of, max_age_minutes=max_age_minutes, books=books)
        return market and (market["p_more"], 1-market["p_more"], 0.0, dict(market, p_push=0.0))
    below, above = (consensus(replace(prop, line=prop.line+offset), quotes, as_of=as_of,
                              max_age_minutes=max_age_minutes, books=books) for offset in (-.5, .5))
    if not below or not above or above["p_more"] > below["p_more"] or below["p_more"] - above["p_more"] >= 1:
        return None
    p_more, p_less, p_push = above["p_more"], 1-below["p_more"], below["p_more"]-above["p_more"]
    # Only a book quoting both rungs gives a price at this line; each is conditional on no push.
    book_prices = {}
    for book in sorted(set(below["book_prices"]) & set(above["book_prices"])):
        over, under = above["book_prices"][book], 1-below["book_prices"][book]
        if over+under > 0:
            book_prices[book] = over/(over+under)
    # p_more is conditional on no push everywhere a market dict is read, matching exact-line quotes.
    market = dict(p_more=p_more/(p_more+p_less), p_push=p_push,
                  books=sorted(set(below["books"]) | set(above["books"])),
                  quotes=below["quotes"] + above["quotes"],
                  book_prices=book_prices,
                  book_spread=(max(book_prices.values())-min(book_prices.values()) if len(book_prices) > 1
                               else max(below["book_spread"], above["book_spread"])),
                  bid_ask=max(below["bid_ask"], above["bid_ask"]),
                  depth=min((r["depth"] for r in (below, above) if r["depth"] is not None), default=None),
                  method=f"Whole-number line from the {prop.line-.5:g} and {prop.line+.5:g} rungs: push is the probability between them; p_more is conditional on no push")
    return p_more, p_less, p_push, market


def compare_market(prediction, quotes, *, as_of, max_age_minutes=15):
    outcomes = market_outcomes(prediction.prop, quotes, as_of=as_of, max_age_minutes=max_age_minutes)
    if outcomes is None:
        return replace(prediction, market_comparison=None, selected_side=None)
    market = outcomes[3]
    model_more = prediction.p_more/(1-prediction.p_push)
    side = "more" if model_more >= market["p_more"] else "less"
    market_side = market["p_more"] if side == "more" else 1-market["p_more"]
    model_side = model_more if side == "more" else 1-model_more
    market.update(side=side, probability=market_side, edge=model_side-market_side)
    return replace(prediction, selected_side=side, market_comparison=market)


def closing_value(prediction, quotes, *, as_of, max_age_minutes=60):
    prop = Prop(**prediction["prop"])
    entry = prediction.get("market_comparison")
    if not entry or timestamp(as_of) < prop.start_time:
        return None
    outcomes = market_outcomes(prop, quotes, as_of=prop.start_time, max_age_minutes=max_age_minutes,
                               books=set(entry["books"]))
    closing = outcomes and outcomes[3]
    if not closing or closing["books"] != entry["books"]:
        return None
    entry_times = {q["book"]: timestamp(q["observed_at"]) for q in entry["quotes"]}
    if any(timestamp(q["observed_at"]) <= entry_times[q["book"]] for q in closing["quotes"]):
        return None
    closing_probability = closing["p_more"] if prediction["side"] == "more" else 1-closing["p_more"]
    return dict(probability_clv=closing_probability-entry["probability"],
                entry_probability=entry["probability"], closing_probability=closing_probability,
                books=closing["books"], line=prop.line,
                definition="Change in margin-removed probability for the saved side at the same line and same books; positive means favorable movement")
