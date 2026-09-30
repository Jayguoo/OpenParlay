from dataclasses import asdict, dataclass, replace
from datetime import timedelta

from .domain import LEAGUES, Prop, number, required_text, timestamp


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

    def __post_init__(self):
        for field in ("player_id", "league", "game_id", "market", "book"):
            object.__setattr__(self, field, required_text(getattr(self, field), field))
        if self.league not in LEAGUES:
            raise ValueError("Unsupported market league")
        for field in ("line", "over_decimal", "under_decimal"):
            object.__setattr__(self, field, number(getattr(self, field)))
        if min(self.over_decimal, self.under_decimal) <= 1:
            raise ValueError("Decimal odds must be greater than one")
        object.__setattr__(self, "observed_at", timestamp(self.observed_at))

    @property
    def p_more(self):
        over, under = 1/self.over_decimal, 1/self.under_decimal
        return over/(over+under)

    def to_dict(self):
        return {**asdict(self), "observed_at": self.observed_at.isoformat()}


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
    return dict(p_more=sum(q.p_more for q in latest.values())/len(latest),
                books=sorted(latest), quotes=[latest[book].to_dict() for book in sorted(latest)],
                method="Equal-weight mean of each book's latest margin-removed two-sided quote; conditional on no tie")


def compare_market(prediction, quotes, *, as_of, max_age_minutes=15):
    market = consensus(prediction.prop, quotes, as_of=as_of, max_age_minutes=max_age_minutes)
    if market is None:
        return replace(prediction, market_comparison=None, selected_side=None)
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
    closing = consensus(prop, quotes, as_of=prop.start_time, max_age_minutes=max_age_minutes,
                        books=set(entry["books"]))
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
