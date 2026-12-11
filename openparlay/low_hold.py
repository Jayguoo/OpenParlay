from datetime import timedelta

from .domain import number, timestamp
from .market import MarketQuote
from .providers import MLB_MARKETS


def scan_low_hold(quotes, *, as_of, max_age_minutes=15, max_hold=0.05):
    """Rank indicative, same-book two-sided holds for known integer MLB props."""
    cutoff = timestamp(as_of)
    age, limit = number(max_age_minutes), number(max_hold)
    if age < 0 or limit < 0:
        raise ValueError("max_age_minutes and max_hold must be nonnegative")
    latest, seen = {}, {}
    for quote in quotes:
        if not isinstance(quote, MarketQuote):
            raise ValueError("quotes must contain MarketQuote objects")
        key = (quote.player_id, quote.league, quote.game_id, quote.market, quote.line, quote.book)
        stamp_key = (*key, quote.observed_at)
        if stamp_key in seen and seen[stamp_key] != quote:
            raise ValueError("Conflicting quote at the same timestamp")
        seen[stamp_key] = quote
        if not cutoff - timedelta(minutes=age) <= quote.observed_at <= cutoff:
            continue
        if key not in latest or latest[key].observed_at < quote.observed_at:
            latest[key] = quote
    results = []
    for quote in latest.values():
        if (quote.league != "MLB" or quote.market not in MLB_MARKETS or quote.line < 0
                or quote.line % 1 != 0.5):
            continue
        hold = 1 / quote.over_decimal + 1 / quote.under_decimal - 1
        if hold <= limit:
            results.append(dict(hold=hold, quote=quote.to_dict(),
                                limitations="Indicative only: quotes may be stale or unavailable; "
                                "settlement, void rules, limits and fees are not verified. "
                                "Not a guaranteed profit or an executable price."))
    return sorted(results, key=lambda row: (row["hold"], row["quote"]["book"],
                                            row["quote"]["player_id"], row["quote"]["market"],
                                            row["quote"]["line"]))
