import csv
import json
import os
import re
import unicodedata
from collections import Counter, defaultdict
from datetime import date, datetime, time, timedelta, timezone
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

from .domain import History, LEAGUES, Prop, number, required_text, timestamp


def read_json(path):
    with open(path, encoding="utf-8-sig") as stream:
        return json.load(stream)


def normalize_props(rows, *, source="normalized"):
    if not isinstance(rows, list):
        raise ValueError("Props must be a JSON array")
    if source not in {"normalized", "apify"}:
        raise ValueError("Source must be normalized or apify")
    props = {}
    for index, row in enumerate(rows):
        try:
            if not isinstance(row, dict):
                raise ValueError("Expected an object")
            if source == "apify":
                league = required_text(row.get("league"), "league").upper()
                if league not in LEAGUES:
                    continue
                if type(row.get("isCombo", False)) is not bool:
                    raise ValueError("isCombo must be a boolean")
                if row.get("isCombo", False):
                    continue
                if type(row.get("isLive", False)) is not bool:
                    raise ValueError("isLive must be a boolean")
                projection_id = row.get("projectionId")
                if not isinstance(projection_id, (str, int)) or isinstance(projection_id, bool):
                    raise ValueError("projectionId must be a nonempty ID")
                name = required_text(row.get("playerName"), "playerName")
                start = timestamp(row.get("startTime"))
                game = row.get("gameId")
                if not game:
                    matchup = required_text(row.get("opponent"), "opponent (required without gameId)")
                    game = f"{league}:{start.isoformat()}:{matchup}"
                data = dict(prop_id=str(projection_id),
                            player_id="name:" + " ".join(name.casefold().split()),
                            player_name=name, league=league, team=row["playerTeam"],
                            game_id=str(game), market=row["statType"], line=row["lineScore"],
                            start_time=start, observed_at=timestamp(row.get("scrapedAt")),
                            odds_type=row["oddsType"],
                            status="in_progress" if row.get("isLive", False) else row["status"],
                            is_promo=row["isPromo"])
                if row.get("flashSaleLineScore") is not None or row.get("adjustedOdds"):
                    data["is_promo"] = True
            else:
                data = {field: row[field] for field in Prop.__dataclass_fields__}
            prop = Prop(**data)
            if prop.prop_id in props and props[prop.prop_id] != prop:
                raise ValueError(f"Conflicting rows for prop {prop.prop_id}; use a single fresh snapshot")
            props[prop.prop_id] = prop
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Prop row {index + 1}: {error}") from error
    return list(props.values())


def read_history(path):
    rows, seen = [], set()
    with open(path, newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        fields = set(History.__dataclass_fields__) - {"available_at", "team"}
        if not fields.issubset(reader.fieldnames or []):
            raise ValueError("History CSV requires: " + ",".join(sorted(fields)))
        for index, data in enumerate(reader, 2):
            try:
                row = History(**{field: data[field] for field in fields},
                              available_at=data.get("available_at") or None, team=data.get("team") or None)
                key = (row.player_id, row.league, row.market, row.game_id)
                if key in seen:
                    raise ValueError("Duplicate player/league/market/game")
                seen.add(key)
                rows.append(row)
            except (TypeError, ValueError) as error:
                raise ValueError(f"History row {index}: {error}") from error
    return rows


def fetch_apify(dataset_id, *, page_size=1000):
    if not re.fullmatch(r"[A-Za-z0-9_~.-]+", dataset_id):
        raise ValueError("Invalid Apify dataset ID")
    if not 1 <= page_size <= 10000:
        raise ValueError("Invalid page size")
    headers = {"Accept": "application/json"}
    token = os.environ.get("APIFY_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    rows, offset = [], 0
    while True:
        query = urlencode(dict(format="json", clean="true", offset=offset, limit=page_size))
        request = Request(f"https://api.apify.com/v2/datasets/{quote(dataset_id, safe='')}/items?{query}",
                          headers=headers)
        try:
            with urlopen(request, timeout=30) as response:
                page = json.load(response)
                total_header = response.headers.get("X-Apify-Pagination-Total")
        except HTTPError as error:
            raise ValueError(f"Apify returned HTTP {error.code}; check dataset access and APIFY_TOKEN") from None
        except (URLError, TimeoutError, OSError):
            raise ValueError("Apify request failed; check connectivity and retry") from None
        if not isinstance(page, list):
            raise ValueError("Apify returned an unexpected response; expected a JSON array")
        rows.extend(page)
        offset += len(page)
        if total_header is not None:
            total = int(total_header)
            if offset >= total:
                break
            if not page:
                raise ValueError("Apify pagination ended before all items were returned")
        elif len(page) < page_size:
            break
        if offset > 100000:
            raise ValueError("Dataset exceeds 100,000 rows; use a single board snapshot")
    return rows


ODDS_API = "https://api.the-odds-api.com/v4"
MLB_API = "https://statsapi.mlb.com/api/v1"
ODDS_API_SPORTS = {"MLB": "baseball_mlb"}
KALSHI = "https://api.elections.kalshi.com/trade-api/v2"
KALSHI_SERIES = {"KXMLBKS": "pitcher_strikeouts", "KXMLBHA": "pitcher_hits_allowed", "KXMLBWA": "pitcher_walks",
                 "KXMLBERA": "pitcher_earned_runs", "KXMLBHIT": "batter_hits", "KXMLBTB": "batter_total_bases",
                 "KXMLBRBI": "batter_rbis", "KXMLBHR": "batter_home_runs"}
# Odds API market key -> (MLB Stats API group, stat field, starts only)
MLB_MARKETS = {
    "pitcher_strikeouts": ("pitching", "strikeOuts", True),
    "pitcher_hits_allowed": ("pitching", "hits", True),
    "pitcher_walks": ("pitching", "baseOnBalls", True),
    "pitcher_earned_runs": ("pitching", "earnedRuns", True),
    "batter_hits": ("hitting", "hits", False),
    "batter_total_bases": ("hitting", "totalBases", False),
    "batter_rbis": ("hitting", "rbi", False),
    "batter_runs_scored": ("hitting", "runs", False),
    "batter_home_runs": ("hitting", "homeRuns", False),
    "batter_strikeouts": ("hitting", "strikeOuts", False),
    "batter_walks": ("hitting", "baseOnBalls", False),
}
SUFFIXES = {"jr", "sr", "ii", "iii", "iv"}


def get_json(url, *, service):
    try:
        with urlopen(Request(url, headers={"Accept": "application/json"}), timeout=30) as response:
            return json.load(response), response.headers
    except HTTPError as error:
        raise ValueError(f"{service} returned HTTP {error.code}") from None
    except (URLError, TimeoutError, OSError):
        raise ValueError(f"{service} request failed; check connectivity and retry") from None


def name_key(name):
    folded = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    words = re.sub(r"[.'’]", "", folded).casefold().replace("-", " ").split()
    return " ".join(word for word in words if word not in SUFFIXES)


def match_team(name, teams):
    found = [t for t in teams if name == t["name"] or name.endswith(" " + t["name"])]
    if len(found) != 1:
        raise ValueError(f"Cannot match team {name!r} to one MLB team")
    return found[0]


def mlb_roster(team_id):
    data, _ = get_json(f"{MLB_API}/teams/{team_id}/roster?rosterType=active", service="MLB Stats API")
    return {name_key(row["person"]["fullName"]): row["person"]["id"] for row in data["roster"]}


def mlb_slate(now, days=3):
    teams, _ = get_json(f"{MLB_API}/teams?{urlencode(dict(sportId=1, season=now.year))}", service="MLB Stats API")
    teams = {t["id"]: t for t in teams["teams"]}
    query = urlencode(dict(sportId=1, startDate=(now - timedelta(days=1)).date().isoformat(),
                           endDate=(now + timedelta(days=days)).date().isoformat()))
    schedule, _ = get_json(f"{MLB_API}/schedule?{query}", service="MLB Stats API")
    rosters, games = {}, []
    for game in (g for day in schedule["dates"] for g in day["games"]):
        start = timestamp(game["gameDate"])
        if start <= now:
            continue
        sides = {}
        for side in ("home", "away"):
            team = teams[game["teams"][side]["team"]["id"]]
            if team["id"] not in rosters:
                rosters[team["id"]] = mlb_roster(team["id"])
            sides[team["id"]] = (team["abbreviation"], rosters[team["id"]])
        games.append(dict(game_id=f"mlb:{game['gamePk']}", date=date.fromisoformat(game["officialDate"]),
                          start=start, teams=sides))
    return list(teams.values()), games


def find_player(name, game):
    matches = [(abbr, roster[name_key(name)]) for abbr, roster in game["teams"].values()
               if name_key(name) in roster]
    return matches[0] if len(matches) == 1 else None


def fetch_odds_api(*, league="MLB", markets=("pitcher_strikeouts",), books=("prizepicks",), now=None, api_key=None):
    if league not in ODDS_API_SPORTS:
        raise ValueError("Odds API import currently supports MLB only")
    if not markets or any(m not in MLB_MARKETS for m in markets):
        raise ValueError("Supported markets: " + ",".join(sorted(MLB_MARKETS)))
    if "prizepicks" not in books:
        raise ValueError("Bookmakers must include prizepicks")
    key = api_key or os.environ.get("ODDS_API_KEY")
    if not key:
        raise ValueError("Set ODDS_API_KEY (free key from https://the-odds-api.com)")
    now = timestamp(now or datetime.now(timezone.utc))
    sport = ODDS_API_SPORTS[league]
    events, _ = get_json(f"{ODDS_API}/sports/{sport}/events?{urlencode(dict(apiKey=key))}", service="Odds API")
    teams, slate = mlb_slate(now)
    props, quotes, skipped, remaining = [], [], Counter(), None
    for event in events:
        start = timestamp(event["commence_time"])
        if start <= now:
            skipped["game_started"] += 1
            continue
        ids = {match_team(event[side], teams)["id"] for side in ("home_team", "away_team")}
        found = [g for g in slate
                 if set(g["teams"]) == ids and abs((g["start"] - start).total_seconds()) <= 3 * 3600]
        if len(found) != 1:
            skipped["unmatched_game"] += 1
            continue
        game = found[0]
        query = urlencode(dict(apiKey=key, bookmakers=",".join(books), markets=",".join(markets),
                               oddsFormat="decimal", dateFormat="iso"))
        data, headers = get_json(f"{ODDS_API}/sports/{sport}/events/{quote(event['id'], safe='')}/odds?{query}",
                                 service="Odds API")
        remaining = headers.get("x-requests-remaining", remaining)
        for book in data.get("bookmakers", []):
            for market in book.get("markets", []):
                observed = timestamp(market["last_update"])
                sides = defaultdict(dict)
                for outcome in market["outcomes"]:
                    if outcome.get("point") is not None and outcome["name"] in {"Over", "Under"}:
                        sides[(outcome["description"], outcome["point"])][outcome["name"]] = outcome["price"]
                for (player, line), prices in sides.items():
                    match = find_player(player, game)
                    if not match:
                        skipped["unmatched_player"] += 1
                        continue
                    team, person = match
                    if book["key"] == "prizepicks":
                        props.append(Prop(f"oddsapi:{game['game_id']}:{market['key']}:{person}:{line}",
                                          f"mlb:{person}", player, league, team, game["game_id"], market["key"],
                                          line, game["start"], observed))
                    elif {"Over", "Under"} <= set(prices):
                        quotes.append(dict(player_id=f"mlb:{person}", league=league, game_id=game["game_id"],
                                           market=market["key"], line=line, book=book["key"],
                                           observed_at=observed.isoformat(),
                                           over_decimal=prices["Over"], under_decimal=prices["Under"]))
    return props, quotes, dict(skipped), remaining


def fetch_kalshi(*, markets=("pitcher_strikeouts",), max_spread=.05, now=None):
    if not markets or any(m not in KALSHI_SERIES.values() for m in markets):
        raise ValueError("Kalshi markets: " + ",".join(sorted(KALSHI_SERIES.values())))
    if not 0 < max_spread < 1:
        raise ValueError("max_spread must be between zero and one")
    now = timestamp(now or datetime.now(timezone.utc))
    _, slate = mlb_slate(now)
    quotes, skipped = [], Counter()
    for series, market_key in KALSHI_SERIES.items():
        if market_key not in markets:
            continue
        cursor = ""
        while True:
            query = urlencode(dict(series_ticker=series, status="open", limit=1000, cursor=cursor))
            data, _ = get_json(f"{KALSHI}/markets?{query}", service="Kalshi")
            for m in data["markets"]:
                ticker_date = re.search(r"-(\d{2})([A-Z]{3})(\d{2})", m["event_ticker"])
                if m.get("strike_type") != "greater" or m.get("floor_strike") is None \
                        or ":" not in m["title"] or not ticker_date:
                    skipped["unsupported_market"] += 1
                    continue
                bid, ask = number(m["yes_bid_dollars"]), number(m["yes_ask_dollars"])
                if not 0 < bid <= ask < 1 or ask - bid > max_spread \
                        or number(m.get("yes_bid_size_fp") or 0) < 1 or number(m.get("yes_ask_size_fp") or 0) < 1:
                    skipped["thin_or_wide_market"] += 1
                    continue
                day = datetime.strptime("".join(ticker_date.groups()), "%y%b%d").date()
                player = m["title"].rsplit(":", 1)[0].strip()
                found = [(g, match) for g in slate if g["date"] == day and (match := find_player(player, g))]
                if len(found) != 1:
                    skipped["unmatched_player_or_game"] += 1
                    continue
                game, (_, person) = found[0]
                # Bid/ask come from the live order book, so they are current as of this request.
                # Price both sides at the mid so the margin-removed probability is exactly the mid.
                mid = (bid + ask) / 2
                quotes.append(dict(player_id=f"mlb:{person}", league="MLB", game_id=game["game_id"],
                                   market=market_key, line=m["floor_strike"], book="kalshi",
                                   observed_at=now.isoformat(), over_decimal=1 / mid, under_decimal=1 / (1 - mid),
                                   spread=ask - bid,
                                   depth=min(number(m["yes_bid_size_fp"]), number(m["yes_ask_size_fp"]))))
            cursor = data.get("cursor") or ""
            if not cursor:
                break
    return quotes, dict(skipped)


def fetch_mlb_history(props, *, seasons, now=None):
    now = timestamp(now or datetime.now(timezone.utc))
    wanted = defaultdict(set)
    for p in props:
        if p.league != "MLB" or p.market not in MLB_MARKETS or not p.player_id.startswith("mlb:"):
            raise ValueError(f"Prop {p.prop_id}: history needs an MLB player_id (mlb:ID) and a supported market")
        wanted[p.player_id].add(p.market)
    rows = []
    for player_id, markets in sorted(wanted.items()):
        person = player_id.removeprefix("mlb:")
        for group in sorted({MLB_MARKETS[m][0] for m in markets}):
            for season in seasons:
                for game_type in ("R", "P"):
                    query = urlencode(dict(stats="gameLog", group=group, season=season, gameType=game_type))
                    data, _ = get_json(f"{MLB_API}/people/{quote(person, safe='')}/stats?{query}",
                                       service="MLB Stats API")
                    for split in (s for block in data["stats"] for s in block["splits"]):
                        # Game logs give only the local date; treat each game as final at 10:00 UTC the next day.
                        completed = datetime.combine(date.fromisoformat(split["date"]) + timedelta(days=1),
                                                     time(10), timezone.utc)
                        if completed > now:
                            continue
                        for market in sorted(markets):
                            market_group, field, starts_only = MLB_MARKETS[market]
                            if market_group == group and (not starts_only or split["stat"].get("gamesStarted")):
                                team = split.get("team", {}).get("id")
                                rows.append(History(player_id, "MLB", market, str(split["game"]["gamePk"]),
                                                    completed, split["stat"][field],
                                                    team=str(team) if team else None))
    return rows


def write_history(rows, stream):
    writer = csv.writer(stream)
    writer.writerow(["player_id", "league", "market", "game_id", "completed_at", "value", "team"])
    writer.writerows((r.player_id, r.league, r.market, r.game_id, r.completed_at.isoformat(), r.value, r.team or "")
                     for r in rows)


def mlb_games(game_pks):
    """Schedule entries with probable pitchers, lineups, weather, and umpires, keyed by gamePk."""
    if not game_pks:
        return {}
    query = urlencode(dict(sportId=1, gamePks=",".join(sorted(game_pks)),
                           hydrate="probablePitcher,lineups,weather,officials"))
    data, _ = get_json(f"{MLB_API}/schedule?{query}", service="MLB Stats API")
    return {str(game["gamePk"]): game for day in data["dates"] for game in day["games"]}


def is_mlb_prop(prop):
    return (prop.league == "MLB" and prop.game_id.startswith("mlb:") and prop.player_id.startswith("mlb:")
            and prop.market in MLB_MARKETS)


def called_off(game):
    return game["status"]["detailedState"].startswith(("Postponed", "Cancelled"))


def weather_flags(weather):
    flags = []
    speed = re.match(r"(\d+) mph, (.+)", weather.get("wind", ""))
    if speed and int(speed.group(1)) >= 15:
        direction = speed.group(2).casefold()
        if direction.startswith("out"):
            flags.append("strong_wind_out")
        elif direction.startswith("in"):
            flags.append("strong_wind_in")
    if str(weather.get("temp", "")).isdigit() and int(weather["temp"]) < 50:
        flags.append("cold")
    return flags


def fetch_mlb_context(props):
    """Late news per prop: blocks legs a player cannot fulfil, and flags what is still unconfirmed."""
    games = mlb_games({p.game_id.removeprefix("mlb:") for p in props if is_mlb_prop(p)})
    context = {}
    for prop in props:
        game = games.get(prop.game_id.removeprefix("mlb:")) if is_mlb_prop(prop) else None
        if not game:
            continue
        person = int(prop.player_id.removeprefix("mlb:"))
        flags, blocked = weather_flags(game.get("weather", {})), None
        umpire = next((o["official"]["fullName"] for o in game.get("officials", [])
                       if o.get("officialType") == "Home Plate"), None)
        info = dict(weather=game.get("weather") or None, umpire=umpire)
        if called_off(game):
            blocked = "game_called_off"
        elif MLB_MARKETS[prop.market][2]:
            starters = [side["probablePitcher"]["id"] for side in game["teams"].values() if "probablePitcher" in side]
            if person in starters:
                flags.append("starter_confirmed")
            elif len(starters) == 2:
                blocked = "not_probable_starter"
            else:
                flags.append("starter_unconfirmed")
        else:
            lineups = game.get("lineups", {})
            home, away = ([p["id"] for p in lineups.get(key, [])] for key in ("homePlayers", "awayPlayers"))
            if person in home or person in away:
                order = home if person in home else away
                flags.append("lineup_confirmed")
                info["batting_order"] = order.index(person)+1
            elif home and away:
                blocked = "not_in_lineup"
            else:
                flags.append("lineup_pending")
        context[prop.prop_id] = dict(blocked=blocked, flags=flags, info=info)
    return context


def fetch_mlb_results(props, *, now=None):
    """Official results for MLB props in finished games. A game called off, or no recorded stat, is a void."""
    now = timestamp(now or datetime.now(timezone.utc))
    props = [p for p in props if is_mlb_prop(p)]
    games = mlb_games({p.game_id.removeprefix("mlb:") for p in props})
    finished = [p for p in props if (g := games.get(p.game_id.removeprefix("mlb:")))
                and (called_off(g) or g["status"]["abstractGameState"] == "Final")]
    played = [p for p in finished if not called_off(games[p.game_id.removeprefix("mlb:")])]
    # These games are confirmed final, so skip the next-morning availability delay used for forecasting.
    rows = fetch_mlb_history(played, seasons=sorted({p.start_time.year for p in played}),
                             now=now+timedelta(days=2)) if played else []
    values = {(r.player_id, r.market, r.game_id): r.value for r in rows}
    results = []
    for prop in finished:
        value = values.get((prop.player_id, prop.market, prop.game_id.removeprefix("mlb:")))
        results.append(dict(prop_id=prop.prop_id, status="void") if value is None
                       else dict(prop_id=prop.prop_id, status="final", value=value))
    return results
