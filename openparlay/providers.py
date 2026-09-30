import csv
import json
import os
import re
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

from .domain import History, LEAGUES, Prop, required_text, timestamp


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
        fields = set(History.__dataclass_fields__) - {"available_at"}
        if not fields.issubset(reader.fieldnames or []):
            raise ValueError("History CSV requires: " + ",".join(sorted(fields)))
        for index, data in enumerate(reader, 2):
            try:
                row = History(**{field: data[field] for field in fields},
                              available_at=data.get("available_at") or None)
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
