import json
import os
import re
import sqlite3
import threading
import webbrowser
from dataclasses import replace
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .cli import fetch_board, load_payouts, run_pipeline, write_new_json
from .domain import Prediction
from .market import DEFAULT_MAX_BOOK_SPREAD, DEFAULT_MIN_BOOKS, book_agreement, parse_quotes
from .model import project
from .optimizer import conflicting_lines, ineligible_reason
from .parlay import JointModel, read_parlay
from .providers import KALSHI_SERIES, MLB_MARKETS, fetch_mlb_context, fetch_mlb_history, fetch_mlb_results
from . import tools
from .tracking import Tracker

PAGE = Path(__file__).with_name("ui.html")
TOOLS_PAGE = Path(__file__).with_name("tools.html")
MAX_BODY = 1_000_000
MAX_READING_AGE_MINUTES = 15


def break_even(payouts):
    return (1 / payouts.gross_multipliers[f"{payouts.size},0"]) ** (1 / payouts.size)


def build_board(board, *, payouts, now, tracker, probability_haircut=.05, max_age_minutes=15,
                history=None, window=20, min_games=8, context=None, allow_same_game=False, bankroll=None,
                kelly_multiplier=.25, max_stake=None, format_tables=(), min_books=1, max_book_spread=1.0):
    """Price every PrizePicks leg from the market and, if history is given, from the player's own record."""
    props = board["props"]
    context = context or {}
    output = run_pipeline(props, history or [], tracker, now=now, size=payouts.size, count=5,
                          quotes=parse_quotes(board["quotes"]), payouts=payouts, market_only=True,
                          max_age_minutes=max_age_minutes, probability_haircut=probability_haircut,
                          context=context, allow_same_game=allow_same_game, bankroll=bankroll,
                          kelly_multiplier=kelly_multiplier, max_stake=max_stake, format_tables=format_tables,
                          min_books=min_books, max_book_spread=max_book_spread)
    priced = {p["prop"]["prop_id"]: p for p in output["predictions"]}
    conflicts = conflicting_lines(props, as_of=now, max_age_minutes=max_age_minutes)
    threshold = break_even(payouts)
    legs = []
    for prop in props:
        news = context.get(prop.prop_id, {})
        leg = dict(prop=prop.to_dict(), market=None, model=None, status="priced",
                   flags=news.get("flags", []), info=news.get("info", {}))
        prediction = priced.get(prop.prop_id)
        if prediction:
            side = prediction["side"]
            market = prediction["market_comparison"]
            leg["market"] = dict(side=side, win=prediction["conditional_probability"], push=prediction["p_push"],
                                 gap=prediction["conditional_probability"] - threshold,
                                 books=market["books"], book_spread=market["book_spread"], depth=market["depth"],
                                 book_prices=market["book_prices"],
                                 unconfirmed=book_agreement(market, min_books=min_books, max_spread=max_book_spread),
                                 market_move=market["market_move"], line_age_minutes=market["line_age_minutes"],
                                 stale_signal=market["stale_signal"])
        else:
            leg["status"] = (ineligible_reason(prop, as_of=now, max_age_minutes=max_age_minutes)
                             or ("conflicting_lines" if prop.prop_id in conflicts else None)
                             or news.get("blocked") or "no_market_price")
        if history is not None:
            model = project(prop, history, as_of=now, window=window, min_games=min_games)
            if model:
                side = leg["market"]["side"] if leg["market"] else model.side
                win = (model.p_more if side == "more" else model.p_less) / (1 - model.p_push)
                leg["model"] = dict(side=side, win=win, push=model.p_push, mean=model.mean,
                                    games=model.sample_size)
        legs.append(leg)
    legs.sort(key=lambda leg: -(leg["market"]["gap"] if leg["market"] else -1))
    return dict(as_of=now.isoformat(), run_id=output["run_id"], status=output["status"],
                break_even=threshold, payout=payouts.to_dict(), probability_haircut=probability_haircut,
                legs=legs, entries=output["entries"], skipped=board["skipped"],
                credits_remaining=board["credits_remaining"], kalshi_quotes=board["kalshi_quotes"],
                requirements=output["requirements"], formats=output["formats"],
                correlations=output["correlations"], allow_same_game=allow_same_game,
                min_books=min_books, max_book_spread=max_book_spread, unconfirmed=output["unconfirmed"],
                size_needed=payouts.size,
                predictions=output["predictions"])


class App:
    def __init__(self, *, db, payouts_dir, archive_dir):
        self.db, self.payouts_dir, self.archive_dir = db, Path(payouts_dir), Path(archive_dir)
        self.api_key = os.environ.get("ODDS_API_KEY")
        self.lock = threading.Lock()
        self.history_cache = {}
        self.latest = None

    def config(self):
        return dict(has_key=bool(self.api_key), markets=sorted(MLB_MARKETS),
                    kalshi_markets=sorted(KALSHI_SERIES.values()),
                    payouts=sorted(p.name for p in self.payouts_dir.glob("*.json")))

    def tools_scan(self, request):
        sport = request.get("sport") or "americanfootball_nfl"
        if not isinstance(sport, str) or not re.fullmatch(r"[a-z0-9_]{1,64}", sport):
            raise ValueError("Invalid sport key")
        key = request.get("api_key")
        if key is not None and not isinstance(key, str):
            raise ValueError("Invalid API key")
        # a key typed into the tools page is used for this scan only, never stored on the server
        events, remaining = tools.fetch_odds(sport=sport, api_key=(key or "").strip() or self.api_key)
        sharp = request.get("sharp") or "pinnacle"
        books = {b.strip() for b in str(request.get("books") or "").split(",") if b.strip()}
        # the sharp book must survive the filter, or +EV has nothing to compare against
        bankroll = request.get("bankroll")
        bankroll = float(bankroll) if bankroll not in (None, "") else 100.0
        shown = tools.prep(events, books | {sharp} if books else None)
        return dict(credits_remaining=remaining, books=sorted({b["key"] for e in events for b in e.get("bookmakers", [])}),
                    screen=tools.screen(shown)[:500],
                    arbs=tools.find_arbs(tools.prep(events, books or None), bankroll),
                    ev=[r for r in tools.find_ev(shown, sharp=sharp, min_ev=float(request.get("min_ev") or 0))
                        if not books or r["book"] in books][:200])

    def tools_calc(self, request):
        kind = request.get("kind")
        calc = tools.CALCULATORS.get(kind) if isinstance(kind, str) else None
        if not calc:
            raise ValueError("Unknown calculator")
        fmt = request.get("odds_format", "american")
        if fmt not in tools.ODDS_FORMATS:
            raise ValueError("Unknown odds format")
        values = {key: tools.parse_field(field_kind, request.get(key, ""), fmt, (kind, key) in tools.ODDS_FIELDS)
                  for key, _, field_kind, _ in calc["fields"]}
        return tools.convert_output(kind, calc["run"](values), fmt)

    def tools_meta(self):
        return {k: dict(title=c["title"], fields=[dict(key=f[0], label=f[1], kind=f[2], default=f[3],
                                                       odds=(k, f[0]) in tools.ODDS_FIELDS) for f in c["fields"]])
                for k, c in tools.CALCULATORS.items()}

    def history_for(self, props, now):
        key = (now.date(), frozenset((p.player_id, p.market) for p in props))
        if key not in self.history_cache:
            self.history_cache = {key: fetch_mlb_history(props, seasons=[now.year - 1, now.year], now=now)}
        return self.history_cache[key]

    def refresh(self, request):
        markets = tuple(request.get("markets") or ["pitcher_strikeouts"])
        if any(m not in MLB_MARKETS for m in markets):
            raise ValueError("Unknown market")
        name = request.get("payouts") or "prizepicks-power-2.json"
        if name not in self.config()["payouts"]:
            raise ValueError("Unknown payout table")
        if request.get("api_key"):
            self.api_key = request["api_key"].strip()
        haircut = float(request.get("probability_haircut", .05))
        bankroll = float(request["bankroll"]) if request.get("bankroll") else None
        max_stake = float(request["max_stake"]) if request.get("max_stake") else None
        allow_same_game = bool(request.get("allow_same_game"))
        min_books = int(request.get("min_books", DEFAULT_MIN_BOOKS))
        max_book_spread = float(request.get("max_book_spread", DEFAULT_MAX_BOOK_SPREAD))
        with self.lock:
            now = datetime.now(timezone.utc)
            board = fetch_board(markets=markets, now=now, api_key=self.api_key)
            stamp = now.strftime("%Y%m%dT%H%M%SZ")
            lines = [p.to_dict() for p in board["props"]]
            write_new_json([(self.archive_dir / f"{stamp}-lines.json", lines),
                            (self.archive_dir / f"{stamp}-odds.json", board["quotes"])])
            history = (self.history_for(board["props"], now)
                       if request.get("with_model") or allow_same_game else None)
            news_error = None
            try:
                context = fetch_mlb_context(board["props"])
            except ValueError as error:
                # The odds credits are already spent, so show the board with the gap called out.
                context, news_error = {}, str(error)
            tables = {p.name: load_payouts(p) for p in sorted(self.payouts_dir.glob("*.json"))}
            # Price at the current time, after the fetch, so every quote strictly precedes the saved run.
            priced_at = datetime.now(timezone.utc)
            with Tracker(self.db) as tracker:
                result = build_board(board, payouts=tables[name], now=priced_at, tracker=tracker,
                                     probability_haircut=haircut, history=history, context=context,
                                     allow_same_game=allow_same_game, bankroll=bankroll, max_stake=max_stake,
                                     format_tables=list(tables.values()), min_books=min_books,
                                     max_book_spread=max_book_spread)
            self.latest = dict(predictions={p["prop"]["prop_id"]: p for p in result.pop("predictions")},
                               at=priced_at, context=context,
                               joint=JointModel({(*c["markets"], c["relation"]): c for c in result["correlations"]}),
                               tables=list(tables.values()), selected=tables[name], haircut=haircut,
                               bankroll=bankroll, max_stake=max_stake, min_books=min_books,
                               max_book_spread=max_book_spread)
            return dict(result, news_error=news_error)

    def check(self, request):
        """Read a slip the user built from the latest board, on the sides they chose."""
        with self.lock:
            latest = self.latest
        if not latest:
            raise ValueError("Refresh the board first")
        now = datetime.now(timezone.utc)
        if (now - latest["at"]).total_seconds() > MAX_READING_AGE_MINUTES * 60:
            raise ValueError(f"Board is over {MAX_READING_AGE_MINUTES} minutes old; refresh it first")
        legs = request.get("legs")
        if not isinstance(legs, list) or not 2 <= len(legs) <= 6:
            raise ValueError("Pick 2 to 6 legs")
        picks = []
        for leg in legs:
            if not isinstance(leg, dict) or leg.get("side") not in ("more", "less"):
                raise ValueError("Each leg needs a prop and a more or less side")
            saved = latest["predictions"].get(leg.get("prop_id"))
            if not saved:
                raise ValueError("That leg has no current market price")
            picks.append(replace(Prediction.from_dict(saved), selected_side=leg["side"]))
        matching = [t for t in [latest["selected"], *latest["tables"]] if t.size == len(picks)]
        return read_parlay(picks, joint=latest["joint"], now=now, payouts=matching[0] if matching else None,
                           haircut=latest["haircut"], context=latest["context"], bankroll=latest["bankroll"],
                           max_stake=latest["max_stake"], min_books=latest["min_books"],
                           max_book_spread=latest["max_book_spread"])

    def report(self):
        with Tracker(self.db) as tracker:
            return tracker.report()

    def settle(self):
        now = datetime.now(timezone.utc)
        with Tracker(self.db) as tracker:
            results = fetch_mlb_results(tracker.pending_props(as_of=now), now=now)
            return dict(newly_settled_props=tracker.settle(results, as_of=now), report=tracker.report())


def handler_for(app, port):
    allowed_hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}

    class Handler(BaseHTTPRequestHandler):
        def send(self, status, body, content_type="application/json"):
            data = body if isinstance(body, bytes) else json.dumps(body, allow_nan=False).encode()
            if self.command == "POST" and status in (403, 413):
                self.connection.settimeout(0.1)
                try:
                    self.rfile.read1(8192)
                except TimeoutError:
                    pass
                finally:
                    self.connection.settimeout(None)
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def guard(self):
            # Reject other hosts (DNS rebinding) and cross-site form posts, which cannot set custom headers.
            if self.headers.get("Host") not in allowed_hosts:
                self.send(403, dict(error="Forbidden host"))
                return False
            return True

        def do_GET(self):
            if not self.guard():
                return
            if self.path == "/":
                self.send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            elif self.path == "/tools":
                self.send(200, TOOLS_PAGE.read_bytes(), "text/html; charset=utf-8")
            elif self.path == "/api/tools/meta":
                self.send(200, app.tools_meta())
            elif self.path == "/api/config":
                self.send(200, app.config())
            elif self.path == "/api/report":
                self.send(200, app.report())
            else:
                self.send(404, dict(error="Not found"))

        def do_POST(self):
            if not self.guard():
                return
            routes = {"/api/refresh": app.refresh, "/api/check": app.check,
                      "/api/settle": lambda _: app.settle(),
                      "/api/tools/scan": app.tools_scan, "/api/tools/calc": app.tools_calc}
            if self.path not in routes or self.headers.get("X-OpenParlay") != "1":
                self.send(403, dict(error="Forbidden"))
                return
            try:
                length = int(self.headers.get("Content-Length") or 0)
                if not 0 <= length <= MAX_BODY:
                    self.send(413, dict(error="Request too large"))
                    return
                request = json.loads(self.rfile.read(length) or b"{}")
                if not isinstance(request, dict):
                    raise ValueError("Expected a JSON object")
                self.send(200, routes[self.path](request))
            except (ValueError, OSError, sqlite3.Error) as error:
                self.send(400, dict(error=str(error)))
            except (TypeError, AttributeError, ArithmeticError):
                self.send(400, dict(error="Invalid input"))

        def log_message(self, *args):
            pass

    return Handler


class Server(ThreadingHTTPServer):
    # SO_REUSEADDR on Windows lets a second server bind a port that is already in use, silently losing traffic.
    allow_reuse_address = False


def serve(*, port=8777, db="openparlay.sqlite3", payouts_dir="payouts", archive_dir="archive", open_browser=True):
    app = App(db=db, payouts_dir=payouts_dir, archive_dir=archive_dir)
    try:
        server = Server(("127.0.0.1", port), handler_for(app, port))
    except OSError:
        raise ValueError(f"Port {port} is already in use by another program; rerun with --port PORT") from None
    url = f"http://127.0.0.1:{port}/"
    print(f"OpenParlay running at {url} (Ctrl+C to stop)")
    if open_browser:
        threading.Timer(.5, webbrowser.open, (url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
