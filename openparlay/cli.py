import argparse
import csv
import io
import json
import sqlite3
import sys
from collections import Counter, defaultdict
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from itertools import zip_longest
from pathlib import Path

from .domain import History, LEAGUES, Prediction, Prop, timestamp
from .model import project
from .optimizer import conflicting_lines, ineligible_reason, optimize
from .providers import (KALSHI_SERIES, MLB_MARKETS, fetch_apify, fetch_kalshi, fetch_mlb_context,
                        fetch_mlb_history, fetch_mlb_results, fetch_odds_api, normalize_props,
                        read_history, read_json, write_history)
from .tracking import Tracker
from .backtest import apply_model, backtest, validate_model
from .market import (DEFAULT_MAX_BOOK_SPREAD, DEFAULT_MIN_BOOKS, MarketQuote, book_agreement, compare_market,
                     market_outcomes, parse_quotes)
from .parlay import JointModel, cap_portfolio, estimate_correlations, read_parlay
from .payouts import PayoutTable


MODEL_NOTICE = (
    "Experimental empirical model with optional recency weighting and chronologically selected histogram calibration. "
    "No injury, lineup, opponent, playing-time features, or learned correlation model. "
    "Use held-out Brier, log loss, and reliability bins to assess each league/market model."
)
MARKET_ONLY_VERSION = "market-consensus-v1"
# Bookmakers requested by default: the market-leading books first. Extra books cost no more credits up to 10.
DEFAULT_BOOKS = ("prizepicks", "pinnacle", "betonlineag", "draftkings", "fanduel", "betmgm", "betrivers")
# A market move this large, with the PrizePicks line unchanged, marks the line as lagging.
STALE_MOVE = .03


def with_line_movement(prediction, seen, now):
    market = prediction.market_comparison
    if not market:
        return prediction
    first = seen.get(prediction.prop.prop_id)
    if not first or first["line"] != prediction.prop.line:
        return replace(prediction, market_comparison=dict(market, line_age_minutes=0.0, market_move=0.0,
                                                          stale_signal=False))
    move = market["p_more"]-first["p_more"]
    move = move if prediction.side == "more" else -move
    return replace(prediction, market_comparison=dict(
        market, line_age_minutes=(now-first["at"]).total_seconds()/60, market_move=move,
        stale_signal=move >= STALE_MOVE))


def run_pipeline(props, history, tracker, *, now, league="ALL", size=2, count=5,
                 window=30, min_games=10, min_probability=0, max_age_minutes=15,
                 max_history_days=365, quotes=(), payouts=None, models=(),
                 min_edge=0, min_ev=0, correlations=None, research=False,
                 max_exposure=1, max_correlation=.25, max_model_days=90, probability_haircut=.05,
                 market_only=False, context=None, allow_same_game=False, bankroll=None,
                 kelly_multiplier=.25, max_stake=None, format_tables=(), min_books=1, max_book_spread=1.0):
    if type(max_model_days) is not int or max_model_days < 1:
        raise ValueError("max_model_days must be a positive integer")
    if type(min_books) is not int or min_books < 1 or not 0 <= max_book_spread <= 1:
        raise ValueError("Require at least one book and a book gap between zero and one")
    if market_only and (not payouts or models or research):
        raise ValueError("Market-only mode requires a payout table and no model or research mode")
    if allow_same_game and not payouts:
        raise ValueError("Same-game entries require a payout table")
    if bankroll is not None and bankroll <= 0 or max_stake is not None and max_stake <= 0:
        raise ValueError("Bankroll and maximum stake must be positive")
    if not 0 < kelly_multiplier <= 1:
        raise ValueError("Kelly multiplier must be above zero and at most one")
    context = context or {}
    estimates = estimate_correlations([r for r in history if r.completed_at < now]) if payouts else {}
    joint = JointModel(estimates)
    model_map = {}
    for artifact in models:
        validate_model(artifact, as_of=now)
        segment = tuple(artifact["segment"])
        if segment in model_map:
            raise ValueError("Supply only one model per league/market")
        model_map[segment] = artifact
    selected = [p for p in props if league == "ALL" or p.league == league]
    grouped = defaultdict(list)
    for row in history:
        grouped[(row.player_id, row.league, row.market)].append(row)
    skipped, predictions, validated = Counter(), [], []
    model_blocks = {}
    for segment, artifact in model_map.items():
        evidence = artifact.get("deployment", {})
        reasons = list(evidence.get("reasons", []))
        if artifact["format_version"] != 2 or evidence.get("approved") is not True:
            reasons = reasons or ["missing_validation_evidence"]
        if (now-timestamp(artifact["selection_cutoff"])).total_seconds() > max_model_days*86400:
            reasons.append("model_expired")
        if reasons:
            model_blocks["/".join(segment)] = reasons
    conflicts = conflicting_lines(selected, as_of=now, max_age_minutes=max_age_minutes)
    seen = tracker.first_seen(p.prop_id for p in selected)
    for prop in selected:
        reason = ineligible_reason(prop, as_of=now, max_age_minutes=max_age_minutes)
        if not reason and prop.prop_id in conflicts:
            reason = "conflicting_lines"
        reason = reason or context.get(prop.prop_id, {}).get("blocked")
        if reason:
            skipped[reason] += 1
            continue
        if market_only:
            outcomes = market_outcomes(prop, quotes, as_of=now, max_age_minutes=max_age_minutes)
            if outcomes is None:
                skipped["no_fresh_market"] += 1
                continue
            p_more, p_less, p_push, market = outcomes
            side = "more" if p_more >= p_less else "less"
            probability = market["p_more"] if side == "more" else 1-market["p_more"]
            predictions.append(with_line_movement(Prediction(
                prop, None, p_more, p_less, p_push, 0,
                max(timestamp(q["observed_at"]) for q in market["quotes"]), MARKET_ONLY_VERSION, side,
                dict(market, side=side, probability=probability, edge=0.0)), seen, now))
            continue
        artifact = model_map.get((prop.league, prop.market))
        settings = artifact["config"] if artifact else dict(window=window, min_games=min_games,
                                                            max_history_days=max_history_days)
        prediction = project(prop, grouped[(prop.player_id, prop.league, prop.market)],
                             as_of=now, **settings)
        if prediction is None:
            skipped["insufficient_history"] += 1
        else:
            if artifact:
                prediction = apply_model(prediction, artifact, as_of=now)
            prediction = with_line_movement(
                compare_market(prediction, quotes, as_of=now, max_age_minutes=max_age_minutes), seen, now)
            predictions.append(prediction)
            if artifact and "/".join((prop.league, prop.market)) not in model_blocks:
                validated.append(prediction)
    candidates = predictions if research or market_only else validated if payouts else []
    unconfirmed = Counter()
    confirmed = []
    for prediction in candidates:
        reason = (book_agreement(prediction.market_comparison, min_books=min_books, max_spread=max_book_spread)
                  if prediction.market_comparison else None)
        if reason:
            unconfirmed[reason] += 1
        else:
            confirmed.append(prediction)
    candidates = confirmed
    search = dict(as_of=now, min_probability=min_probability, max_age_minutes=max_age_minutes,
                  min_edge=min_edge, min_ev=min_ev, correlations=correlations, max_correlation=max_correlation,
                  probability_haircut=probability_haircut, require_edge=not market_only,
                  joint=joint if allow_same_game else None)
    result = optimize(candidates, size=size, count=count, payouts=payouts,
                      max_exposure=None if research else max_exposure, **search)
    readings = cap_portfolio([read_parlay(entry.picks, joint=joint, now=now, payouts=payouts,
                                          haircut=probability_haircut, context=context, bankroll=bankroll,
                                          fraction=kelly_multiplier, max_stake=max_stake,
                                          max_age_minutes=max_age_minutes, min_books=min_books,
                                          max_book_spread=max_book_spread)
                              for entry in result.entries] if payouts else [], bankroll=bankroll)
    formats = []
    for table in format_tables:
        best = (result if table == payouts else
                optimize(candidates, size=table.size, count=1, payouts=table, **search)).entries[:1]
        formats.append(dict(name=table.name, size=table.size,
                            expected_return=best[0].expected_return if best else None,
                            stress_expected_return=best[0].stress_expected_return if best else None,
                            hit_probability=best[0].all_win_probability if best else None))
    config = dict(league=league, size=size, count=count, window=window, min_games=min_games,
                  min_books=min_books, max_book_spread=max_book_spread,
                  allow_same_game=allow_same_game, bankroll=bankroll, kelly_multiplier=kelly_multiplier,
                  max_stake=max_stake,
                  min_probability=min_probability, max_age_minutes=max_age_minutes,
                  max_history_days=max_history_days, models=list(models),
                  payouts=payouts.to_dict() if payouts else None, min_edge=min_edge, min_ev=min_ev,
                  max_exposure=max_exposure, max_correlation=max_correlation, max_model_days=max_model_days,
                  probability_haircut=probability_haircut, market_only=market_only,
                  correlations=[dict(prop_ids=sorted(pair), correlation=value)
                                for pair, value in sorted((correlations or {}).items(), key=lambda item: sorted(item[0]))])
    tracker.save_market(quotes, as_of=now)
    run_id = tracker.record(predictions, result.entries, as_of=now, config=config)
    return dict(run_id=run_id, as_of=now.isoformat(), model_notice=MODEL_NOTICE,
                leagues=sorted({p.league for p in selected}), input_props=len(selected),
                projected_props=len(predictions), skipped=dict(skipped),
                eligible_candidates=result.eligible_candidates,
                searched_candidates=result.searched_candidates,
                search_truncated=result.search_truncated,
                status="synthetic_research" if research else
                       ("market_only_entries" if result.entries else "no_qualifying_entries") if market_only else
                       "entries_generated" if result.entries else
                       "research_only" if not payouts or not models else
                       "model_not_qualified" if not validated and model_blocks else
                       "search_incomplete" if result.search_truncated else "no_qualifying_entries",
                requirements="Market-only: each leg's probability is the fresh margin-removed market consensus at the exact PrizePicks line (no model, no claimed edge over the market); each entry needs positive EV after the probability haircut. The payout table, not a model, is the source of any edge." if market_only else
                             "Recommendations require an unexpired model with validation evidence against matched market odds, fresh matching two-sided sportsbook odds, and an explicit payout table. Each leg must have positive model-minus-market probability edge and each entry positive EV.",
                model_blocks=model_blocks,
                portfolio_policy="Greedy highest-EV entries under per-player and per-game exposure caps; no claim of globally optimal portfolio",
                model_covered_props=len(validated),
                unconfirmed=dict(unconfirmed), min_books=min_books, max_book_spread=max_book_spread,
                formats=formats,
                correlations=[dict(markets=list(key[:2]), relation=key[2], **value)
                              for key, value in sorted(estimates.items())],
                entries=[dict(entry.to_dict(), reading=reading) if reading else entry.to_dict()
                         for entry, reading in zip_longest(result.entries, readings)],
                predictions=[prediction.to_dict() for prediction in predictions])


def fetch_board(*, markets, books=DEFAULT_BOOKS, max_spread=.05, now, api_key=None):
    props, quotes, skipped, remaining = fetch_odds_api(markets=markets, books=books, now=now, api_key=api_key)
    kalshi_markets = tuple(m for m in markets if m in KALSHI_SERIES.values())
    kalshi_quotes, kalshi_skipped = (fetch_kalshi(markets=kalshi_markets, max_spread=max_spread, now=now)
                                     if kalshi_markets else ([], {}))
    return dict(props=props, quotes=quotes + kalshi_quotes, kalshi_quotes=len(kalshi_quotes),
                skipped=dict(odds_api=skipped, kalshi=kalshi_skipped), credits_remaining=remaining)


def write_new_json(items):
    for path, data in items:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as stream:
            json.dump(data, stream, indent=2, allow_nan=False)
            stream.write("\n")


def example_data(now, *, leagues=("MLB", "NBA", "NFL"), per_league=3):
    props, rows = [], []
    for league in leagues:
        market, line = {"MLB": ("Strikeouts", 5.5), "NBA": ("Points", 22.5),
                        "NFL": ("Passing Yards", 245.5)}[league]
        for index in range(per_league):
            player_id = f"demo-{league.lower()}-{index + 1}"
            p = Prop(player_id, player_id, f"SYNTHETIC {league} Player {index + 1}", league,
                     f"DEMO-{index + 1}", f"demo-{league}-game-{index + 1}", market, line,
                     now + timedelta(hours=2), now)
            props.append(p)
            for game in range(20):
                value = int(line) + (2 if (game + index) % 5 else -2)
                rows.append(History(player_id, league, market, f"demo-{league}-{index}-past-{game}",
                                    now - timedelta(days=21 - game), value))
    return props, rows


def example_payouts():
    return PayoutTable("SYNTHETIC example only; replace with the actual entry payout table", 2,
                       {"0,0": 0, "1,0": 0, "2,0": 3, "0,1": 0, "1,1": 1.5, "0,2": 1})


def example_archive(now, league="MLB"):
    props, history, results, quotes = [], [], [], []
    beginning = now-timedelta(days=40)
    for day in range(30):
        decision_at = beginning+timedelta(days=day)
        board, past = example_data(decision_at, leagues=(league,), per_league=2)
        for p in board:
            original_id = p.player_id
            p = replace(p, prop_id=f"archive-{day}-{p.prop_id}",
                        player_id=f"archive-{day}-{original_id}", game_id=f"archive-{day}-{p.game_id}")
            props.append(p)
            history.extend(replace(r, player_id=p.player_id, game_id=f"archive-{day}-{r.game_id}")
                           for r in past if r.player_id == original_id)
            results.append(dict(prop_id=p.prop_id, status="final", value=int(p.line)+(2 if day%5 else -2),
                                settled_at=(decision_at+timedelta(hours=4)).isoformat()))
            q = MarketQuote(p.player_id, p.league, p.game_id, p.market, p.line,
                            "SYNTHETIC book", decision_at, 2, 2)
            quotes.extend([q, replace(q, observed_at=p.start_time-timedelta(minutes=1),
                                      over_decimal=1.8, under_decimal=2.2)])
    return props, history, results, quotes, beginning+timedelta(days=10), beginning+timedelta(days=20)


def schema(now):
    props, rows = example_data(now, leagues=("MLB",), per_league=2)
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(["player_id", "league", "market", "game_id", "completed_at", "value"])
    writer.writerows((r.player_id, r.league, r.market, r.game_id, r.completed_at.isoformat(), r.value)
                     for r in rows)
    return dict(
        supported_leagues=sorted(LEAGUES), synthetic=True,
        example_props=[p.to_dict() for p in props], example_history_csv=stream.getvalue(),
        example_results=[dict(prop_id="demo-mlb-1", status="final", value=7),
                         dict(prop_id="demo-mlb-2", status="void")],
        example_market_quotes=[MarketQuote(p.player_id, p.league, p.game_id, p.market, p.line,
                                           "SYNTHETIC book", now, 2, 2).to_dict() for p in props],
        example_payout_table=example_payouts().to_dict(),
        backtest_contract="Use one archived decision per prop, with observed_at set to the actual decision time. Props considered together share observed_at. Results require settled_at timestamps. Use available_at in history CSV for delayed or revised stats. Backtest each league/market separately. Fit/validation/test cutoffs are explicit.",
        model_contract="Backtest exports a research model with at least 100 training and validation samples by default. Live entries additionally require matched-market validation across at least 20 UTC decision days, positive bootstrap lower-bound Brier gain, and better log loss. Artifacts include evidence and a content hash. Default expiry: 90 days from selection. Legacy models are research-only. Optional --half-life-games weights recent history with an effective-sample-size check. Saved model parameters override projection CLI settings.",
        risk_contract="Default live suggestions allow each player/game in at most one entry per run, exclude supplied absolute correlations above 0.25, and require positive EV after subtracting 0.05 from each leg's win probability. Unknown dependence remains unmodeled. Portfolio selection is greedy; search truncation is reported.",
        wager_contract="record-wager logs a ticket already placed by the user against an immutable saved entry; it never places bets. settle-wager records the actual gross amount returned, including stake or refund. wager-report uses only confirmed tickets, with ROI, pending stake, realized drawdown, and optional starting bankroll. Use one currency/unit throughout a database.",
        payout_contract="gross_multipliers keys are wins,pushes, with losses inferred. Supply every possible pair for the selected size using the actual standard cross-game payout schedule. Example payouts are synthetic. EV assumes no DNP/reboot/void; simulated void entries are counted but not priced.",
        clv_contract="Import later sportsbook snapshots with import-market. CLV requires newer pregame quotes within 60 minutes of start at the exact saved line from all original books. Missing or moved-line-only quotes produce no CLV, never a fabricated value.",
        history_contract="One completed player/league/market/game per row. Market and player_id must exactly match normalized props. Only completed_at before prediction time is used.",
        apify_player_matching="logiover/prizepicks-scraper omits player IDs: normalized player_id is 'name:' + lowercased player name with collapsed whitespace. Use the same ID in historical rows; disambiguate names before import if needed.",
        source_contract="Use one fresh logiover/prizepicks-scraper dataset snapshot. fetch-lines converts its camelCase schema to the example_props schema. Other scrapers need their own mapping.",
        exclusions="Combo props, leagues other than MLB/NBA/NFL, nonstandard/promo odds, stale snapshots, started games, lines that are not positive multiples of 0.5, players with more than one active standard line for the same game/market, and insufficient history are excluded. Entries require distinct players, distinct games, and at least two teams.",
        settlement_contract="Import only official final stats (status=final) or voids (status=void). Ties are determined against the saved line. Conflicting settlements are rejected. Reboots/DNPs must be supplied as voids.",
        model_notice=MODEL_NOTICE,
        commands=["python -m openparlay fetch-lines --dataset-id DATASET_ID --output lines.json",
                  "python -m openparlay generate --lines lines.json --history history.csv --market-odds odds.json --payouts payouts.json --model model.json --size 2",
                  "python -m openparlay backtest --lines archive.json --history history.csv --results results.json --validation-start 2026-06-01T00:00:00Z --test-start 2026-08-01T00:00:00Z --model-output model.json",
                  "python -m openparlay import-market --quotes closing-odds.json",
                  "python -m openparlay settle --results results.json",
                  "python -m openparlay report",
                  "python -m openparlay record-wager --wager-id TICKET --run-id RUN --entry-index 0 --stake 10 --placed-at TIMESTAMP",
                  "python -m openparlay settle-wager --wager-id TICKET --gross-return 30 --settled-at TIMESTAMP",
                  "python -m openparlay wager-report --initial-bankroll 100"],
        provider_sources=["https://docs.apify.com/api/v2/getting-started",
                          "https://apify.com/logiover/prizepicks-scraper"])


def build_parser():
    parser = argparse.ArgumentParser(description="OpenParlay: MLB, NBA, and NFL prop research pipeline")
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo", help="Run all three sports with synthetic data and an in-memory database")
    demo.add_argument("--league", type=str.upper, choices=["ALL", *sorted(LEAGUES)], default="ALL")
    demo_backtest = commands.add_parser("backtest-demo", help="Run a chronological backtest with synthetic data")
    demo_backtest.add_argument("--league", type=str.upper, choices=sorted(LEAGUES), default="MLB")
    commands.add_parser("schema", help="Print input schemas, synthetic examples, and workflow commands as JSON")
    fetch = commands.add_parser("fetch-lines", help="Read an existing Apify dataset; does not run a paid actor")
    fetch.add_argument("--dataset-id", required=True)
    fetch.add_argument("--output", type=Path, help="New normalized JSON file (default: stdout)")
    odds = commands.add_parser("fetch-board", help="Free MLB board: PrizePicks lines from The Odds API (needs ODDS_API_KEY) and live Kalshi prices")
    odds.add_argument("--market", action="append", choices=sorted(MLB_MARKETS),
                      help="Repeatable; each market costs one Odds API credit per game (default: pitcher_strikeouts)")
    odds.add_argument("--books", default=",".join(DEFAULT_BOOKS),
                      help="Comma-separated Odds API bookmaker keys; must include prizepicks. Extra books cost no more credits up to 10")
    odds.add_argument("--max-spread", type=float, default=.05,
                      help="Skip Kalshi markets whose bid/ask spread exceeds this (default: 0.05)")
    odds.add_argument("--lines-output", type=Path, default=Path("lines.json"))
    odds.add_argument("--odds-output", type=Path, default=Path("odds.json"))
    odds.add_argument("--archive-dir", type=Path, default=Path("archive"),
                      help="Also save a timestamped copy of both files here for later backtests")
    web = commands.add_parser("serve", help="Open the local web interface (http://127.0.0.1 only)")
    web.add_argument("--port", type=int, default=8777)
    web.add_argument("--db", type=Path, default=Path("openparlay.sqlite3"))
    web.add_argument("--payouts-dir", type=Path, default=Path("payouts"))
    web.add_argument("--archive-dir", type=Path, default=Path("archive"))
    web.add_argument("--no-browser", action="store_true")
    hist = commands.add_parser("fetch-mlb-history", help="Free MLB Stats API game logs for every player in a lines file")
    hist.add_argument("--lines", type=Path, required=True)
    hist.add_argument("--output", type=Path, default=Path("history.csv"))
    hist.add_argument("--seasons", help="Comma-separated seasons (default: last year and this year)")
    generate = commands.add_parser("generate", help="Project fresh lines, generate entries, and save predictions")
    generate.add_argument("--lines", type=Path, required=True)
    generate.add_argument("--history", type=Path, help="Required unless --market-only")
    generate.add_argument("--market-only", action="store_true",
                          help="Price legs from fresh market consensus (e.g. Kalshi) instead of a validated model; requires --payouts and --market-odds")
    generate.add_argument("--source", choices=["normalized", "apify"], default="normalized")
    generate.add_argument("--league", type=str.upper, choices=["ALL", *sorted(LEAGUES)], default="ALL")
    generate.add_argument("--size", type=int, choices=range(2, 7), default=2)
    generate.add_argument("--count", type=int, default=5)
    generate.add_argument("--window", type=int, default=30)
    generate.add_argument("--min-games", type=int, default=10)
    generate.add_argument("--min-probability", type=float, default=0,
                          help="Optional minimum pick probability; positive market edge and entry EV are always required")
    generate.add_argument("--max-age-minutes", type=float, default=15)
    generate.add_argument("--db", type=Path, default=Path("openparlay.sqlite3"))
    generate.add_argument("--max-history-days", type=int, default=365)
    generate.add_argument("--market-odds", type=Path)
    generate.add_argument("--payouts", type=Path)
    generate.add_argument("--model", type=Path, action="append", default=[])
    generate.add_argument("--min-edge", type=float, default=0)
    generate.add_argument("--min-ev", type=float, default=0)
    generate.add_argument("--correlations", type=Path,
                          help="Timestamped prop-pair correlations; pairs above the absolute limit are excluded")
    generate.add_argument("--max-exposure", type=int, default=1,
                          help="Maximum suggested entries sharing a player or game (default: 1)")
    generate.add_argument("--max-correlation", type=float, default=.25)
    generate.add_argument("--max-model-days", type=int, default=90)
    generate.add_argument("--probability-haircut", type=float, default=.05,
                          help="Entry EV must remain positive after reducing each leg's win probability by this amount")
    generate.add_argument("--min-books", type=int,
                          help=f"Books that must price a leg's exact line (default: {DEFAULT_MIN_BOOKS} with --market-only, otherwise 1)")
    generate.add_argument("--max-book-spread", type=float, default=DEFAULT_MAX_BOOK_SPREAD,
                          help=f"Largest gap between those books' probabilities (default: {DEFAULT_MAX_BOOK_SPREAD})")
    generate.add_argument("--allow-same-game", action="store_true",
                          help="Allow two legs from one game when --history gives a known correlation")
    generate.add_argument("--news", action="store_true",
                          help="Check MLB lineups, probable starters, and weather; drop legs that cannot play")
    generate.add_argument("--bankroll", type=float, help="Convert suggested stake fractions into amounts")
    generate.add_argument("--kelly-multiplier", type=float, default=.25,
                          help="Fraction of full Kelly to stake (default: 0.25)")
    generate.add_argument("--max-stake", type=float, help="Largest amount the platform lets you enter")
    generate.add_argument("--compare-payouts", type=Path,
                          help="Directory of payout tables to compare; reports the best entry in each")
    back = commands.add_parser("backtest", help="Evaluate archived decisions with chronological calibration/validation/test periods")
    back.add_argument("--lines", type=Path, required=True)
    back.add_argument("--history", type=Path, required=True)
    back.add_argument("--results", type=Path, required=True)
    back.add_argument("--validation-start", required=True)
    back.add_argument("--test-start", required=True)
    back.add_argument("--league", type=str.upper, choices=sorted(LEAGUES))
    back.add_argument("--market")
    back.add_argument("--market-odds", type=Path)
    back.add_argument("--payouts", type=Path)
    back.add_argument("--min-samples", type=int, default=100)
    back.add_argument("--min-validation-days", type=int, default=20)
    back.add_argument("--half-life-games", type=float,
                      help="Optional recency weighting; the effective sample size must still meet min-games")
    back.add_argument("--window", type=int, default=30)
    back.add_argument("--min-games", type=int, default=10)
    back.add_argument("--max-history-days", type=int, default=365)
    back.add_argument("--min-edge", type=float, default=0)
    back.add_argument("--min-ev", type=float, default=0)
    back.add_argument("--probability-haircut", type=float, default=.05)
    back.add_argument("--max-model-days", type=int, default=90)
    back.add_argument("--model-output", type=Path, help="New file for the model selected using validation only")
    market = commands.add_parser("import-market", help="Archive timestamped sportsbook quotes for CLV")
    market.add_argument("--quotes", type=Path, required=True)
    market.add_argument("--db", type=Path, default=Path("openparlay.sqlite3"))
    settle = commands.add_parser("settle", help="Import final results or voids from JSON")
    settle.add_argument("--results", type=Path, required=True)
    settle.add_argument("--db", type=Path, default=Path("openparlay.sqlite3"))
    auto_settle = commands.add_parser("settle-mlb", help="Settle pending MLB props from official final box scores")
    auto_settle.add_argument("--db", type=Path, default=Path("openparlay.sqlite3"))
    report = commands.add_parser("report", help="Show saved prediction hit rate and Brier scores")
    report.add_argument("--db", type=Path, default=Path("openparlay.sqlite3"))
    report.add_argument("--league", type=str.upper, choices=sorted(LEAGUES))
    report.add_argument("--scope", choices=["first", "latest", "selected"], default="first")
    report.add_argument("--run-id")
    report.add_argument("--model-version")
    report.add_argument("--as-of", help="Only include data recorded/settled by this timestamp")
    wager = commands.add_parser("record-wager", help="Record a wager already placed by you; does not place bets")
    wager.add_argument("--wager-id", required=True)
    wager.add_argument("--run-id", required=True)
    wager.add_argument("--entry-index", type=int, required=True, help="Zero-based entry index from the saved run")
    wager.add_argument("--stake", type=float, required=True)
    wager.add_argument("--placed-at", required=True)
    wager.add_argument("--db", type=Path, default=Path("openparlay.sqlite3"))
    paid = commands.add_parser("settle-wager", help="Record the actual amount returned by the platform, including stake")
    paid.add_argument("--wager-id", required=True)
    paid.add_argument("--gross-return", type=float, required=True)
    paid.add_argument("--settled-at", required=True)
    paid.add_argument("--db", type=Path, default=Path("openparlay.sqlite3"))
    ledger = commands.add_parser("wager-report", help="Report confirmed wager ROI, exposure, and realized drawdown")
    ledger.add_argument("--initial-bankroll", type=float)
    ledger.add_argument("--as-of")
    ledger.add_argument("--db", type=Path, default=Path("openparlay.sqlite3"))
    return parser


def load_payouts(path):
    if path is None:
        return None
    data = read_json(path)
    if not isinstance(data, dict) or set(data) != {"name", "size", "gross_multipliers"}:
        raise ValueError("Payout file requires name, size, gross_multipliers")
    return PayoutTable(**data)


def load_correlations(path, now):
    from .domain import number, required_text
    if path is None:
        return {}
    rows = read_json(path)
    if not isinstance(rows, list):
        raise ValueError("Correlations must be a JSON array")
    correlations = {}
    for row in rows:
        if not isinstance(row, dict) or timestamp(row.get("observed_at")) > now:
            raise ValueError("Correlations must have timestamps no later than prediction time")
        a = required_text(row.get("prop_a"), "prop_a")
        b = required_text(row.get("prop_b"), "prop_b")
        pair, coefficient = frozenset((a, b)), number(row.get("correlation"))
        if a == b or abs(coefficient) > 1 or pair in correlations:
            raise ValueError("Invalid or duplicate correlation pair")
        correlations[pair] = coefficient
    return correlations


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    now = datetime.now(timezone.utc)
    try:
        if args.command == "schema":
            output = schema(now)
        elif args.command == "backtest-demo":
            props, history, results, quotes, validation_start, test_start = example_archive(now, args.league)
            output = backtest(props, history, results, quotes=quotes, payouts=example_payouts(),
                              validation_start=validation_start, test_start=test_start, min_samples=10)
            output.update(synthetic=True, demo_notice="Synthetic players, history, lines, odds, payouts and outcomes. Scores and returns are demonstration data, not evidence of an edge.")
        elif args.command == "demo":
            props, history = example_data(now)
            with Tracker(":memory:") as tracker:
                output = run_pipeline(props, history, tracker, now=now, league=args.league, research=True)
                results = [dict(prop_id=p["prop"]["prop_id"], status="final",
                                value=int(p["prop"]["line"]) + (2 if index % 3 else -2))
                           for index, p in enumerate(output["predictions"])]
                tracker.settle(results, as_of=now + timedelta(hours=5))
                output.update(synthetic=True, report=tracker.report(),
                              demo_notice="All players, lines, results, and scores are synthetic. No live data or persistent database used.")
        elif args.command == "fetch-lines":
            if args.output and args.output.exists():
                raise ValueError(f"Output already exists: {args.output}")
            raw = fetch_apify(args.dataset_id)
            props = normalize_props(raw, source="apify")
            output = [p.to_dict() for p in props]
            print(f"Imported {len(props)} supported props from {len(raw)} dataset rows.", file=sys.stderr)
            if args.output:
                with args.output.open("x", encoding="utf-8") as stream:
                    json.dump(output, stream, indent=2, allow_nan=False)
                    stream.write("\n")
                print(f"Saved {args.output}", file=sys.stderr)
                return 0
        elif args.command == "serve":
            from .web import serve
            serve(port=args.port, db=args.db, payouts_dir=args.payouts_dir, archive_dir=args.archive_dir,
                  open_browser=not args.no_browser)
            return 0
        elif args.command == "fetch-board":
            stamp = now.strftime("%Y%m%dT%H%M%SZ")
            paths = [args.lines_output, args.odds_output,
                     args.archive_dir / f"{stamp}-lines.json", args.archive_dir / f"{stamp}-odds.json"]
            if existing := [str(p) for p in paths if p.exists()]:
                raise ValueError("Output already exists: " + ", ".join(existing))
            board = fetch_board(markets=tuple(args.market or ["pitcher_strikeouts"]),
                                books=tuple(b.strip() for b in args.books.split(",") if b.strip()),
                                max_spread=args.max_spread, now=now)
            lines = [p.to_dict() for p in board["props"]]
            write_new_json(zip(paths, [lines, board["quotes"], lines, board["quotes"]]))
            output = dict(props=len(lines), quotes=len(board["quotes"]), kalshi_quotes=board["kalshi_quotes"],
                          skipped=board["skipped"], credits_remaining=board["credits_remaining"],
                          saved=[str(p) for p in paths])
        elif args.command == "fetch-mlb-history":
            if args.output.exists():
                raise ValueError(f"Output already exists: {args.output}")
            seasons = ([int(s) for s in args.seasons.split(",")] if args.seasons
                       else [now.year - 1, now.year])
            rows = fetch_mlb_history(normalize_props(read_json(args.lines)), seasons=seasons, now=now)
            with args.output.open("x", newline="", encoding="utf-8") as stream:
                write_history(rows, stream)
            output = dict(history_rows=len(rows), players=len({r.player_id for r in rows}),
                          saved=str(args.output))
        elif args.command == "generate":
            if args.min_games < 2 or args.window < args.min_games:
                raise ValueError("Require window >= min_games >= 2")
            props = normalize_props(read_json(args.lines), source=args.source)
            if not args.market_only and not args.history:
                raise ValueError("--history is required unless --market-only")
            if args.market_only and not (args.payouts and args.market_odds):
                raise ValueError("--market-only requires --payouts and --market-odds")
            history = read_history(args.history) if args.history else []
            if args.allow_same_game and not (args.history and args.payouts):
                raise ValueError("--allow-same-game requires --history and --payouts")
            context = fetch_mlb_context(props) if args.news else None
            tables = ([load_payouts(p) for p in sorted(args.compare_payouts.glob("*.json"))]
                      if args.compare_payouts else [])
            with Tracker(args.db) as tracker:
                output = run_pipeline(props, history, tracker, now=now, league=args.league,
                                      size=args.size, count=args.count, window=args.window,
                                      min_games=args.min_games, min_probability=args.min_probability,
                                      max_age_minutes=args.max_age_minutes, max_history_days=args.max_history_days,
                                      quotes=parse_quotes(read_json(args.market_odds)) if args.market_odds else [],
                                      payouts=load_payouts(args.payouts), models=[read_json(p) for p in args.model],
                                      min_edge=args.min_edge, min_ev=args.min_ev,
                                      correlations=load_correlations(args.correlations, now),
                                      max_exposure=args.max_exposure, max_correlation=args.max_correlation,
                                      max_model_days=args.max_model_days, probability_haircut=args.probability_haircut,
                                      market_only=args.market_only, context=context,
                                      allow_same_game=args.allow_same_game, bankroll=args.bankroll,
                                      kelly_multiplier=args.kelly_multiplier, max_stake=args.max_stake,
                                      format_tables=tables, max_book_spread=args.max_book_spread,
                                      min_books=args.min_books or (DEFAULT_MIN_BOOKS if args.market_only else 1))
        elif args.command == "backtest":
            if args.model_output and args.model_output.exists():
                raise ValueError(f"Output already exists: {args.model_output}")
            props = normalize_props(read_json(args.lines))
            props = [p for p in props if (not args.league or p.league == args.league)
                     and (not args.market or p.market == args.market)]
            identifiers = {p.prop_id for p in props}
            results = read_json(args.results)
            if args.league or args.market:
                if not isinstance(results, list) or any(not isinstance(r, dict) for r in results):
                    raise ValueError("Results must be an array of objects")
                results = [r for r in results if r.get("prop_id") in identifiers]
            output = backtest(props, read_history(args.history), results,
                              validation_start=args.validation_start, test_start=args.test_start,
                              quotes=parse_quotes(read_json(args.market_odds)) if args.market_odds else [],
                              payouts=load_payouts(args.payouts), min_samples=args.min_samples,
                              window=args.window, min_games=args.min_games, max_history_days=args.max_history_days,
                              min_edge=args.min_edge, min_ev=args.min_ev,
                              min_validation_days=args.min_validation_days, half_life_games=args.half_life_games,
                              probability_haircut=args.probability_haircut, max_model_days=args.max_model_days)
            if args.model_output:
                if not output["model_artifact"]:
                    raise ValueError("Insufficient training/validation data to export a model; rerun without --model-output to inspect coverage")
                with args.model_output.open("x", encoding="utf-8") as stream:
                    json.dump(output["model_artifact"], stream, indent=2, allow_nan=False)
        else:
            if not args.db.is_file():
                raise ValueError(f"Database does not exist: {args.db}; run generate first")
            with Tracker(args.db) as tracker:
                if args.command == "import-market":
                    saved = tracker.save_market(parse_quotes(read_json(args.quotes)), as_of=now)
                    output = dict(new_quotes=saved, report=tracker.report())
                elif args.command == "settle":
                    settled = tracker.settle(read_json(args.results), as_of=now)
                    output = dict(newly_settled_props=settled, report=tracker.report())
                elif args.command == "settle-mlb":
                    results = fetch_mlb_results(tracker.pending_props(as_of=now), now=now)
                    output = dict(newly_settled_props=tracker.settle(results, as_of=now), report=tracker.report())
                elif args.command == "record-wager":
                    output = dict(recorded=tracker.record_wager(args.wager_id, args.run_id, args.entry_index,
                                  args.stake, placed_at=args.placed_at, as_of=now), report=tracker.wager_report())
                elif args.command == "settle-wager":
                    output = dict(settled=tracker.settle_wager(args.wager_id, args.gross_return,
                                  settled_at=args.settled_at, as_of=now), report=tracker.wager_report())
                elif args.command == "wager-report":
                    output = tracker.wager_report(as_of=args.as_of, initial_bankroll=args.initial_bankroll)
                else:
                    output = tracker.report(league=args.league, scope=args.scope, run_id=args.run_id,
                                            model_version=args.model_version, as_of=args.as_of)
        print(json.dumps(output, indent=2, allow_nan=False))
        return 0
    except (ValueError, OSError, sqlite3.Error) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
