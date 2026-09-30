import json
import sqlite3
import uuid
from datetime import datetime, timezone

from .domain import number, required_text, timestamp
from .market import closing_value, parse_quotes
from .metrics import probability_metrics


class Tracker:
    def __init__(self, path):
        self.connection = sqlite3.connect(path)
        self.connection.execute("PRAGMA foreign_keys = ON")
        self.connection.executescript("""
            CREATE TABLE IF NOT EXISTS runs (
                id TEXT PRIMARY KEY, created_at TEXT NOT NULL, config TEXT NOT NULL,
                entries TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY, run_id TEXT NOT NULL REFERENCES runs(id),
                prop_id TEXT NOT NULL, payload TEXT NOT NULL,
                UNIQUE(run_id, prop_id)
            );
            CREATE INDEX IF NOT EXISTS predictions_prop ON predictions(prop_id);
            CREATE TABLE IF NOT EXISTS results (
                prop_id TEXT PRIMARY KEY, status TEXT NOT NULL, value REAL,
                settled_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS market_quotes (
                identity TEXT PRIMARY KEY, payload TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS wagers (
                id TEXT PRIMARY KEY, run_id TEXT NOT NULL REFERENCES runs(id),
                entry_index INTEGER NOT NULL, stake REAL NOT NULL CHECK(stake > 0),
                placed_at TEXT NOT NULL, recorded_at TEXT NOT NULL,
                gross_return REAL, settled_at TEXT, settlement_recorded_at TEXT
            );
        """)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.connection.close()

    def record(self, predictions, entries, *, as_of, config):
        now = timestamp(as_of)
        run_id = str(uuid.uuid4())
        with self.connection:
            self.connection.execute("INSERT INTO runs VALUES (?, ?, ?, ?)",
                                    (run_id, now.isoformat(), json.dumps(config, allow_nan=False),
                                     json.dumps([e.to_dict() for e in entries], allow_nan=False)))
            for prediction in predictions:
                p = prediction.prop
                if p.start_time <= now or prediction.trained_through >= now or p.observed_at > now:
                    raise ValueError("Only predictions made before game start using prior data can be recorded")
                if self.connection.execute("SELECT 1 FROM results WHERE prop_id = ?", (p.prop_id,)).fetchone():
                    raise ValueError(f"Prop {p.prop_id} already has a settled outcome")
                existing = self.connection.execute(
                    "SELECT payload FROM predictions WHERE prop_id = ? LIMIT 1", (p.prop_id,)).fetchone()
                if existing:
                    old = json.loads(existing[0])["prop"]
                    if any(old[key] != p.to_dict()[key] for key in
                           ("player_id", "league", "market", "game_id")):
                        raise ValueError(f"Prop ID {p.prop_id} was reused for a different event or market")
                self.connection.execute(
                    "INSERT INTO predictions(run_id, prop_id, payload) VALUES (?, ?, ?)",
                    (run_id, p.prop_id, json.dumps(prediction.to_dict(), allow_nan=False)))
        return run_id

    def settle(self, results, *, as_of):
        now = timestamp(as_of)
        if not isinstance(results, list):
            raise ValueError("Results must be a JSON array")
        settled = 0
        with self.connection:
            for index, result in enumerate(results):
                if not isinstance(result, dict):
                    raise ValueError(f"Result row {index + 1} must be an object")
                prop_id = required_text(result.get("prop_id"), "prop_id")
                status = result.get("status")
                if status not in {"final", "void"}:
                    raise ValueError(f"Result {prop_id}: status must be final or void")
                value = number(result.get("value")) if status == "final" else None
                rows = self.connection.execute(
                    "SELECT payload FROM predictions WHERE prop_id = ?", (prop_id,)).fetchall()
                if not rows:
                    raise ValueError(f"Unknown prop_id: {prop_id}")
                if status == "final" and any(timestamp(json.loads(row[0])["prop"]["start_time"]) > now for row in rows):
                    raise ValueError(f"Cannot settle {prop_id} before its game starts")
                created = self.connection.execute("""
                    SELECT MAX(run.created_at) FROM runs run
                    JOIN predictions p ON p.run_id = run.id WHERE p.prop_id = ?
                """, (prop_id,)).fetchone()[0]
                if timestamp(created) > now:
                    raise ValueError("Settlement cannot precede the saved prediction")
                existing = self.connection.execute(
                    "SELECT status, value FROM results WHERE prop_id = ?", (prop_id,)).fetchone()
                if existing:
                    if existing != (status, value):
                        raise ValueError(f"Conflicting settlement for {prop_id}; existing result preserved")
                    continue
                self.connection.execute("INSERT INTO results VALUES (?, ?, ?, ?)",
                                        (prop_id, status, value, now.isoformat()))
                settled += 1
        return settled

    def save_market(self, quotes, *, as_of):
        now = timestamp(as_of)
        saved = 0
        with self.connection:
            for q in quotes:
                if q.observed_at > now:
                    raise ValueError("Cannot import a market quote from the future")
                payload = json.dumps(q.to_dict(), sort_keys=True)
                identity = json.dumps([q.player_id, q.league, q.game_id, q.market, q.line,
                                       q.book, q.observed_at.isoformat()])
                prior = self.connection.execute("SELECT payload FROM market_quotes WHERE identity = ?",
                                                (identity,)).fetchone()
                if prior:
                    if prior[0] != payload:
                        raise ValueError("Conflicting market quote; original snapshot preserved")
                    continue
                self.connection.execute("INSERT INTO market_quotes VALUES (?, ?)", (identity, payload))
                saved += 1
        return saved

    def record_wager(self, wager_id, run_id, entry_index, stake, *, placed_at, as_of):
        wager_id, run_id = required_text(wager_id, "wager_id"), required_text(run_id, "run_id")
        stake, placed_at, now = number(stake), timestamp(placed_at), timestamp(as_of)
        if stake <= 0 or type(entry_index) is not int or entry_index < 0 or placed_at > now:
            raise ValueError("Require positive stake, nonnegative entry index, and placement no later than now")
        with self.connection:
            run = self.connection.execute("SELECT created_at, entries FROM runs WHERE id = ?", (run_id,)).fetchone()
            if not run:
                raise ValueError("Unknown run_id")
            entries = json.loads(run[1])
            if entry_index >= len(entries):
                raise ValueError("Unknown entry index; use the zero-based index in the saved run")
            picks = entries[entry_index]["picks"]
            if not picks or placed_at < timestamp(run[0]) or any(
                    placed_at >= timestamp(p["prop"]["start_time"]) for p in picks):
                raise ValueError("Wager placement must follow prediction and precede every game start")
            fields = (run_id, entry_index, stake, placed_at.isoformat())
            prior = self.connection.execute(
                "SELECT run_id, entry_index, stake, placed_at FROM wagers WHERE id = ?", (wager_id,)).fetchone()
            if prior:
                if prior != fields:
                    raise ValueError("Conflicting wager; original record preserved")
                return False
            self.connection.execute(
                "INSERT INTO wagers(id, run_id, entry_index, stake, placed_at, recorded_at) VALUES (?, ?, ?, ?, ?, ?)",
                (wager_id, *fields, now.isoformat()))
        return True

    def settle_wager(self, wager_id, gross_return, *, settled_at, as_of):
        wager_id = required_text(wager_id, "wager_id")
        gross_return, settled_at, now = number(gross_return), timestamp(settled_at), timestamp(as_of)
        if gross_return < 0 or settled_at > now:
            raise ValueError("Require nonnegative gross return and settlement no later than now")
        with self.connection:
            row = self.connection.execute(
                "SELECT placed_at, gross_return, settled_at FROM wagers WHERE id = ?", (wager_id,)).fetchone()
            if not row:
                raise ValueError("Unknown wager_id")
            if settled_at < timestamp(row[0]):
                raise ValueError("Settlement cannot precede wager placement")
            if row[1] is not None:
                if (row[1], row[2]) != (gross_return, settled_at.isoformat()):
                    raise ValueError("Conflicting wager settlement; original record preserved")
                return False
            self.connection.execute(
                "UPDATE wagers SET gross_return = ?, settled_at = ?, settlement_recorded_at = ? WHERE id = ?",
                (gross_return, settled_at.isoformat(), now.isoformat(), wager_id))
        return True

    def wager_report(self, *, as_of=None, initial_bankroll=None):
        now = timestamp(as_of or datetime.now(timezone.utc))
        if initial_bankroll is not None:
            initial_bankroll = number(initial_bankroll)
            if initial_bankroll <= 0:
                raise ValueError("initial_bankroll must be positive")
        rows = self.connection.execute(
            "SELECT id, stake, placed_at, recorded_at, gross_return, settled_at, settlement_recorded_at FROM wagers"
        ).fetchall()
        known, settled, open_stake = [], [], 0.0
        for identifier, stake, placed, recorded, returned, settlement, settlement_recorded in rows:
            if timestamp(recorded) > now or timestamp(placed) > now:
                continue
            known.append(stake)
            if settlement is None or timestamp(settlement) > now or timestamp(settlement_recorded) > now:
                open_stake += stake
            else:
                settled.append((timestamp(settlement), identifier, stake, returned))
        profit, peak, drawdown, curve = 0.0, 0.0, 0.0, []
        for settled_at, identifier, stake, returned in sorted(settled):
            profit += returned-stake
            peak = max(peak, profit)
            drawdown = max(drawdown, peak-profit)
            curve.append(dict(wager_id=identifier, settled_at=settled_at.isoformat(),
                              net_return=returned-stake, cumulative_profit=profit))
        settled_stake = sum(row[2] for row in settled)
        return dict(confirmed_wagers=len(known), settled_wagers=len(settled),
                    pending_wagers=len(known)-len(settled), total_staked=sum(known),
                    settled_stake=settled_stake, open_stake=open_stake, net_profit=profit,
                    roi=profit/settled_stake if settled_stake else None, max_realized_drawdown=drawdown,
                    initial_bankroll=initial_bankroll,
                    available_bankroll=initial_bankroll+profit-open_stake if initial_bankroll is not None else None,
                    equity_curve=curve,
                    policy="User-confirmed wagers and actual gross returns only. Gross return includes returned stake; refunds count in turnover. All amounts must use the same unit/currency. As-of reports include only records known by that time. Drawdown uses realized settlements.")

    def report(self, *, league=None, scope="first", run_id=None, model_version=None, as_of=None):
        if scope not in {"first", "latest", "selected"}:
            raise ValueError("Report scope must be first, latest, or selected")
        now = timestamp(as_of or datetime.now(timezone.utc))
        quotes = parse_quotes([json.loads(row[0]) for row in self.connection.execute("SELECT payload FROM market_quotes")])
        rows = self.connection.execute("""
            SELECT p.prop_id, p.payload, r.status, r.value, run.id, run.entries, run.created_at, r.settled_at
            FROM predictions p JOIN runs run ON run.id = p.run_id
            LEFT JOIN results r ON r.prop_id = p.prop_id
            ORDER BY run.created_at, p.id
        """).fetchall()
        if scope in {"latest", "selected"}:
            rows.reverse()
        report = dict(stored_predictions=0, unique_props=0, pending=0, wins=0, losses=0,
                      pushes=0, voids=0, scored=0, brier_score=None, hit_rate=None,
                      multiclass_brier_score=None,
                      scope=scope,
                      scoring_policy="One prediction per prop after filters: earliest for first; latest for latest or selected. Selected includes only saved entry picks, not confirmed wagers. Binary metrics condition on no tie; voids excluded.")
        seen, binary, multiclass, market_samples, paired_samples, clvs = set(), [], [], [], [], []
        for prop_id, payload, status, value, saved_run, saved_entries, created_at, settled_at in rows:
            prediction = json.loads(payload)
            if (as_of is not None and timestamp(created_at) > now) or (run_id and saved_run != run_id) or (model_version and prediction["model_version"] != model_version):
                continue
            if league and prediction["prop"]["league"] != league:
                continue
            if scope == "selected" and not any(prop_id == p["prop"]["prop_id"]
                                              for e in json.loads(saved_entries) for p in e["picks"]):
                continue
            report["stored_predictions"] += 1
            if prop_id in seen:
                continue
            seen.add(prop_id)
            clv = closing_value(prediction, quotes, as_of=now)
            if clv:
                clvs.append(clv["probability_clv"])
            if as_of is not None and settled_at and timestamp(settled_at) > now:
                status = None
            if status is None:
                report["pending"] += 1
                continue
            if status == "void":
                report["voids"] += 1
                continue
            line = prediction["prop"]["line"]
            actual_side = "push" if value == line else "more" if value > line else "less"
            multiclass.append(sum((prediction[f"p_{side}"] - int(side == actual_side)) ** 2
                                  for side in ("more", "less", "push")))
            if actual_side == "push":
                report["pushes"] += 1
                continue
            won = actual_side == prediction["side"]
            report["wins" if won else "losses"] += 1
            binary.append((prediction["conditional_probability"], int(won)))
            if prediction.get("market_comparison"):
                market_samples.append((prediction["market_comparison"]["probability"], int(won)))
                paired_samples.append((prediction["conditional_probability"], int(won)))
        report["unique_props"] = len(seen)
        report["scored"] = len(binary)
        if binary:
            report["hit_rate"] = report["wins"] / len(binary)
        if multiclass:
            report["multiclass_brier_score"] = sum(multiclass) / len(multiclass)
        metrics = probability_metrics(binary)
        report.update({key: value for key, value in metrics.items() if key != "count"})
        report["market_comparison"] = dict(paired_count=len(market_samples),
                                            model=probability_metrics(paired_samples),
                                            market=probability_metrics(market_samples))
        report["clv"] = dict(count=len(clvs), mean_probability_clv=sum(clvs)/len(clvs) if clvs else None)
        return report
