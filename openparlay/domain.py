from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from math import isfinite


LEAGUES = {"MLB", "NBA", "NFL"}


def timestamp(value):
    try:
        result = value if isinstance(value, datetime) else datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (AttributeError, TypeError, ValueError) as error:
        raise ValueError(f"Invalid timestamp: {value!r}") from error
    if result.tzinfo is None or result.utcoffset() is None:
        raise ValueError("Timestamps must include a timezone")
    return result.astimezone(timezone.utc)


def number(value):
    if isinstance(value, bool):
        raise ValueError("Expected a finite number, received a boolean")
    try:
        result = float(value)
    except (ValueError, TypeError) as error:
        raise ValueError(f"Invalid number: {value!r}") from error
    if not isfinite(result):
        raise ValueError("Numbers must be finite")
    return result


def required_text(value, field):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a nonempty string")
    return value.strip()


@dataclass(frozen=True)
class Prop:
    prop_id: str
    player_id: str
    player_name: str
    league: str
    team: str
    game_id: str
    market: str
    line: float
    start_time: datetime
    observed_at: datetime
    odds_type: str = "standard"
    status: str = "pre_game"
    is_promo: bool = False

    def __post_init__(self):
        for field in ("prop_id", "player_id", "player_name", "league", "team", "game_id", "market",
                      "odds_type", "status"):
            object.__setattr__(self, field, required_text(getattr(self, field), field))
        if self.league not in LEAGUES:
            raise ValueError(f"Unsupported league: {self.league}")
        if type(self.is_promo) is not bool:
            raise ValueError("is_promo must be a boolean")
        object.__setattr__(self, "line", number(self.line))
        object.__setattr__(self, "start_time", timestamp(self.start_time))
        object.__setattr__(self, "observed_at", timestamp(self.observed_at))

    def to_dict(self):
        return {**asdict(self), "start_time": self.start_time.isoformat(),
                "observed_at": self.observed_at.isoformat()}


@dataclass(frozen=True)
class History:
    player_id: str
    league: str
    market: str
    game_id: str
    completed_at: datetime
    value: float
    available_at: datetime | None = None
    team: str | None = None

    def __post_init__(self):
        for field in ("player_id", "league", "market", "game_id"):
            object.__setattr__(self, field, required_text(getattr(self, field), field))
        if self.league not in LEAGUES:
            raise ValueError(f"Unsupported league: {self.league}")
        object.__setattr__(self, "completed_at", timestamp(self.completed_at))
        object.__setattr__(self, "value", number(self.value))
        if self.available_at is not None:
            object.__setattr__(self, "available_at", timestamp(self.available_at))
            if self.available_at < self.completed_at:
                raise ValueError("available_at cannot precede completed_at")


@dataclass(frozen=True)
class Prediction:
    prop: Prop
    mean: float
    p_more: float
    p_less: float
    p_push: float
    sample_size: int
    trained_through: datetime
    model_version: str = "empirical-laplace-v1"
    selected_side: str | None = None
    market_comparison: dict | None = None
    effective_sample_size: float | None = None

    @classmethod
    def from_dict(cls, data):
        return cls(Prop(**data["prop"]), data["mean"], data["p_more"], data["p_less"], data["p_push"],
                   data["sample_size"], timestamp(data["trained_through"]), data["model_version"], data["side"],
                   data["market_comparison"], data.get("effective_sample_size"))

    @property
    def side(self):
        if self.selected_side is not None:
            return self.selected_side
        return "more" if self.p_more >= self.p_less else "less"

    @property
    def probability(self):
        return self.p_more if self.side == "more" else self.p_less

    @property
    def conditional_probability(self):
        return self.probability / (1 - self.p_push)

    def to_dict(self):
        return {"prop": self.prop.to_dict(), "mean": self.mean, "p_more": self.p_more,
                "p_less": self.p_less, "p_push": self.p_push, "side": self.side,
                "probability": self.probability, "conditional_probability": self.conditional_probability,
                "sample_size": self.sample_size, "trained_through": self.trained_through.isoformat(),
                "effective_sample_size": self.effective_sample_size or self.sample_size,
                "model_version": self.model_version, "market_comparison": self.market_comparison}
