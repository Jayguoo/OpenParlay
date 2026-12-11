from dataclasses import dataclass

from .domain import number, required_text


@dataclass(frozen=True)
class PayoutTable:
    name: str
    size: int
    gross_multipliers: dict

    def __post_init__(self):
        required_text(self.name, "payout name")
        if type(self.size) is not int or self.size not in range(2, 7):
            raise ValueError("Payout size must be 2-6")
        expected = {f"{wins},{pushes}" for wins in range(self.size+1)
                    for pushes in range(self.size-wins+1)}
        if not isinstance(self.gross_multipliers, dict) or set(self.gross_multipliers) != expected:
            raise ValueError("Payout table must specify every wins,pushes combination; remaining legs are losses")
        values = {key: number(value) for key, value in self.gross_multipliers.items()}
        if any(value < 0 for value in values.values()):
            raise ValueError("Payout multipliers cannot be negative")
        object.__setattr__(self, "gross_multipliers", values)

    def to_dict(self):
        return dict(name=self.name, size=self.size, gross_multipliers=self.gross_multipliers)

    def expected_from(self, distribution):
        return sum(chance*self.gross_multipliers[f"{wins},{pushes}"]
                   for (wins, pushes), chance in distribution.items()) - 1

    def expected_return(self, predictions):
        if len(predictions) != self.size:
            raise ValueError("Payout size does not match entry size")
        distribution = {(0, 0): 1.0}
        for pick in predictions:
            next_distribution = {}
            for (wins, pushes), weight in distribution.items():
                for dw, dp, chance in ((1, 0, pick.probability), (0, 1, pick.p_push),
                                       (0, 0, 1-pick.probability-pick.p_push)):
                    key = (wins+dw, pushes+dp)
                    next_distribution[key] = next_distribution.get(key, 0) + weight*chance
            distribution = next_distribution
        return self.expected_from(distribution)
