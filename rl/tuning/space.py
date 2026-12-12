"""The range each setting may take, and how to make random changes to settings.

Changes are made on a scale where equal steps mean similar-sized effects:
  - learning rate and entropy: their logarithm, so 1e-4 -> 2e-4 is as big a step as 1e-3 -> 2e-3
  - gamma: the logarithm of how far ahead it looks, 1 / (1 - gamma). So 0.99 -> 0.995
    (100 -> 200 moves) is as big a step as 0.995 -> 0.9975 (200 -> 400 moves)
"""

import math
from dataclasses import asdict

from rl.agent import Settings


def _to_scale(name, value):
    return math.log(1 / (1 - value)) if name == "gamma" else math.log(value)


def _from_scale(name, value):
    return 1 - 1 / math.exp(value) if name == "gamma" else math.exp(value)


class SearchSpace:
    def __init__(self, ranges):
        """ranges: {"gamma": [low, high], ...} for every setting in Settings."""
        missing = set(asdict(Settings())) - set(ranges)
        if missing:
            raise SystemExit(f"Missing ranges for: {', '.join(sorted(missing))}")
        self.ranges = {name: (_to_scale(name, low), _to_scale(name, high))
                       for name, (low, high) in ranges.items()}

    def _settings(self, scaled):
        values = {}
        for name, value in scaled.items():
            low, high = self.ranges[name]
            values[name] = float(f"{_from_scale(name, min(high, max(low, value))):.5g}")
        return Settings(**values)

    def _scaled(self, settings):
        return {name: _to_scale(name, value) for name, value in asdict(settings).items()}

    def random(self, rng):
        return self._settings({name: rng.uniform(low, high) for name, (low, high) in self.ranges.items()})

    def crossover(self, rng, a, b):
        """Each setting comes from one parent or the other."""
        a, b = asdict(a), asdict(b)
        return Settings(**{name: rng.choice((a[name], b[name])) for name in a})

    def mutate(self, rng, settings, strength):
        """Nudge every setting by a random amount. strength 0.25 means roughly +/-25%."""
        scaled = self._scaled(settings)
        return self._settings({name: value + rng.gauss(0, strength) for name, value in scaled.items()})

    def perturb(self, rng, settings, factors):
        """Multiply each setting by one of `factors`, e.g. 0.8 or 1.2. For gamma, how far it
        looks ahead is multiplied, so 0.99 (100 moves) becomes 0.9875 or 0.99167 (80 or 120)."""
        scaled = self._scaled(settings)
        return self._settings({name: value + math.log(rng.choice(factors)) for name, value in scaled.items()})
