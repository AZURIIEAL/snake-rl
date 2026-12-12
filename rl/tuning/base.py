"""The interface every tuning strategy follows."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

from rl.agent import Settings

STRATEGIES = {}


def register(name):
    """Class decorator that makes a strategy available to `python -m rl.tune`."""
    def add(cls):
        cls.name = name
        STRATEGIES[name] = cls
        return cls
    return add


@dataclass
class Outcome:
    settings: Settings  # the best settings found
    agent: Path         # a fully trained agent that uses them


class Strategy(ABC):
    name = None

    def __init__(self, config):
        """`config` is the strategy's settings file, already read into a dict."""
        self.config = config

    @abstractmethod
    def run(self, trainer, study):
        """Search for good settings and return an Outcome.

        trainer: makes, trains, scores and saves agents (see trainer.py)
        study:   records results, so that a stopped search can carry on (see study.py)
        """
