"""The web page in docs/play.html has its own copy of the rules and the observation, in docs/play/snake.js.
This plays the same games with both copies, using the same random numbers, and checks they match.

    python -m pytest tests     needs Node.js
"""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from game.rules import SnakeGame
from rl.env import observe

ROOT = Path(__file__).resolve().parents[1]
GAMES = 20

# Plays GAMES games in JavaScript and prints one line per move.
SCRIPT = """
import { makeGame, observe, randomGenerator } from "./docs/play/snake.js";
for (let seed = 0; seed < %d; seed++) {
  const game = makeGame(12, randomGenerator(seed));
  for (let step = 0; !game.over; step++) {
    // Head for the apple by a legal move, with some variety; a few games end by crashing on purpose
    const legal = game.legalMoves(), [row, col] = [Math.floor(game.apple / 12), game.apple %% 12];
    const away = a => {
      const cell = game.neighbours[game.body[0]][a];
      return Math.abs(Math.floor(cell / 12) - row) + Math.abs(cell %% 12 - col) + ((a + step + seed) %% 3) * 0.6;
    };
    let action = [0, 1, 2, 3].filter(a => legal[a]).sort((a, b) => away(a) - away(b))[0];
    if (seed %% 5 === 4 && game.score === 8) action = [0, 1, 2, 3].find(a => game.neighbours[game.body[0]][a] < 0) ?? action;
    game.step(action);
    console.log(JSON.stringify([seed, action, game.apple, game.body, game.outcome, Array.from(observe(game))]));
  }
}
""" % GAMES


class Mulberry32:
    """The same random numbers as randomGenerator() in snake.js."""

    def __init__(self, seed):
        self.a = seed & 0xFFFFFFFF

    def random(self):
        m = 0xFFFFFFFF
        self.a = (self.a + 0x6D2B79F5) & m
        t = self.a
        t = ((t ^ (t >> 15)) * (t | 1)) & m
        t ^= (t + (((t ^ (t >> 7)) * (t | 61)) & m)) & m
        return ((t ^ (t >> 14)) & m) / 4294967296

    def randrange(self, n):
        return int(self.random() * n)

    def choice(self, items):
        return items[self.randrange(len(items))]


@pytest.mark.skipif(not shutil.which("node"), reason="needs Node.js")
def test_web_rules_match_the_game():
    lines = subprocess.run(["node", "--input-type=module", "-e", SCRIPT], cwd=ROOT,
                           capture_output=True, text=True, check=True).stdout.splitlines()
    games = {}
    for seed, action, apple, body, outcome, seen in map(json.loads, lines):
        if seed not in games:
            games[seed] = SnakeGame(12, starve_limit=288)
            games[seed].rng = Mulberry32(seed)
            games[seed].reset()
        game = games[seed]
        game.step(action)
        assert (game.apple, list(game.body), game.outcome) == (apple, body, outcome)
        assert np.allclose(observe(game).ravel(), seen, atol=1e-6)
    assert len(games) == GAMES and all(g.over for g in games.values())
