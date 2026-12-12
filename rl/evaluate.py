"""Score a player over 100 fresh games.

    python -m rl.evaluate               random (but legal) moves: the score to beat
    python -m rl.evaluate --run snake   the trained agent
"""

import argparse
import random
import statistics
from collections import Counter
from pathlib import Path

import numpy as np

from game.rules import make_game
from rl.env import observe

# Training uses seeds 0 and up. These two sets are kept apart from training and each other:
# tuning picks winners on the validation games, and final results use the test games.
TEST_SEEDS = range(1_000_000, 1_000_100)
VALIDATION_SEEDS = range(2_000_000, 2_000_100)


def play(choose, seeds):
    """Plays one game per seed, all at once. `choose` picks moves for a list of games."""
    games = [make_game(seed=seed) for seed in seeds]
    while playing := [g for g in games if not g.over]:
        for game, action in zip(playing, choose(playing)):
            game.step(int(action))
    return games


def model_player(model):
    def choose(games):
        actions, _ = model.predict(np.stack([observe(g) for g in games]),
                                   action_masks=np.array([g.legal_moves() for g in games]),
                                   deterministic=True)
        return actions
    return choose


def random_player(seed=0):
    rng = random.Random(seed)
    return lambda games: [rng.choice([a for a, ok in enumerate(g.legal_moves()) if ok]) for g in games]


def score_model(model, seeds=TEST_SEEDS):
    """Average apples per game."""
    return statistics.mean(g.score for g in play(model_player(model), seeds))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", help="trained run to test; leave out for random moves")
    parser.add_argument("--games", type=int, default=100)
    args = parser.parse_args()

    if args.run:
        from sb3_contrib import MaskablePPO
        model = MaskablePPO.load(Path(__file__).resolve().parents[1] / "models" / args.run / "latest.zip")
        player = model_player(model)
    else:
        player = random_player()
    games = play(player, range(TEST_SEEDS.start, TEST_SEEDS.start + args.games))

    scores = [g.score for g in games]
    print(f"{args.run or 'random'}: {args.games} games")
    print(f"  apples: average {statistics.mean(scores):.2f}, median {statistics.median(scores):g}, "
          f"worst {min(scores)}, best {max(scores)}")
    print(f"  endings: {dict(Counter(g.outcome for g in games))}")


if __name__ == "__main__":
    main()
