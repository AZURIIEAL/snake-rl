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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", help="trained run to test; leave out for random moves")
    parser.add_argument("--games", type=int, default=100)
    args = parser.parse_args()

    # Seeds far away from the ones used in training
    games = [make_game(seed=1_000_000 + i) for i in range(args.games)]
    model = None
    if args.run:
        from sb3_contrib import MaskablePPO
        model = MaskablePPO.load(Path(__file__).resolve().parents[1] / "models" / args.run / "latest.zip")

    rng = random.Random(0)
    while playing := [g for g in games if not g.over]:
        masks = np.array([g.legal_moves() for g in playing])
        if model:
            actions, _ = model.predict(np.stack([observe(g) for g in playing]),
                                       action_masks=masks, deterministic=True)
        else:
            actions = [rng.choice(np.flatnonzero(m).tolist()) for m in masks]
        for game, action in zip(playing, actions):
            game.step(int(action))

    scores = [g.score for g in games]
    print(f"{args.run or 'random'}: {args.games} games")
    print(f"  apples: average {statistics.mean(scores):.2f}, median {statistics.median(scores):g}, "
          f"worst {min(scores)}, best {max(scores)}")
    print(f"  endings: {dict(Counter(g.outcome for g in games))}")


if __name__ == "__main__":
    main()
