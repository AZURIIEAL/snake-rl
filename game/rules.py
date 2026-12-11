"""The rules of Snake, with no graphics. Used by both training and the viewer.

Cells are numbered 0 .. size*size-1 (row * size + column).
Actions: 0 = up, 1 = right, 2 = down, 3 = left.
"""

import random
from collections import deque

UP, RIGHT, DOWN, LEFT = range(4)


class SnakeGame:
    def __init__(self, size=12, seed=None, starve_limit=None):
        """starve_limit: end the game after this many moves without an apple."""
        self.size = size
        self.starve_limit = starve_limit
        self.rng = random.Random(seed)
        # neighbours[cell][action] is the cell you land on, or -1 for a wall
        self.neighbours = []
        for cell in range(size * size):
            row, col = divmod(cell, size)
            self.neighbours.append((
                cell - size if row > 0 else -1,
                cell + 1 if col < size - 1 else -1,
                cell + size if row < size - 1 else -1,
                cell - 1 if col > 0 else -1,
            ))
        self.reset()

    def reset(self):
        middle = (self.size // 2) * self.size + self.size // 2
        self.body = deque([middle, middle - 1, middle - 2])  # head is first
        self.occupied = set(self.body)
        self.score = 0
        self.moves = 0
        self.hungry_for = 0
        self.over = False
        self.outcome = None  # "crashed", "trapped", "starved" or "won"
        self._place_apple()

    def _place_apple(self):
        cells = self.size * self.size
        if len(self.body) * 2 < cells:
            while True:
                self.apple = self.rng.randrange(cells)
                if self.apple not in self.occupied:
                    return
        free = [c for c in range(cells) if c not in self.occupied]
        self.apple = self.rng.choice(free)

    def legal_moves(self):
        """Four booleans. Moving onto the tail is fine, since the tail moves away."""
        tail = self.body[-1]
        return [
            cell >= 0 and (cell not in self.occupied or cell == tail)
            for cell in self.neighbours[self.body[0]]
        ]

    def _end(self, outcome):
        self.over = True
        self.outcome = outcome

    def step(self, action):
        """Make one move. Returns True if an apple was eaten."""
        assert not self.over, "call reset() first"
        target = self.neighbours[self.body[0]][action]
        if target < 0 or (target in self.occupied and target != self.body[-1]):
            self._end("crashed")
            return False

        self.moves += 1
        ate = target == self.apple
        if not ate:
            self.occupied.discard(self.body.pop())
        self.body.appendleft(target)
        self.occupied.add(target)

        if ate:
            self.score += 1
            self.hungry_for = 0
            if len(self.body) == self.size * self.size:
                self._end("won")
                return True
            self._place_apple()
        else:
            self.hungry_for += 1

        if not any(self.legal_moves()):
            self._end("trapped")
        elif self.starve_limit and self.hungry_for >= self.starve_limit:
            self._end("starved")
        return ate


def make_game(size=12, seed=None):
    """A game with the time limit used for bots and training."""
    return SnakeGame(size, seed, starve_limit=2 * size * size)
