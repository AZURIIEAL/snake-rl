// The rules of Snake and what the agent sees: a copy of game/rules.py and write_observation in rl/env.py.
// tests/test_web.py checks that the two copies play the same games.
// Cells are numbered 0 .. size*size-1 (row * size + column). Actions: 0 = up, 1 = right, 2 = down, 3 = left.

export const UP = 0, RIGHT = 1, DOWN = 2, LEFT = 3;
export const CHANNELS = 5;

// A small seeded random number generator (mulberry32), so a game can be replayed.
export function randomGenerator(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export class SnakeGame {
  // starveLimit: end the game after this many moves without an apple.
  constructor(size = 12, random = Math.random, starveLimit = null) {
    this.size = size;
    this.random = random;
    this.starveLimit = starveLimit;
    // neighbours[cell][action] is the cell you land on, or -1 for a wall
    this.neighbours = [];
    for (let cell = 0; cell < size * size; cell++) {
      const row = Math.floor(cell / size), col = cell % size;
      this.neighbours.push([
        row > 0 ? cell - size : -1,
        col < size - 1 ? cell + 1 : -1,
        row < size - 1 ? cell + size : -1,
        col > 0 ? cell - 1 : -1,
      ]);
    }
    this.reset();
  }

  reset() {
    const middle = Math.floor(this.size / 2) * this.size + Math.floor(this.size / 2);
    this.body = [middle, middle - 1, middle - 2];  // head is first
    this.occupied = new Set(this.body);
    this.score = 0;
    this.moves = 0;
    this.hungryFor = 0;
    this.over = false;
    this.outcome = null;  // "crashed", "trapped", "starved" or "won"
    this.placeApple();
  }

  randomCell(count) {
    return Math.floor(this.random() * count);
  }

  placeApple() {
    const cells = this.size * this.size;
    if (this.body.length * 2 < cells) {
      do this.apple = this.randomCell(cells); while (this.occupied.has(this.apple));
      return;
    }
    const free = [];
    for (let c = 0; c < cells; c++) if (!this.occupied.has(c)) free.push(c);
    this.apple = free[this.randomCell(free.length)];
  }

  // Four booleans. Moving onto the tail is fine, since the tail moves away.
  legalMoves() {
    const tail = this.body[this.body.length - 1];
    return this.neighbours[this.body[0]].map(cell => cell >= 0 && (!this.occupied.has(cell) || cell === tail));
  }

  end(outcome) {
    this.over = true;
    this.outcome = outcome;
  }

  // Make one move. Returns true if an apple was eaten.
  step(action) {
    const target = this.neighbours[this.body[0]][action];
    const tail = this.body[this.body.length - 1];
    if (target < 0 || (this.occupied.has(target) && target !== tail)) {
      this.end("crashed");
      return false;
    }
    this.moves++;
    const ate = target === this.apple;
    if (!ate) this.occupied.delete(this.body.pop());
    this.body.unshift(target);
    this.occupied.add(target);

    if (ate) {
      this.score++;
      this.hungryFor = 0;
      if (this.body.length === this.size * this.size) {
        this.end("won");
        return true;
      }
      this.placeApple();
    } else {
      this.hungryFor++;
    }
    if (!this.legalMoves().some(Boolean)) this.end("trapped");
    else if (this.starveLimit && this.hungryFor >= this.starveLimit) this.end("starved");
    return ate;
  }
}

// A game with the time limit used for the agent in training.
export function makeGame(size = 12, random = Math.random) {
  return new SnakeGame(size, random, 2 * size * size);
}

// What the agent sees: five size x size layers, flattened.
export function observe(game) {
  const area = game.size * game.size, out = new Float32Array(CHANNELS * area);
  const length = game.body.length;
  game.body.forEach((cell, i) => {
    out[cell] = 1;                                        // body
    out[area + cell] = (length - i) / area;               // moves until each cell frees up
  });
  out[2 * area + game.body[0]] = 1;                       // head
  out[3 * area + game.body[length - 1]] = 1;              // tail
  if (game.outcome !== "won") out[4 * area + game.apple] = 1;  // apple
  return out;
}
