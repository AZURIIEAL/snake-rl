# The Snake game

A Snake game on a 12x12 grid. You can play it yourself, watch a bot play it, or use its rules to train an agent.

Run these from the project folder (the one above this), with the virtual environment active:

```
python -m game.play                    play it yourself
python -m game.play --player greedy    watch a bot that chases the apple
python -m game.play --player random    watch random moves
python -m game.play --player ai        watch the trained agent
```

| Key | Action |
|---|---|
| Arrows or WASD | Steer |
| Space | Pause, or play again after a game ends |
| `+` / `-` | Change speed |
| R | Restart |
| Esc | Quit |

## How the game works

- The snake starts 3 cells long, in the middle, facing right.
- Each move, the head advances one cell and the tail follows.
- Eating an apple scores 1 point and makes the snake one cell longer. A new apple appears on a random empty cell.
- Moving onto the cell the tail is about to leave is allowed.

A game ends in one of four ways:

| Outcome | What happened |
|---|---|
| `crashed` | The snake hit a wall or itself |
| `trapped` | No legal moves are left, so the game ends without waiting for the crash |
| `starved` | 288 moves passed without an apple. This applies only to bots and training, and stops them circling forever |
| `won` | The snake fills the board (141 apples) |

## Architecture

The game is split so that the rules know nothing about graphics. Training needs thousands of moves a second, so it uses the rules alone and never opens a window.

```
        play.py                      rl/  (training)
  window, keyboard, timing               |
      |            |                     |
      v            v                     |
   view.py      rules.py  <--------------+
   graphics     game logic
```

| File | Job | Main contents |
|---|---|---|
| `rules.py` | Decides what happens | `SnakeGame`, `make_game()` |
| `view.py` | Draws it | `View` |
| `play.py` | Runs it: reads keys, keeps time, picks the player | `main()`, `make_player()` |

`view.py` reads the game's state but never changes it. `play.py` imports from `rl/` only when you watch the trained agent.

## Design patterns

### Model-View-Controller

`rules.py` is the model, `view.py` the view and `play.py` the controller. You can restyle the game without touching the rules, or change the rules without touching the graphics.

### Strategy

Every bot is a function that takes a game and returns a move. `make_player()` picks which function to use, so the main loop treats the greedy bot, random bot and trained agent the same way.

### Game loop

The loop aims for 60 frames a second, but the snake makes only 7 moves a second (12 for bots). The view slides the snake between cells on the frames in between, which is why it moves smoothly.

## What happens each frame

1. **Read input.** Up to two turns are queued, so quick key presses aren't lost. Reversing is ignored.
2. **Add up time.** Once enough has passed, the game makes a move by calling `game.step(action)`.
3. **Draw.** The view gets the snake's previous and current positions, and how far it is between them (0 to 1).

## Inside each file

### rules.py

Cells are numbered 0 to 143, left to right and top to bottom. Moves are `0` up, `1` right, `2` down and `3` left.

| Field | Meaning |
|---|---|
| `body` | The snake's cells, head first |
| `occupied` | The same cells as a set, for fast collision checks |
| `neighbours` | For each cell, where each move leads (`-1` is a wall), worked out once at the start |
| `apple`, `score`, `moves` | Current apple cell, apples eaten, moves made |
| `over`, `outcome` | Whether the game has ended, and how |

| Method | What it does |
|---|---|
| `reset()` | Starts a new game |
| `legal_moves()` | Returns four true/false values, one per move |
| `step(action)` | Makes one move and returns `True` if an apple was eaten |

The rules can be used without a window:

```python
from game.rules import make_game

game = make_game(seed=1)      # the same seed gives the same apples for the same moves
while not game.over:
    action = game.legal_moves().index(True)
    game.step(action)
print(game.score, game.outcome)
```

### view.py

Each frame is drawn in layers: background, score, apple, snake, particles, then any message. Everything is drawn at double size and shrunk, which smooths the edges.

The snake's shape is built in `_snake_shape()`:

1. Join the cell centres into a path.
2. Round off the corners.
3. Add a wave, so the body slithers.
4. Set the thickness: slim neck, pointed tail, and a bulge for each swallowed apple.

The wiggle is only visual. Collisions always use the grid.

### play.py

`main()` reads the command-line options, opens the window and runs the loop. The `--screenshot` option saves a picture without opening a window, which helps when checking graphics changes.

## Making changes

| To change | Edit |
|---|---|
| Colours, cell size | The constants at the top of `view.py` |
| Wiggle width or speed | `0.14` or `3.0` in `_snake_shape()` in `view.py` |
| Default speed | `speed = ...` in `main()` in `play.py` |
| Rules | `step()` in `rules.py`. This also changes training, so retrain the agent afterwards |
| Add a bot | Add its name to the `--player` choices and the label list in `main()`, and return its function from `make_player()` |
