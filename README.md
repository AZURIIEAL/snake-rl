# snake-rl

Training an agent to play Snake with reinforcement learning. The agent uses MaskablePPO from Stable-Baselines3, and the game is written in Python with pygame.

![The trained agent playing Snake: it eats 42 apples in 420 moves, and the apple counter and progress bar go up as it does.](docs/diagrams/hero.svg)

## Results

Scores over 100 new games, in apples eaten. Filling the board takes 141.

| Player | Average | Best |
|---|---|---|
| Random legal moves | 2.9 | 12 |
| After 5 million moves (16 minutes) | 32.1 | 60 |
| After 15 million moves (49 minutes) | 60.3 | 114 |

Training ran on an RTX 3050. Every test game ended with the snake trapped by its own body, and the average levelled off at around 55 by the end of training. The trained agent isn't in the repo, since `models/` is excluded.

## Setup

Needs Python 3.13. These commands are for Windows PowerShell, and install the PyTorch build for NVIDIA GPUs.

```
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Commands

```
python -m game.play                      play it yourself
python -m game.play --player greedy      watch a simple bot
python -m rl.train                       start training (5 million moves)
python -m rl.train --watch               train with a window showing the snake learn
python -m rl.train --resume              continue a stopped run
python -m rl.evaluate --run snake        score the agent over 100 games
python -m game.play --player ai          watch the trained agent
tensorboard --logdir logs                view training graphs
```

## How the agent learns

| | |
|---|---|
| Sees | The 12x12 grid as five layers: body, when each body cell will clear, head, tail, apple |
| Does | Up, right, down or left. Illegal moves are blocked |
| Reward | +1 for an apple, -1 for dying |
| Network | Three convolutional layers and one fully connected layer |

### How it picks a move

Every move, the grid becomes 5 layers of 12 x 12, or 720 numbers. The network has two outputs:

- The **policy head** gives a probability for each move. Blocked moves get 0, and the agent takes the most likely move.
- The **value head** gives one number for how good the position is: roughly how many more apples the agent expects to eat, with apples further in the future counting for less. It's used only in training, to judge whether a move turned out better or worse than expected.

![The grid is split into five layers, flattened into 720 numbers and passed through the network. The policy head gives a probability for up, right, down and left, and the agent goes the most likely way. The value head gives a score for the position.](docs/diagrams/decision.svg)

These are real positions from one game, with the probabilities and values the trained agent gave.

## Workflow

### From training to a playing agent

![rl.train writes latest.zip, step files and logs. rl.evaluate and game.play read latest.zip, and tensorboard reads the logs.](docs/diagrams/pipeline.svg)

Dashed yellow boxes are files. Pressing Ctrl+C during training saves `latest.zip` before exiting.

### The training loop

One iteration is 16,384 moves (128 games x 128 moves each), so 5 million moves takes 306 iterations.

![Each iteration saves if due, collects moves, judges them, logs and learns, then repeats until the target is reached.](docs/diagrams/training-loop.svg)

### One move

This is what happens inside **Collect**, for each of the 128 games.

![MaskablePPO asks SnakeVecEnv for the legal moves, picks one, and gets back the new grid and reward. SnakeVecEnv passes each step to SnakeGame.](docs/diagrams/one-move.svg)

### Watching it learn

With `--watch`, training opens the game window as a separate program. The two share one file, so a slow or closed window doesn't hold up training.

![The training program writes live.pt. The window program checks it every second and plays with the newest agent.](docs/diagrams/watching.svg)

## The network

![The grid passes through three convolutional layers and a fully connected layer, which feed the policy and value outputs.](docs/diagrams/network.svg)

The moves shown come from the greedy bot, as there is no trained agent yet.

Both outputs share the same layers, about 2.4 million weights in total. The value is used only in training, to judge how well a move turned out.

### What a conv filter does

A filter is a 3 x 3 grid of weights for each of the 5 layers. It slides over the board one position at a time. At each position it multiplies what it sees by its weights, adds everything up, and sets negative results to 0. Doing that at every position makes a new 12 x 12 layer that's bright wherever the filter's pattern appears.

![A 3 x 3 window slides over all five layers at once. At each position the window's contents are multiplied by the filter's weights and added up, then ReLU sets negatives to 0, filling in one cell of the output layer.](docs/diagrams/conv.svg)

Nobody chose these weights. Training adjusted them until the filters picked out patterns that help the agent decide its moves.

### How the value head learns, and teaches the policy head

After a batch of games, PPO looks back at each move and compares the value head's guess with what actually happened next. That gives a target for what the move was really worth.

- **Value head**: its guess is moved towards the target, so it guesses better next time.
- **Policy head**: if the target beat the guess, the move it made becomes more likely in that position; if not, less likely.

![Two real moves. In the first, the value head guessed 3.5 and the move turned out to be worth 5.0, so the move becomes more likely. In the second it guessed 7.0, but the snake was trapped 10 moves later and the target was 3.2, so the move becomes less likely.](docs/diagrams/learning.svg)

## Code structure

```
game/            the game; see game/README.md
  rules.py       game logic
  view.py        graphics
  play.py        play it or watch a bot
rl/              training
  env.py         connects the game to Stable-Baselines3
  network.py     the neural network
  train.py       trains the agent
  live.py        shows the agent playing while it trains
  evaluate.py    scores the agent
docs/            pictures for this page
  make_diagrams.py  redraws the animated diagrams
models/          saved agents (created by training, not in git)
logs/            training graphs (created by training, not in git)
```

### What depends on what

![train.py and evaluate.py import env.py, which imports rules.py. play.py imports view.py and rules.py, and the training code only when needed.](docs/diagrams/dependencies.svg)

`rules.py` imports nothing from the rest of the project.

## Design principles

| Principle | In this project | Why |
|---|---|---|
| One source of truth | Playing, training and scoring all use `rules.py` | The agent trains on the same game you watch |
| Rules separate from graphics | `rules.py` doesn't know about pygame | Training runs fast, with no window |
| Same view everywhere | Training, scoring and watching share one function for what the agent sees | The agent always gets its input in the form it was trained on |
| Load only what's needed | `play.py` imports PyTorch only for the AI | Playing it yourself starts quickly |
| Block illegal moves | The agent can't choose a wall or its own body | No training time is spent learning the obvious |
| Safe saves | Agents are saved under a temporary name, then swapped in | A crash can't corrupt a saved agent |
| Fair scoring | Scoring games use fixed seeds, different from the training ones | Scores can be compared between agents |

### Design patterns

| Pattern | Where | What it does |
|---|---|---|
| Model-View-Controller | `rules.py`, `view.py`, `play.py` | Splits the game into logic, graphics and control |
| Strategy | `make_player()` in `play.py` | Each bot is a function from game to move, so they're interchangeable |
| Adapter | `SnakeVecEnv` in `env.py` | Makes the game look like an environment Stable-Baselines3 understands |
| Observer | `Progress` in `train.py` | Stable-Baselines3 calls it during training, to log and save |

[game/README.md](game/README.md) covers the game's own design in more detail.
