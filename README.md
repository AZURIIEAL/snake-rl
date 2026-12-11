# snake-rl

Training an agent to play Snake with reinforcement learning. The agent uses MaskablePPO from Stable-Baselines3, and the game is written in Python with pygame.

![The Snake game](docs/screenshot.png)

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
