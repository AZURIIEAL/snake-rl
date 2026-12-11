# snake-rl

Training an agent to play Snake with reinforcement learning. The agent uses MaskablePPO from Stable-Baselines3, and the game is written in Python with pygame.

![The Snake game](docs/screenshot.png)

The full training run hasn't been done yet, so no trained agent is included.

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

## Layout

```
game/            the game; see game/README.md
  rules.py       game logic
  view.py        graphics
  play.py        play it or watch a bot
rl/              training
  env.py         connects the game to Stable-Baselines3
  network.py     the neural network
  train.py       trains the agent
  evaluate.py    scores the agent
models/          saved agents (created by training, not in git)
logs/            training graphs (created by training, not in git)
```
