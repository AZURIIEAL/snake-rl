# snake-rl

Training an agent to play Snake with reinforcement learning. The agent uses MaskablePPO from Stable-Baselines3, and the game is written in Python with pygame. A genetic algorithm searches for a better gamma, the setting for how far ahead the agent plans.

![The trained agent playing Snake: it eats 42 apples in 420 moves, and the apple counter and progress bar go up as it does.](docs/diagrams/hero.svg)

**[Watch it play in your browser](https://azuriieal.github.io/snake-rl/play.html)**: the trained network picks every move live, with nothing to install. You can also take over and play yourself.

## Results

Scores over 100 new games, in apples eaten. Filling the board takes 141.

| Player | Average | Best |
|---|---|---|
| Random legal moves | 2.9 | 12 |
| After 5 million moves (16 minutes) | 32.1 | 60 |
| After 15 million moves (49 minutes) | 60.3 | 114 |
| After 15 million moves, gamma tuned to 0.999 | 116.9 | 141 |
| After 30 million moves, gamma 0.999 (1 hour 15 minutes) | **132.4** | **141** |

Training ran on an RTX 3050. With the first settings, every test game ended with the snake trapped by its own body, and the average levelled off at around 55 by the end of training. Raising gamma, so the agent plans further ahead, fixed most of that: the tuned agent fills the whole board in 77 of 100 games. Training that agent for another 15 million moves raised it to 92 of 100, with the other 8 ending trapped. See [Finding a better gamma](#finding-a-better-gamma). The trained agents can be [downloaded](#download-the-trained-agents).

## Setup

Needs Python 3.13. These commands are for Windows PowerShell, and install the PyTorch build for NVIDIA GPUs.

```
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Download the trained agents

To skip training, download the best agent (30 MB) from the [v1.0 release](https://github.com/AZURIIEAL/snake-rl/releases/tag/v1.0). Run this in the project folder:

```
mkdir models\snake-999
curl.exe -L "https://github.com/AZURIIEAL/snake-rl/releases/download/v1.0/snake-999.zip" -o models\snake-999\latest.zip
python -m game.play --player ai --run snake-999
```

Don't unzip the file, because the game loads it as it is. The release also has the other agents from the results table and the gamma search. Each one goes in `models\<name>\latest.zip`.

## Commands

```
python -m game.play                      play it yourself
python -m game.play --player greedy      watch a simple bot
python -m rl.train                       start training (5 million moves)
python -m rl.train --watch               train with a window showing the snake learn
python -m rl.train --resume              continue a stopped run
python -m rl.train --run g995 --gamma 0.995   a new run with different settings
python -m rl.tune --strategy grid        search for better settings (also: ga, pbt)
python -m rl.evaluate --run snake        score the agent over 100 games
python -m rl.look_inside                 see what the network's filters learned
python -m game.play --player ai          watch the trained agent
python -m rl.export_web                  update the browser page's network (see below)
python -m pytest tests                   check the browser page's rules match the game's
tensorboard --logdir logs                view training graphs
```

## Playing in the browser

[docs/play.html](docs/play.html) runs the game and the trained network in a web browser, published with GitHub Pages at **[azuriieal.github.io/snake-rl/play.html](https://azuriieal.github.io/snake-rl/play.html)**.

- **The network** is exported from `models/snake-999` to [docs/play/network.onnx](docs/play/network.onnx), a 5 MB file in the ONNX format. The page runs it with [ONNX Runtime Web](https://onnxruntime.ai/docs/tutorials/web/), so nothing is sent to a server. The weights are stored in half precision to halve the download, and the exported network still picks the same move as the original on every move of the test games.
- **The rules and the observation** are copied into JavaScript in [docs/play/snake.js](docs/play/snake.js). `tests/test_web.py` plays the same 20 games with both copies, using the same random numbers, and checks the board and the agent's view match after every move.
- **The graphics** in [docs/play/view.js](docs/play/view.js) are a copy of `game/view.py` that draws on a canvas, so the page looks like the desktop game.
- **Each move** works as in `rl/evaluate.py`: the network scores the four directions, moves into a wall or the body are blocked, and the best-scoring move left is played.

To put a different agent on the page, export it and commit the new `network.onnx`:

```
pip install onnx onnxscript
python -m rl.export_web --run snake-999
```

If you change `game/rules.py` or the observation in `rl/env.py`, change `docs/play/snake.js` to match, and run `python -m pytest tests` (it needs [Node.js](https://nodejs.org)).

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

## Looking inside the network

**[Open the page](https://azuriieal.github.io/snake-rl/look_inside.html)**. It looks inside the trained agent's first convolutional layer with four simple methods, and explains each one for someone new to neural networks:

1. **Read the weights**: draws the 45 weights of each of the 64 filters, and works through one filter's sum by hand.
2. **Activation maps**: shows where each filter fires on a real board.
3. **What excites each filter**: from 27,490 positions in 32 games, the ones where each filter fires hardest.
4. **Switch it off**: zeroes one filter at a time and counts the apples lost.

The agent averaged 65.9 apples in these games. Switching off any one filter cost at most 17 apples, and only 6 filters cost more than luck could explain, so what the agent knows is spread across many filters.

The page is [docs/look_inside.html](docs/look_inside.html), published with GitHub Pages from the `docs/` folder. To redraw it from your own trained agent:

```
python -m rl.look_inside --out docs/look_inside.html
```

The first run plays the games, about 10 minutes on an RTX 3050. The results are saved in `models/`, so later runs redraw the page in a second.

## Finding a better gamma

With the first settings, every test game ended with the snake trapped by its own body. Gamma sets how far ahead the agent plans: at 0.99 a reward counts for about a third as much if it's 100 moves away. A trap is often set long before the snake dies, so the agent may not be looking far enough ahead to avoid it.

The main search uses a **genetic algorithm**. It tunes gamma together with the learning rate and entropy, because the best gamma can depend on the other two. Two simpler strategies are included for comparison. All three follow the same interface, so you pick one with `--strategy`:

```
python -m rl.tune --strategy ga      genetic algorithm (about 6 hours)
python -m rl.tune --strategy grid    try three gamma values (about 2.5 hours)
python -m rl.tune --strategy pbt     population-based training (about 3.5 hours)
```

### Results

All three searches have been run. Each winner was trained for the full 15 million moves and scored on the same 100 test games:

| Search | Gamma found | Average apples | Filled the board | Trapped |
|---|---|---|---|---|
| None (first settings) | 0.99 | 60.3 | 0 | 100 |
| Grid search | **0.999** | **116.9** | **77** | 15 |
| Population-based training | 0.998 | 111.2 | 65 | 34 |
| Genetic algorithm | 0.997 | 93.6 | 31 | 64 |

Games that weren't filled or trapped ended by starving: too many moves without an apple.

All three searches agree that 0.99 was too short-sighted, and every winner set gamma to about 0.997 or higher. The simplest search did best. The genetic algorithm also changed the learning rate (to 0.00094) and the entropy (to 0.0006), and judged its members on short 3-million-move runs. That probably favoured settings that learn quickly early on over settings that end up best.

The grid search's winner was still improving, so it was trained on to 30 million moves with the same settings (`--run snake-999 --resume --steps 30000000`). It then averaged 132.4 apples and filled the board in 92 of 100 test games.

The diagrams below show the real runs.

### How a search runs

1. `rl.tune` reads the strategy's settings file from `configs/tuning/`.
2. The strategy decides which settings to try. It uses the **Trainer** to create, train and score agents, and the **Study** to save each result as soon as it's ready.
3. Agents are scored on 100 validation games, which training never uses.
4. The best agent is scored on a separate set of 100 test games, next to the current agent, and copied to `models/tuned-<study>/`.

If a search stops, running the same command again carries on from the last saved result.

![rl.tune reads a settings file and runs one of three strategies. Each strategy uses the Trainer to make, train and score agents, and the Study to save results to results/<study>/. Finally the best agent is checked on the test games.](docs/diagrams/tuning.svg)

### Genetic algorithm

Each generation has 8 members, and each member trains for a short run of 3 million moves. The best 2 carry over unchanged. The other 6 are children: each takes each setting from one of two good parents, then every setting is nudged at random. After 5 generations, the winner is retrained for the full 15 million moves, because short runs favour settings that learn quickly early on.

![The real run: five generations of eight members. Gold lines carry the best two forward unchanged, and grey lines join each child to its parents. The best validation score rose from 46.3 in generation 1 to 51.4 in generation 3 and stayed there. The winner, retrained for 15 million moves, scored 93.6 on the test games.](docs/diagrams/tuning-ga.svg)

The best score stopped improving after generation 3, and the same two elites led the last three generations, so more generations would probably not have helped.

### Grid search

Trains one full agent for each of gamma 0.995, 0.998 and 0.999, all with the same random seed, and keeps the best. It answers only the gamma question, but the answer is easy to read.

![Three agents with gamma 0.995, 0.998 and 0.999 train one after another. Their validation scores are 93.1, 116.8 and 121.3 apples out of 141, and gamma 0.999 is kept. It scored 116.9 on the test games.](docs/diagrams/tuning-grid.svg)

### Population-based training

Four agents train side by side. After each round of 1 million moves, the weakest copies the strongest agent's brain and settings, then changes each setting by x0.8 or x1.2. Weak settings are dropped part-way through instead of being trained to the end. This is the method DeepMind described in "Population Based Training of Neural Networks" (2017).

![The real run: the validation scores of four agents over 15 rounds, rising from about 20 to about 110 apples. After each round a dashed arrow shows the weakest agent copying the strongest. In round 13 agent1 falls from 124.9 to 17.5, then copies agent2 and recovers. agent1 finishes best at 118.8, and 111.2 on the test games.](docs/diagrams/tuning-pbt.svg)

PBT also shows how unsteady training can be. In round 13 the leading agent fell from 124.9 apples to 17.5 in a single round, and was rescued only because the weakest agent copies the strongest. A single training run has no such safety net.

[rl/tuning/README.md](rl/tuning/README.md) covers each strategy's options, stopping and resuming, and how to add a new strategy.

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
  look_inside.py shows what the network's filters learned
  export_web.py  exports the network for the browser page
  agent.py       builds agents; settings that can be tuned
  tune.py        searches for better settings; see rl/tuning/README.md
  tuning/        the search strategies
configs/tuning/  settings for each search strategy
tests/           checks that the browser page's rules match the game's
docs/            pictures for this page, and the GitHub Pages site
  make_diagrams.py  redraws the animated diagrams
  look_inside.html  a guided look inside the trained network
  play.html         watch the agent play in the browser
  play/             the page's game, graphics and network
  index.html        front page of the GitHub Pages site
models/          saved agents (from training or the release, not in git)
logs/            training graphs (created by training, not in git)
```

### What depends on what

![train.py imports agent.py and live.py. tune.py and tuning/ import agent.py and evaluate.py. agent.py imports env.py and network.py, and env.py imports rules.py. play.py imports view.py and rules.py, and the training code only when needed.](docs/diagrams/dependencies.svg)

Each program lights up in turn, followed by everything it imports. `tune.py` and the `tuning/` folder are shown as one box.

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
| Strategy | `rl/tuning/` | Grid search, the genetic algorithm and PBT share one interface, chosen with `--strategy` |
| Registry | `register()` in `rl/tuning/base.py` | Each strategy adds itself to the list `rl.tune` can run |

[game/README.md](game/README.md) covers the game's own design in more detail.
