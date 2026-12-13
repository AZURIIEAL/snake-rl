# Tuning

Searches for better training settings: gamma, learning rate and entropy. There are three search strategies. They share one interface, so you switch between them with a command option.

```
python -m rl.tune --strategy grid    try a few values of one setting
python -m rl.tune --strategy ga      genetic algorithm
python -m rl.tune --strategy pbt     population-based training
```

Run these from the project folder with the virtual environment active. Each strategy reads its settings from `configs/tuning/<strategy>.toml`. To use a different file, pass `--config path/to/file.toml`.

## The strategies

| | Grid search | Genetic algorithm | Population-based training |
|---|---|---|---|
| Searches | One setting (gamma by default) | Gamma, learning rate and entropy | Gamma, learning rate and entropy |
| How | Train one full agent per value | Breed settings over generations of short runs | Agents train together; weak ones copy strong ones |
| Training per agent | 15 million moves | 3 million moves, then the winner gets 15 million | 15 million moves |
| Time on an RTX 3050 | About 2.5 hours | About 6 hours | About 3.5 hours |
| Best for | A clear answer about one setting | Finding a good mix of settings | Settings that change as training goes on |

The times assume 128 games at once and about 5,000 moves a second.

### Grid search (`grid.py`)

Trains one agent for each value in the list, all with the same random seed, so the setting is the only difference. The agent with the highest validation score wins.

![Three agents with gamma 0.995, 0.998 and 0.999 train one after another. Their real validation scores are 93.1, 116.8 and 121.3 apples, and gamma 0.999 is kept.](../../docs/diagrams/tuning-grid.svg)

### Genetic algorithm (`genetic.py`)

1. Generation 1 is the starting settings plus random ones. Each member trains for a short run and is scored.
2. The best few members (elites) carry over to the next generation unchanged.
3. The rest of the next generation are children of two parents:
   - Each parent is the best of a few members picked at random (a tournament).
   - The child takes each setting from one parent or the other (crossover).
   - Then every setting is nudged at random (mutation).
4. After the last generation, the winning settings are retrained for a full run. Short runs favour settings that learn fast early, such as a low gamma, so the full run is the fair test.

![The real run: five generations of eight members. Gold lines carry the best two forward unchanged, and grey lines join each child to its parents. The best validation score rose from 46.3 to 51.4, and the winner, retrained in full, scored 93.6 on the test games.](../../docs/diagrams/tuning-ga.svg)

### Population-based training (`pbt.py`)

Several agents train side by side in rounds. After each round, every agent is scored:

- **Exploit:** the weakest agents copy the brain of the strongest.
- **Explore:** they take the strongest agent's settings and multiply each one by 0.8 or 1.2.

Bad settings are dropped part-way through instead of being trained to the end, and the settings can change during training. This is based on Jaderberg et al., "Population Based Training of Neural Networks" (DeepMind, 2017).

![The real run: the validation scores of four agents over 15 rounds. After each round a dashed arrow shows the weakest agent copying the strongest. agent1 finishes best at 118.8.](../../docs/diagrams/tuning-pbt.svg)

## How settings are changed

Random changes are made on a scale where equal steps have similar effects (see `space.py`):

- **Learning rate and entropy:** changes multiply them. Going from 1e-4 to 2e-4 is as big a step as 1e-3 to 2e-3.
- **Gamma:** changes multiply how far ahead it looks, which is 1 / (1 - gamma). So 0.99 (100 moves) to 0.995 (200 moves) is as big a step as 0.995 to 0.9975 (400 moves).

Each setting stays inside the range given in the settings file.

## Scoring: validation and test games

Agents are scored by their average apples over 100 games, with each move being the agent's top choice. There are two separate sets of games (see `rl/evaluate.py`):

- **Validation games:** strategies use these to pick winners.
- **Test games:** used only for the final result. These are the same games `rl.evaluate` uses, so the results are directly comparable.

Keeping them apart matters. A strategy that picks winners on some games can pick settings that happen to suit those games, and the score it reports for them will be too high. Scoring on unseen games gives an honest number.

## What a search produces

Everything for one search (a "study") goes into `results/<study>/`:

| File | Contents |
|---|---|
| `config.json` | The settings file the study started with |
| `trials.jsonl` | One line per result: settings, moves and score |
| `state.json` | What PBT needs to resume |
| `agents/` | Saved agents |
| `logs/` | TensorBoard graphs: `tensorboard --logdir results/<study>/logs` |

At the end, the best agent is scored on the test games and copied to `models/tuned-<study>/latest.zip`. You can then watch it with `python -m game.play --player ai --run tuned-<study>`. If the settings file has `compare_with = "snake"`, that run is scored too, for comparison.

The study is named after the settings file. Use `--study name` to run the same strategy again as a separate study.

## Stopping and resuming

Press Ctrl+C to stop, then run the same command again to carry on.

- **Grid and GA:** finished agents are kept. The one that was training when you stopped starts again from the beginning.
- **PBT:** carries on from the last finished round.

If the settings file has changed since the study started, the command refuses to resume. Start a new study with `--study`, or delete the old folder.

## Code structure

![rl.tune reads a settings file and runs one of three strategies. Each strategy uses the Trainer and the Study, and the best agent is checked on the test games.](../../docs/diagrams/tuning.svg)

```
rl/tune.py           the command: reads the settings file, runs the strategy, gives final results
rl/tuning/
  base.py            Strategy interface, Outcome, register()
  trainer.py         Trainer: the building blocks strategies use
  study.py           Study: saves results and lets a search resume
  space.py           SearchSpace: random settings, crossover, mutation, perturbation
  grid.py            GridSearch
  genetic.py         GeneticAlgorithm
  pbt.py             PopulationBasedTraining
configs/tuning/      one settings file per strategy
```

Strategies only decide what to try. They don't build models or touch files directly; the `Trainer` and `Study` do that.

| Trainer method | What it does |
|---|---|
| `new_agent(name, settings, seed)` | Makes an untrained agent |
| `train(agent, moves)` | Trains it for about that many more moves |
| `score(agent)` | Average apples on the validation games |
| `copy_brain(source, target)` | Copies the network and optimizer state, but not the settings |
| `change_settings(agent, settings)` | Changes settings, even part-way through training |
| `save`, `load`, `release` | Save to disk, load from disk, free memory |

| Study method | What it does |
|---|---|
| `get(key)` | A saved result, or None if it hasn't finished |
| `add(key, **data)` | Saves a result immediately |
| `agent_path(name)` | Where to save an agent |
| `load_state()`, `save_state(state)` | Any other progress a strategy needs to resume |

## Adding a strategy

1. Create a file in `rl/tuning/` with a class that subclasses `Strategy`, decorated with `@register("name")`.
2. Implement `run(trainer, study)`. It must return an `Outcome`: the best settings, and the path of a saved agent trained with them.
3. Import the module at the top of `rl/tune.py` so it registers.
4. Add `configs/tuning/<name>.toml` with `strategy = "<name>"` and any options your strategy reads from `self.config`.

To make it resumable, give every result a unique key. Check `study.get(key)` before training, and save each result with `study.add(key, ...)` as soon as it's done.

A minimal example, which trains the default settings once:

```python
from dataclasses import asdict

from rl.agent import Settings
from rl.tuning.base import Outcome, Strategy, register


@register("single")
class Single(Strategy):
    def run(self, trainer, study):
        settings = Settings()
        path = study.agent_path("only")
        if not study.get("only"):
            agent = trainer.new_agent("only", settings)
            trainer.train(agent, self.config["moves"])
            study.add("only", settings=asdict(settings), score=trainer.score(agent))
            trainer.save(agent, path)
            trainer.release(agent)
        return Outcome(settings, path)
```

## Things to keep in mind

- **Results are noisy.** The same settings with a different random seed can score several apples higher or lower. The grid search uses one seed per value, so a small difference may not be meaningful.
- **GA elites keep their first score.** They aren't retrained, so a member that got a lucky score can stay on top.
- **PBT changes gamma mid-training.** The critic's predictions were learned under the old gamma, so they're off for a while after a change.
- **One search at a time.** Searches share one GPU and processor, so running two at once makes both slower.
