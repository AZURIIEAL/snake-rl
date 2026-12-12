"""The building blocks strategies use: make, train, score, copy and save agents."""

import time
from dataclasses import dataclass

import torch
from sb3_contrib import MaskablePPO

from rl.agent import Scores, apply_settings, build_model, device, make_env, save, settings_of
from rl.evaluate import VALIDATION_SEEDS, score_model


@dataclass
class Agent:
    name: str
    model: MaskablePPO
    scores: Scores  # apples in recent training games

    @property
    def settings(self):
        return settings_of(self.model)

    @property
    def moves(self):
        return self.model.num_timesteps


class Trainer:
    def __init__(self, study, envs=128, print_every=1_000_000):
        self.study = study
        self.envs = envs
        self.print_every = print_every

    def _env(self, seed):
        # Each agent gets its own training games, well apart from other agents'
        return make_env(self.envs, seed=seed * 10_000)

    def new_agent(self, name, settings, seed=0):
        model = build_model(self._env(seed), settings, seed=seed,
                            tensorboard_log=str(self.study.folder / "logs"))
        return Agent(name, model, Scores(self.print_every))

    def train(self, agent, moves):
        """Train for about `moves` more moves (rounded up to a whole iteration)."""
        print(f"    {agent.name}: training {moves:,} moves  ({agent.settings.describe()})", flush=True)
        started = time.monotonic()
        agent.model.learn(moves, callback=agent.scores, tb_log_name=agent.name,
                          reset_num_timesteps=False)
        print(f"    {agent.name}: done in {(time.monotonic() - started) / 60:.1f} min", flush=True)

    def score(self, agent, seeds=VALIDATION_SEEDS):
        """Average apples on the validation games."""
        return score_model(agent.model, seeds)

    def copy_brain(self, source, target):
        """Give `target` the network and optimizer state of `source`. Settings are not copied."""
        target.model.policy.load_state_dict(source.model.policy.state_dict())
        target.model.policy.optimizer.load_state_dict(source.model.policy.optimizer.state_dict())
        target.scores.scores.clear()

    def change_settings(self, agent, settings):
        apply_settings(agent.model, settings)

    def save(self, agent, path):
        save(agent.model, path)

    def load(self, name, path, seed=0):
        model = MaskablePPO.load(path, env=self._env(seed), device=device())
        apply_settings(model, settings_of(model))
        return Agent(name, model, Scores(self.print_every))

    def release(self, agent):
        """Free an agent's memory once it's no longer needed."""
        agent.model.env.close()
        del agent.model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
