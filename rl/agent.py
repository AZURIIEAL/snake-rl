"""Building, changing and saving agents. Shared by training and tuning."""

import os
from collections import deque
from dataclasses import dataclass

import torch
from sb3_contrib import MaskablePPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import VecMonitor

from rl.env import SnakeVecEnv
from rl.network import POLICY_KWARGS


@dataclass(frozen=True)
class Settings:
    """The settings that can be tuned. Everything else is fixed in build_model()."""
    gamma: float = 0.99           # how much future rewards count
    learning_rate: float = 2.5e-4  # how big each learning step is
    entropy: float = 0.01         # how strongly it's pushed to keep trying different moves

    def describe(self):
        return f"gamma {self.gamma:.4f}, learning rate {self.learning_rate:.1e}, entropy {self.entropy:.4f}"


def device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def make_env(n_envs=128, seed=0):
    return VecMonitor(SnakeVecEnv(n_envs, seed=seed))


def build_model(env, settings=Settings(), seed=0, tensorboard_log=None, verbose=0):
    return MaskablePPO(
        "CnnPolicy", env,
        n_steps=128, batch_size=2048, n_epochs=4,
        learning_rate=settings.learning_rate, gamma=settings.gamma, gae_lambda=0.95,
        ent_coef=settings.entropy,
        policy_kwargs=POLICY_KWARGS,
        tensorboard_log=tensorboard_log,
        device=device(), verbose=verbose, seed=seed,
    )


def settings_of(model):
    return Settings(float(model.gamma), float(model.learning_rate), float(model.ent_coef))


def apply_settings(model, settings):
    """Change a model's settings, including part-way through training."""
    model.gamma = settings.gamma
    model.rollout_buffer.gamma = settings.gamma  # the buffer keeps its own copy
    model.ent_coef = settings.entropy
    model.learning_rate = settings.learning_rate
    model._setup_lr_schedule()  # rebuilds the schedule the optimizer reads from


def save(model, path):
    """Write to a temporary file first, so a crash can't corrupt the save."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + ".saving.zip")
    model.save(temporary)
    os.replace(temporary, path)


class Scores(BaseCallback):
    """Tracks apples per finished training game, logs them, and can print progress."""

    def __init__(self, print_every=None):
        super().__init__()
        self.scores = deque(maxlen=200)
        self.best = 0
        self.print_every = print_every

    def mean(self):
        return sum(self.scores) / len(self.scores) if self.scores else None

    def _on_training_start(self):
        if self.print_every:
            self.next_print = self.num_timesteps + self.print_every

    def _on_step(self):
        for info in self.locals["infos"]:
            if "score" in info:
                self.scores.append(info["score"])
                self.best = max(self.best, info["score"])
        return True

    def _on_rollout_end(self):
        if not self.scores:
            return
        self.logger.record("snake/mean_apples", self.mean())
        self.logger.record("snake/best_apples", self.best)
        if self.print_every and self.num_timesteps >= self.next_print:
            self.next_print += self.print_every
            print(f"      {self.num_timesteps:>12,} moves   average {self.mean():5.1f} apples", flush=True)
