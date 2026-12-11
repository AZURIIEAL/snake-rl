"""Connects Snake to Stable-Baselines3, running many games side by side."""

import numpy as np
from gymnasium import spaces
from stable_baselines3.common.vec_env import VecEnv

from game.rules import make_game

CHANNELS = 5
REWARD_APPLE = 1.0
REWARD_DEATH = -1.0


def write_observation(game, out):
    """Fill `out` (CHANNELS, size, size) with what the agent sees."""
    out[:] = 0.0
    flat = out.reshape(CHANNELS, -1)
    length = len(game.body)
    cells = np.fromiter(game.body, dtype=np.int64, count=length)
    flat[0, cells] = 1.0                                              # body
    flat[1, cells] = np.arange(length, 0, -1) / (game.size ** 2)      # moves until each cell frees up
    flat[2, cells[0]] = 1.0                                           # head
    flat[3, cells[-1]] = 1.0                                          # tail
    if game.outcome != "won":
        flat[4, game.apple] = 1.0                                     # apple


def observe(game):
    out = np.zeros((CHANNELS, game.size, game.size), dtype=np.float32)
    write_observation(game, out)
    return out


class SnakeVecEnv(VecEnv):
    def __init__(self, n_envs=128, size=12, seed=0):
        self.games = [make_game(size, seed + i) for i in range(n_envs)]
        self.render_mode = None
        self._obs = np.zeros((n_envs, CHANNELS, size, size), dtype=np.float32)
        super().__init__(
            n_envs,
            spaces.Box(0.0, 1.0, (CHANNELS, size, size), np.float32),
            spaces.Discrete(4),
        )

    def action_masks(self):
        return [np.array(g.legal_moves()) for g in self.games]

    def reset(self):
        for i, game in enumerate(self.games):
            game.reset()
            write_observation(game, self._obs[i])
        return self._obs.copy()

    def step_async(self, actions):
        self._actions = actions

    def step_wait(self):
        rewards = np.zeros(self.num_envs, dtype=np.float32)
        dones = np.zeros(self.num_envs, dtype=bool)
        infos = [{} for _ in range(self.num_envs)]
        for i, game in enumerate(self.games):
            if game.step(int(self._actions[i])):
                rewards[i] = REWARD_APPLE
            write_observation(game, self._obs[i])
            if game.over:
                dones[i] = True
                if game.outcome in ("crashed", "trapped"):
                    rewards[i] += REWARD_DEATH
                infos[i] = {
                    "score": game.score,
                    "outcome": game.outcome,
                    "terminal_observation": self._obs[i].copy(),
                    "TimeLimit.truncated": game.outcome == "starved",
                }
                game.reset()
                write_observation(game, self._obs[i])
        return self._obs.copy(), rewards, dones, infos

    def close(self):
        pass

    # Plumbing that Stable-Baselines3 expects from every VecEnv
    def get_attr(self, attr_name, indices=None):
        value = getattr(self, attr_name)
        return [value for _ in self._get_indices(indices)]

    def set_attr(self, attr_name, value, indices=None):
        setattr(self, attr_name, value)

    def env_method(self, method_name, *args, indices=None, **kwargs):
        results = getattr(self, method_name)(*args, **kwargs)
        return [results[i] for i in self._get_indices(indices)]

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False for _ in self._get_indices(indices)]
