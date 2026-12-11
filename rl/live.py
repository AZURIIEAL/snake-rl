"""Lets a game window follow the agent while it trains.

Training writes a small snapshot file every few seconds. The window, which is a
separate program, picks up each new snapshot.
"""

import io
import os
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]


def live_path(run):
    return ROOT / "models" / run / "live.pt"


def write_snapshot(path, policy, stats):
    weights = {name: value.detach().cpu() for name, value in policy.state_dict().items()}
    temporary = path.with_name("live.tmp")
    try:
        torch.save({"weights": weights, "stats": stats}, temporary)
        os.replace(temporary, path)
    except OSError:
        pass  # the window was reading the file; the next snapshot will get through


def read_snapshot(path):
    """Returns the snapshot, or None if there isn't a readable one."""
    try:
        return torch.load(io.BytesIO(path.read_bytes()), map_location="cpu", weights_only=True)
    except (OSError, EOFError, RuntimeError):
        return None


class LiveAgent:
    """Plays with the newest snapshot of a run."""

    def __init__(self, run):
        from sb3_contrib.ppo_mask.policies import CnnPolicy
        from rl.env import SnakeVecEnv
        from rl.network import POLICY_KWARGS

        torch.set_num_threads(1)  # leave the processor to training
        env = SnakeVecEnv(1)
        self.policy = CnnPolicy(env.observation_space, env.action_space, lambda _: 0.0, **POLICY_KWARGS)
        self.path = live_path(run)
        self.stats = None  # stays None until the first snapshot arrives
        self._loaded = None
        self._next_check = 0.0

    def refresh(self):
        now = time.monotonic()
        if now < self._next_check:
            return
        self._next_check = now + 1.0
        try:
            modified = self.path.stat().st_mtime_ns
        except OSError:
            return
        if modified == self._loaded:
            return
        snapshot = read_snapshot(self.path)
        if snapshot:
            self.policy.load_state_dict(snapshot["weights"])
            self.stats = snapshot["stats"]
            self._loaded = modified

    def choose(self, game):
        from rl.env import observe
        # Not deterministic: this matches training, and avoids endless loops early on
        action, _ = self.policy.predict(observe(game), deterministic=False,
                                        action_masks=np.array(game.legal_moves()))
        return int(action)
