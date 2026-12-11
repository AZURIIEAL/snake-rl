"""Train the agent.

    python -m rl.train             start a run (5 million moves)
    python -m rl.train --watch     same, with a window showing the snake learn
    python -m rl.train --resume    continue a stopped run
    tensorboard --logdir logs      watch the graphs

Press Ctrl+C to stop; progress is saved.
"""

import argparse
import os
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

import torch
from sb3_contrib import MaskablePPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import VecMonitor

from rl.env import SnakeVecEnv
from rl.live import live_path, read_snapshot, write_snapshot
from rl.network import POLICY_KWARGS

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT_SECONDS = 5  # how often the live window gets a newer agent


def save(model, path):
    """Write to a temporary file first, so a crash can't corrupt the save."""
    temporary = path.with_name("saving.zip")
    model.save(temporary)
    os.replace(temporary, path)


class Progress(BaseCallback):
    """Logs apples per game and saves the model regularly."""

    def __init__(self, folder, save_every, target, live=None, history=()):
        super().__init__()
        self.target = target
        self.live = live              # where to write snapshots, if anyone is watching
        self.history = list(history)  # [moves, average apples] after each iteration
        self.started = time.monotonic()
        self.last_snapshot = 0.0
        self.folder, self.save_every = folder, save_every
        self.scores = deque(maxlen=200)
        self.best = 0

    def _on_training_start(self):
        self.last_save = self.num_timesteps

    def _on_step(self):
        for info in self.locals["infos"]:
            if "score" in info:
                self.scores.append(info["score"])
                self.best = max(self.best, info["score"])
        return True

    def _on_rollout_end(self):
        if self.scores:
            mean = sum(self.scores) / len(self.scores)
            self.history.append([self.num_timesteps, mean])
            self.logger.record("snake/mean_apples", mean)
            self.logger.record("snake/best_apples", self.best)

    def _on_rollout_start(self):
        if self.num_timesteps - self.last_save >= self.save_every:
            self.last_save = self.num_timesteps
            save(self.model, self.folder / f"step_{self.num_timesteps:09d}.zip")
            save(self.model, self.folder / "latest.zip")
        if time.monotonic() - self.last_snapshot >= SNAPSHOT_SECONDS:
            self.snapshot("running")

    def snapshot(self, status):
        if not self.live:
            return
        self.last_snapshot = time.monotonic()
        per_iteration = self.model.n_steps * self.model.n_envs
        write_snapshot(self.live, self.model.policy, {
            "status": status,
            "iteration": self.model.num_timesteps // per_iteration,
            "iterations": -(-self.target // per_iteration),
            "moves": self.model.num_timesteps,
            "target": self.target,
            "best": self.best,
            "seconds": time.monotonic() - self.started,
            "history": self.history,
        })


def open_window(run):
    """Opens the live window. It stays open if training is stopped with Ctrl+C."""
    flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    subprocess.Popen([sys.executable, "-m", "game.play", "--live", "--run", run],
                     cwd=ROOT, creationflags=flags)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="snake", help="name for this run")
    parser.add_argument("--steps", type=int, default=5_000_000, help="total moves to reach")
    parser.add_argument("--envs", type=int, default=128, help="games played at once")
    parser.add_argument("--save-every", type=int, default=500_000)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--watch", action="store_true", help="open a window showing the snake learn")
    args = parser.parse_args()

    folder = ROOT / "models" / args.run
    latest = folder / "latest.zip"
    if latest.exists() and not args.resume:
        parser.error(f"run '{args.run}' already exists: add --resume, or pick another --run name")
    if args.resume and not latest.exists():
        parser.error(f"nothing saved for run '{args.run}'")
    folder.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    env = VecMonitor(SnakeVecEnv(args.envs))
    if args.resume:
        model = MaskablePPO.load(latest, env=env, device=device)
    else:
        model = MaskablePPO(
            "CnnPolicy", env,
            n_steps=128, batch_size=2048, n_epochs=4,
            learning_rate=2.5e-4, gamma=0.99, gae_lambda=0.95, ent_coef=0.01,
            policy_kwargs=POLICY_KWARGS,
            tensorboard_log=str(ROOT / "logs"),
            device=device, verbose=1, seed=0,
        )

    remaining = args.steps - model.num_timesteps
    if remaining <= 0:
        print(f"Already at {model.num_timesteps:,} moves. Use a bigger --steps to keep going.")
        return
    print(f"Training on {device} from {model.num_timesteps:,} to {args.steps:,} moves")
    live, history = None, []
    if args.watch:
        live = live_path(args.run)
        if args.resume:
            history = (read_snapshot(live) or {"stats": {"history": []}})["stats"]["history"]
        else:
            live.unlink(missing_ok=True)
        open_window(args.run)
    progress = Progress(folder, args.save_every, args.steps, live, history)
    status = "stopped"
    try:
        model.learn(remaining, callback=progress,
                    tb_log_name=args.run, reset_num_timesteps=not args.resume)
        status = "finished"
    except KeyboardInterrupt:
        print("Stopped.")
    finally:
        save(model, latest)
        progress.snapshot(status)
        print(f"Saved {latest} at {model.num_timesteps:,} moves")


if __name__ == "__main__":
    main()
