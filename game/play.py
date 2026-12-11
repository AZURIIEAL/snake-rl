"""Watch or play Snake.

    python -m game.play                   play it yourself
    python -m game.play --player ai       watch the trained agent
    python -m game.play --live            watch the agent while it trains
    python -m game.play --player greedy   watch a simple bot that chases the apple
    python -m game.play --player random   watch random moves

Arrows/WASD: steer   Space: pause   +/-: speed   R: restart   Esc: quit
"""

import argparse
import os
import random
from collections import deque
from pathlib import Path

import numpy as np
import pygame

from game.rules import DOWN, LEFT, RIGHT, UP, SnakeGame, make_game
from game.view import View

KEYS = {pygame.K_UP: UP, pygame.K_w: UP, pygame.K_RIGHT: RIGHT, pygame.K_d: RIGHT,
        pygame.K_DOWN: DOWN, pygame.K_s: DOWN, pygame.K_LEFT: LEFT, pygame.K_a: LEFT}
ENDINGS = {"crashed": "Crashed!", "trapped": "Trapped!", "starved": "Out of time", "won": "You win!"}


def greedy_move(game):
    """Step towards the apple when possible."""
    ar, ac = divmod(game.apple, game.size)
    options = []
    for action, ok in enumerate(game.legal_moves()):
        if ok:
            r, c = divmod(game.neighbours[game.body[0]][action], game.size)
            options.append((abs(r - ar) + abs(c - ac), action))
    return min(options)[1]


def make_player(name, run):
    """Returns a function that picks a move for a game."""
    if name == "greedy":
        return greedy_move
    if name == "random":
        return lambda game: random.choice([a for a, ok in enumerate(game.legal_moves()) if ok])
    path = Path(__file__).resolve().parents[1] / "models" / run / "latest.zip"
    if not path.exists():
        raise SystemExit(f"No trained agent at {path}. Run python -m rl.train first.")
    from sb3_contrib import MaskablePPO
    from rl.env import observe
    model = MaskablePPO.load(path)

    def choose(game):
        action, _ = model.predict(observe(game), action_masks=np.array(game.legal_moves()),
                                  deterministic=True)
        return int(action)
    return choose


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--player", choices=["human", "ai", "greedy", "random"], default="human")
    parser.add_argument("--live", action="store_true", help="watch a run while it trains")
    parser.add_argument("--run", default="snake", help="which trained agent to watch")
    parser.add_argument("--speed", type=float, help="moves per second")
    parser.add_argument("--screenshot", help="save a picture after --moves moves, then exit")
    parser.add_argument("--moves", type=int, default=150)
    args = parser.parse_args()

    if args.live:
        args.player = "ai"
    human = args.player == "human"
    if human and args.screenshot:
        parser.error("--screenshot needs --player ai, greedy or random")
    if args.screenshot:
        os.environ["SDL_VIDEODRIVER"] = "dummy"
    live = None
    if args.live:
        from rl.live import LiveAgent
        live = LiveAgent(args.run)
        choose = live.choose
    else:
        choose = None if human else make_player(args.player, args.run)
    speed = args.speed or (7 if human else 12)
    pygame.init()
    game = SnakeGame() if human else make_game()
    view = View(game.size, {"human": "You", "ai": "AI agent", "greedy": "Greedy bot",
                            "random": "Random moves"}[args.player], panel=args.live)

    best, facing, before = 0, RIGHT, list(game.body)
    queue = deque(maxlen=2)
    started, paused, progress, over_for = not human, False, 0.0, 0.0

    def move():
        nonlocal best, facing, before
        action = choose(game) if choose else (queue.popleft() if queue else facing)
        before, apple = list(game.body), game.apple
        facing = action
        if game.step(action):
            view.burst(apple)
        best = max(best, game.score)

    def restart():
        nonlocal facing, before, progress, over_for
        game.reset()
        queue.clear()
        facing, before, progress, over_for = RIGHT, list(game.body), 0.0, 0.0

    if args.screenshot:
        if live:
            live.refresh()
        for _ in range(args.moves):
            if game.over:
                restart()
            move()
        view.particles = view.particles[-26:]
        view.draw(game, before, 0.6, facing, best, speed, 0.08, stats=live and live.stats)
        pygame.image.save(view.window, args.screenshot)
        return

    ticker = pygame.time.Clock()
    while True:
        dt = min(ticker.tick(60) / 1000, 0.1)
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return
            if event.type != pygame.KEYDOWN:
                continue
            if event.key == pygame.K_ESCAPE:
                return
            if event.key == pygame.K_r or (event.key == pygame.K_SPACE and game.over):
                restart()
            elif event.key == pygame.K_SPACE:
                paused = not paused
            elif event.key in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
                speed = min(60, speed + 2)
            elif event.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                speed = max(2, speed - 2)
            elif human and event.key in KEYS and not game.over:
                action, previous = KEYS[event.key], queue[-1] if queue else facing
                if action != previous and (action + 2) % 4 != previous and len(queue) < 2:
                    queue.append(action)
                if (action + 2) % 4 != facing:
                    started = True

        if live:
            live.refresh()
        message = None
        if live and not live.stats:
            message = ("Starting", "Waiting for training to begin")
        elif game.over:
            progress = min(1.0, progress + dt * speed)
            over_for += dt
            if not human and over_for > 1.6:
                restart()
            elif over_for > 0.4:
                message = (ENDINGS[game.outcome], f"{game.score} apples" + ("  ·  Space to play again" if human else ""))
        elif not started:
            message = ("Ready?", "Press an arrow key to start")
        elif paused:
            message = ("Paused", "Space to continue")
        else:
            progress += dt * speed
            while progress >= 1 and not game.over:
                progress -= 1
                move()
        view.draw(game, before, min(progress, 1.0), facing, best, speed, dt, message, live and live.stats)


if __name__ == "__main__":
    try:
        main()
    finally:
        pygame.quit()
