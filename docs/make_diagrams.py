"""Draws the animated diagrams in the main README.

    python docs/make_diagrams.py     rewrites docs/diagrams/*.svg

The SVGs use CSS animation and no scripts, so they play on GitHub. Times are in seconds.
"""

import math
import sys
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "diagrams"
sys.path.insert(0, str(ROOT))

from game.play import greedy_move  # noqa: E402
from game.rules import make_game   # noqa: E402

# The game's colours
BACKDROP, PANEL, TILE, LINE = "#0d111c", "#151b2b", "#1f283d", "#44516f"
TEXT, MUTED = "#ecf1fa", "#9aa7c2"
HEAD, TAIL, APPLE, GOLD, BLUE = "#6ef5aa", "#2678c8", "#ff5260", "#ffcd60", "#7cb8ff"
COLORS = {"program": TEXT, "file": GOLD, "rl": BLUE, "game": HEAD}


def rounded_path(points, radius=14):
    """A path through the points with rounded corners. Returns (path, length)."""
    d, length, at = f"M{points[0][0]} {points[0][1]}", 0.0, points[0]
    for before, corner, after in zip(points, points[1:], points[2:]):
        a, b = math.dist(before, corner), math.dist(corner, after)
        r = min(radius, a / 2, b / 2)
        enter = [c + (p - c) * r / a for c, p in zip(corner, before)]
        leave = [c + (p - c) * r / b for c, p in zip(corner, after)]
        length += math.dist(at, enter) + 1.62 * r
        d += f"L{enter[0]:g} {enter[1]:g}Q{corner[0]:g} {corner[1]:g} {leave[0]:g} {leave[1]:g}"
        at = leave
    return d + f"L{points[-1][0]} {points[-1][1]}", length + math.dist(at, points[-1])


class Diagram:
    def __init__(self, name, width, height, seconds, title):
        self.name, self.width, self.height, self.seconds, self.title = name, width, height, seconds, title
        self.css, self.back, self.front = [], [], []  # edges go behind nodes

    def animate(self, frames, seconds=None, timing="linear"):
        """Frames are (time, css) pairs. Returns the class name that plays them."""
        seconds = seconds or self.seconds
        name = f"a{len(self.css)}"
        body = "".join(f"{100 * t / seconds:.3f}%{{{css}}}" for t, css in frames)
        self.css.append(f"@keyframes {name}{{{body}}}.{name}{{animation:{name} {seconds:g}s {timing} infinite}}")
        return name

    def lit(self, windows, fade_in=0.12, fade_out=0.45, seconds=None):
        """A class that is visible only during the given (start, end) windows."""
        end = seconds or self.seconds
        frames = [(0, "opacity:0")]
        for a, b in windows:
            frames += [(a, "opacity:0"), (a + fade_in, "opacity:1"),
                       (b, "opacity:1"), (b + fade_out, "opacity:0")]
        assert all(x[0] <= y[0] for x, y in zip(frames, frames[1:])), f"{self.name}: {windows} overlap"
        assert frames[-1][0] <= end, f"{self.name}: {windows} too late"
        return self.animate(frames + [(end, "opacity:0")], seconds)

    def text(self, x, y, words, size=14, color=MUTED, anchor="middle", weight=400, extra=""):
        self.front.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}" '
                          f'text-anchor="{anchor}"{extra}>{escape(words)}</text>')

    def node(self, x, y, width, height, title, lines=(), kind="program", lit=()):
        """A box centred on x, y."""
        left, top = x - width / 2, y - height / 2
        box = f'x="{left:g}" y="{top:g}" width="{width}" height="{height}" rx="12"'
        stroke = LINE if kind == "program" else COLORS[kind]
        dash = ' stroke-dasharray="5 4"' if kind == "file" else ""
        self.front.append(f'<rect {box} fill="{PANEL}" stroke="{stroke}" stroke-opacity=".7" stroke-width="1.5"{dash}/>')
        if lit:
            cls = self.lit(lit)
            self.front.append(f'<g class="{cls}" opacity="0" fill="none" stroke="{HEAD}">'
                              f'<rect {box} stroke-width="10" stroke-opacity=".18"/><rect {box} stroke-width="2.5"/></g>')
        y0 = y + 5 - 9.5 * len(lines)
        self.text(x, y0, title, 16, COLORS[kind], weight=600)
        for i, line in enumerate(lines, 1):
            self.text(x, y0 + 19 * i + 1, line, 13)

    def edge(self, points, runs=(), dashed=False):
        """An arrow. A snake slides along it during each (start, end) run."""
        d, length = rounded_path(points)
        (x0, y0), (x1, y1) = points[-2:]
        dash = ' stroke-dasharray="5 5"' if dashed else ""
        self.back.append(f'<path d="{d}" fill="none" stroke="{LINE}" stroke-width="2"{dash}/>')
        turn = math.degrees(math.atan2(y1 - y0, x1 - x0))
        self.back.append(f'<path d="M0 0L-10 -5.5V5.5Z" fill="{LINE}" transform="translate({x1:g} {y1:g}) rotate({turn:g})"/>')
        if not runs:
            return
        body = min(46, length * 0.6)
        parts = [(body, 4.5, TAIL), (body * 0.65, 6, "#4ab8b4"), (body * 0.3, 8, HEAD)]
        for size, thickness, color in parts:
            hidden = f"stroke-dashoffset:{size + 12:.1f}px"
            gone = f"stroke-dashoffset:{size - length - body - 12:.1f}px"
            frames = [(0, hidden)]
            for a, b in runs:
                frames += [(a, hidden), (b, gone), (min(b + 0.001, self.seconds), hidden)]
            cls = self.animate(frames + [(self.seconds, hidden)])
            self.back.append(
                f'<path class="{cls}" d="{d}" fill="none" stroke="{color}" stroke-width="{thickness}" '
                f'stroke-linecap="round" stroke-dasharray="{size:.1f} {2 * (length + body) + 60:.1f}" '
                f'stroke-dashoffset="{size + 12:.1f}"/>')

    def save(self):
        svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.width}" height="{self.height}" '
               f'viewBox="0 0 {self.width} {self.height}" role="img" font-family="\'Segoe UI\',system-ui,'
               f'-apple-system,Helvetica,Arial,sans-serif">\n<title>{escape(self.title)}</title>\n<style>\n'
               + "\n".join(self.css)
               + '\n@media (prefers-reduced-motion:reduce){*{animation:none!important}}\n</style>\n'
               + f'<rect width="{self.width}" height="{self.height}" rx="18" fill="{BACKDROP}"/>\n'
               + "\n".join(self.back + self.front) + "\n</svg>\n")
        (OUT / f"{self.name}.svg").write_text(svg, encoding="utf-8", newline="\n")
        print(f"{self.name}.svg  {len(svg) / 1024:.0f} KB")


def pipeline():
    d = Diagram("pipeline", 880, 370, 8, "Training saves agents and logs, which the other programs read")
    d.node(125, 210, 180, 72, "rl.train", ["trains the agent"], lit=[(0, .7), (6.8, 7.4)])
    d.node(405, 110, 220, 72, "latest.zip", ["the newest agent"], "file", lit=[(1.5, 2.2)])
    d.node(405, 210, 220, 72, "step_*.zip", ["about every 500,000 moves"], "file", lit=[(1.5, 2.2)])
    d.node(405, 310, 220, 72, "logs/", ["training graphs"], "file", lit=[(1.5, 2.2)])
    d.node(735, 70, 220, 66, "rl.evaluate", ["scores it over 100 games"], lit=[(3.2, 5)])
    d.node(735, 150, 220, 66, "game.play --player ai", ["watch it play"], lit=[(3.2, 5)])
    d.node(735, 310, 220, 72, "tensorboard", ["view the graphs"], lit=[(3.2, 5)])
    out, use = [(.5, 1.8)], [(2.2, 3.5)]
    d.edge([(215, 210), (255, 210), (255, 110), (293, 110)], out)
    d.edge([(215, 210), (293, 210)], out)
    d.edge([(215, 210), (255, 210), (255, 310), (293, 310)], out)
    d.edge([(515, 110), (570, 110), (570, 70), (623, 70)], use)
    d.edge([(515, 110), (570, 110), (570, 150), (623, 150)], use)
    d.edge([(515, 310), (623, 310)], use)
    d.edge([(405, 74), (405, 38), (125, 38), (125, 172)], [(5.2, 7)], dashed=True)
    d.text(265, 28, "--resume continues a stopped run", 13)
    d.save()


def training_loop():
    dwell, travel = .75, .65
    step = dwell + travel
    total = 2 * 6 * step + 2.4
    d = Diagram("training-loop", 880, 400, total, "The training loop: save, collect, judge, log, learn, repeat")
    places = [(150, 85), (440, 85), (730, 85), (730, 225), (440, 225), (150, 225)]
    stages = [("Save", ["if 500,000 moves have", "passed since last time"]),
              ("Collect", ["play 128 moves in each", "of 128 games"]),
              ("Judge", ["which moves went better", "or worse than expected?"]),
              ("Log", ["average and best apples"]),
              ("Learn", ["update the network 32 times,", "2,048 moves at a time"]),
              ("Reached the target?", ["5 million moves by default"])]
    last = 2 * 6 * step
    for i, ((x, y), (name, lines)) in enumerate(zip(places, stages)):
        d.node(x, y, 210, 90, name, lines, lit=[((i + 6 * lap) * step, (i + 6 * lap) * step + dwell) for lap in (0, 1)])
    ends = [[(255, 85), (333, 85)], [(545, 85), (623, 85)], [(730, 130), (730, 178)],
            [(625, 225), (547, 225)], [(335, 225), (257, 225)], [(150, 180), (150, 132)]]
    for i, points in enumerate(ends):
        runs = [((i + 6 * lap) * step + dwell - .2, (i + 6 * lap + 1) * step + .15) for lap in (0, 1)]
        d.edge(points, runs[:1] if i == 5 else runs)
    d.edge([(150, 270), (150, 342), (333, 342)], [(last - travel - .2, last + .25)])
    d.node(440, 342, 210, 66, "Finished", ["saves latest.zip"], lit=[(last + .1, last + 1.7)])
    d.text(162, 161, "no", 13, anchor="start")
    d.text(162, 300, "yes", 13, anchor="start")
    d.save()


def one_move():
    beat, start = 1.0, .4
    P, E, G = 150, 440, 730
    messages = [(P, E, "which moves are legal?"), (E, G, "legal_moves()"), (G, E, "four true/false values"),
                (E, P, "the legal moves"), None, (P, E, "the chosen move"), (E, G, "step(action)"),
                (G, E, "was an apple eaten?"), (E, G, "reset(), if the game ended"),
                (E, P, "new grid, reward, game over?")]
    d = Diagram("one-move", 880, 600, start + beat * len(messages) + .8, "The steps in a single training move")
    for x in (P, E, G):
        d.back.append(f'<path d="M{x} 86V578" stroke="{LINE}" stroke-width="1.5" stroke-dasharray="3 6"/>')
    busy = {P: [], E: [], G: []}
    for i, message in enumerate(messages):
        t, y = start + i * beat, 128 + 48 * i
        if message is None:
            d.node(P, y - 4, 190, 34, "picks one of them", lit=[(t, t + .5)])
            continue
        a, b, words = message
        busy[b].append(t + .55)
        way = 1 if b > a else -1
        d.edge([(a + 5 * way, y), (b - 5 * way, y)], [(t, t + .9)])
        x = (a + b) / 2
        d.text(x, y - 10, words)
        d.text(x, y - 10, words, color=HEAD, extra=f' class="{d.lit([(t, t + .8)], .12, .2)}" opacity="0" aria-hidden="true"')
    for x, name, file in ((P, "MaskablePPO", "the agent"), (E, "SnakeVecEnv", "rl/env.py"), (G, "SnakeGame", "game/rules.py")):
        # A participant lights up when a message reaches it
        d.node(x, 52, 200, 66, name, [file], lit=[(t, t + .3) for t in busy[x]])
    d.save()


def watching():
    d = Diagram("watching", 880, 260, 5, "Training writes live.pt, and the game window reads it")
    for x, w, name in ((20, 220, "Training program"), (470, 390, "Window program")):
        d.back.append(f'<rect x="{x}" y="24" width="{w}" height="170" rx="16" fill="{PANEL}" fill-opacity=".45" stroke="{TILE}" stroke-width="1.5"/>')
        d.text(x + 18, 52, name, 14, anchor="start", weight=600)
    d.node(130, 125, 170, 72, "rl/train.py", ["keeps training"], lit=[(.1, .7)])
    d.node(355, 125, 150, 72, "live.pt", ["weights and stats"], "file", lit=[(1.3, 1.9)])
    d.node(570, 125, 160, 72, "rl/live.py", ["loads the new agent"], lit=[(2.9, 3.4)])
    d.node(765, 125, 150, 72, "game/play.py", ["shows it playing"], lit=[(3.9, 4.5)])
    d.edge([(215, 125), (278, 125)], [(.5, 1.6)])
    d.edge([(430, 125), (488, 125)], [(2.1, 3.1)])
    d.edge([(650, 125), (688, 125)], [(3.3, 4.2)])
    # The window checks the file every second
    d.text(570, 228, "checks for a new one every second", 13)
    d.text(130, 228, "writes every 5 seconds or so", 13)
    for x, period in ((130, 5), (570, 1)):
        cls = d.animate([(0, "opacity:1"), (period * .12, "opacity:1"), (min(period * .6, 1), "opacity:.15"), (period, "opacity:.15")], period)
        d.front.append(f'<circle class="{cls}" cx="{x}" cy="{206}" r="4" fill="{HEAD}"/>')
    d.save()


def demo_game():
    """A short game by the greedy bot that ends on an apple and stays alive."""
    for seed in range(500):
        game, frames = make_game(seed=seed), []
        for _ in range(48):
            legal, action = game.legal_moves(), greedy_move(game)
            apple, tail = game.apple, list(game.body)
            ate = game.step(action)
            if game.over:
                break
            frames.append((tail, apple, legal, action, ate))
            if game.score >= 5 and len(frames) >= 30:
                return frames
    raise SystemExit("no suitable demo game found")


def network():
    frames = demo_game()
    tick = .5
    total = tick * len(frames) + 1.5
    d = Diagram("network", 880, 400, total, "The network turns the grid into a choice of move")

    # The board, and a real game played on it
    cell, left, top = 22, 28, 62
    for i in range(144):
        r, c = divmod(i, 12)
        d.back.append(f'<rect x="{left + c * cell}" y="{top + r * cell}" width="{cell}" height="{cell}" fill="{TILE if (r + c) % 2 else "#1b2336"}"/>')
    spot = lambda i: (left + (i % 12 + .5) * cell, top + (i // 12 + .5) * cell)
    first = list(reversed(frames[0][0]))
    neighbours = make_game().neighbours
    route = first + [neighbours[f[0][0]][f[3]] for f in frames]
    path = "M" + "L".join(f"{x:g} {y:g}" for x, y in map(spot, route))
    gap = cell * (len(route) + 10)
    style = lambda size, front: f"stroke-dasharray:{size}px {gap}px;stroke-dashoffset:{size - front}px"
    length, front = cell * (len(first) - 1), cell * (len(first) - 1)
    body, head = [(0, style(length, front))], [(0, style(1, front))]
    for i, frame in enumerate(frames, 1):
        front += cell
        length += cell if frame[4] else 0
        body.append((i * tick, style(length, front)))
        head.append((i * tick, style(1, front)))
    body.append((total, body[-1][1]))
    head.append((total, head[-1][1]))
    apples, since = [], 0
    for i, frame in enumerate(frames, 1):
        if frame[4]:
            apples.append((frame[1], since, i * tick))
            since = i * tick
    for at, a, b in apples:
        x, y = spot(at)
        cls = d.animate([(0, f"opacity:{int(a == 0)}"), (a, f"opacity:{int(a == 0)}"), (a + .01, "opacity:1"),
                         (b, "opacity:1"), (b + .01, "opacity:0"), (total, "opacity:0")])
        d.back.append(f'<circle class="{cls}" cx="{x:g}" cy="{y:g}" r="7" fill="{APPLE}" opacity="{int(a == 0)}"/>')
    for points, thickness, color in ((body, 16, "#3a9fbd"), (head, 18, HEAD)):
        d.back.append(f'<path class="{d.animate(points)}" d="{path}" fill="none" stroke="{color}" stroke-width="{thickness}" '
                      f'stroke-linecap="round" stroke-linejoin="round" style="{points[0][1]}"/>')
    d.text(left, 44, "Grid", 16, TEXT, "start", 600)
    d.text(left + 264, 44, "5 x 12 x 12", 13, anchor="end")
    d.text(left + 132, 354, "body, when it clears, head, tail, apple", 13)

    # The layers, with a pulse passing through on every move
    def pulse(order, shape):
        a = tick * order * .13
        cls = d.animate([(0, "opacity:0"), (a, "opacity:0"), (a + .04, "opacity:1"), (a + .2, "opacity:0"), (tick, "opacity:0")], tick)
        d.front.append(f'<g class="{cls}" opacity="0" fill="{HEAD}" fill-opacity=".35" stroke="{HEAD}" stroke-width="2">{shape}</g>')
    mid = 194
    d.edge([(296, mid), (324, mid)])
    for i in range(3):
        x = 328 + 92 * i
        for k in (2, 1, 0):
            d.front.append(f'<rect x="{x + 6 * k}" y="{mid - 26 - 6 * k}" width="52" height="52" rx="6" fill="{PANEL}" stroke="{BLUE}" stroke-opacity=".7" stroke-width="1.5"/>')
        pulse(i, f'<rect x="{x}" y="{mid - 26}" width="52" height="52" rx="6"/>')
        d.text(x + 30, mid + 52, f"Conv {i + 1}", 14, TEXT, weight=600)
        d.text(x + 30, mid + 72, "64 filters", 13)
        d.edge([(x + 66, mid), (x + 88, mid)])
    bar = f'x="606" y="{mid - 60}" width="22" height="120" rx="8"'
    d.front.append(f'<rect {bar} fill="{PANEL}" stroke="{BLUE}" stroke-opacity=".7" stroke-width="1.5"/>')
    pulse(3, f"<rect {bar}/>")
    d.text(617, mid - 92, "Fully connected", 14, TEXT, weight=600)
    d.text(617, mid - 72, "256 units", 13)

    # The outputs
    d.edge([(628, mid), (660, mid), (660, 146), (684, 146)])
    d.edge([(628, mid), (660, mid), (660, 300), (684, 300)])
    cx, cy = 770, 146
    d.text(cx, 44, "Policy", 16, TEXT, weight=600)
    d.text(cx, 64, "picks the move", 13)
    for action, (dx, dy) in enumerate(((0, -1), (1, 0), (0, 1), (-1, 0))):
        x, y = cx + dx * 50, cy + dy * 50
        key = f'<rect x="{x - 21}" y="{y - 21}" width="42" height="42" rx="9"/>'
        arrow = f'<path d="M0 -9L9 7H-9Z" transform="translate({x} {y}) rotate({90 * action})"/>'
        d.front.append(f'<g fill="{PANEL}" stroke="{LINE}" stroke-width="1.5">{key}</g><g fill="{MUTED}">{arrow}</g>')
        for color, ink, on in ((HEAD, BACKDROP, [f[3] == action for f in frames]),
                               ("#4a2029", APPLE, [not f[2][action] for f in frames])):
            if any(on):
                steps = [(i * tick, f"opacity:{int(v)}") for i, v in enumerate(on)]
                steps += [(len(on) * tick, "opacity:0"), (total, "opacity:0")]
                cls = d.animate(steps, timing="step-end")
                d.front.append(f'<g class="{cls}" opacity="0"><g fill="{color}">{key}</g><g fill="{ink}">{arrow}</g></g>')
    d.node(cx, 300, 168, 66, "Value", ["used only in training"])
    for x, color, words in ((425, HEAD, "chosen"), (517, APPLE, "blocked")):
        d.front.append(f'<rect x="{x}" y="343" width="12" height="12" rx="3" fill="{color}"/>')
        d.text(x + 19, 354, words, 13, anchor="start")
    d.save()


def dependencies():
    # name: (x, y, width, kind)
    boxes = {"evaluate.py": (110, 70, 130, "rl"), "train.py": (330, 70, 130, "rl"),
             "tune.py + tuning/": (600, 70, 170, "rl"), "play.py": (800, 70, 130, "game"),
             "live.py": (330, 190, 130, "rl"), "agent.py": (500, 310, 130, "rl"), "view.py": (800, 310, 130, "game"),
             "env.py": (150, 420, 130, "rl"), "network.py": (330, 420, 130, "rl"), "rules.py": (150, 530, 130, "game")}
    # (from, to, path, imported only when needed)
    imports = [
        ("train.py", "live.py", [(330, 98), (330, 162)], False),
        ("train.py", "agent.py", [(395, 70), (450, 70), (450, 282)], False),
        ("tune.py + tuning/", "agent.py", [(540, 98), (540, 282)], False),
        ("tune.py + tuning/", "evaluate.py", [(600, 42), (600, 22), (110, 22), (110, 42)], False),
        ("evaluate.py", "env.py", [(130, 98), (130, 392)], False),
        ("evaluate.py", "rules.py", [(60, 98), (60, 530), (83, 530)], False),
        ("agent.py", "network.py", [(470, 338), (470, 420), (397, 420)], False),
        ("agent.py", "env.py", [(520, 338), (520, 470), (255, 470), (255, 410), (217, 410)], False),
        ("env.py", "rules.py", [(150, 448), (150, 502)], False),
        ("live.py", "env.py", [(280, 218), (280, 330), (180, 330), (180, 392)], True),
        ("live.py", "network.py", [(330, 218), (330, 392)], True),
        ("play.py", "view.py", [(800, 98), (800, 282)], False),
        ("play.py", "rules.py", [(850, 98), (850, 575), (150, 575), (150, 560)], False),
        ("play.py", "live.py", [(735, 70), (700, 70), (700, 190), (397, 190)], True),
        ("play.py", "env.py", [(770, 98), (770, 495), (230, 495), (230, 435), (217, 435)], True),
    ]
    # Each program in turn: everything it imports lights up, level by level
    step, start = 1.05, .3
    plans = []
    for root in ("train.py", "evaluate.py", "tune.py + tuning/", "play.py"):
        level, queue = {root: 0}, [root]
        while queue:
            here = queue.pop(0)
            for a, b, _, _ in imports:
                if a == here and b not in level:
                    level[b] = level[here] + 1
                    queue.append(b)
        plans.append((start, level))
        start += (max(level.values()) + 1) * step + .7
    d = Diagram("dependencies", 880, 640, start, "Which files import which")
    for name, (x, y, width, kind) in boxes.items():
        d.node(x, y, width, 56, name, kind=kind,
               lit=[(t + level[name] * step, t + level[name] * step + .8) for t, level in plans if name in level])
    for a, b, points, lazy in imports:
        runs = [(t + level[a] * step + .3, t + level[a] * step + 1.1) for t, level in plans if a in level]
        d.edge(points, runs, dashed=lazy)
    # Legend
    for x, color, words in ((30, BLUE, "rl/"), (90, HEAD, "game/")):
        d.front.append(f'<rect x="{x}" y="608" width="12" height="12" rx="3" fill="{color}"/>')
        d.text(x + 19, 619, words, 13, anchor="start")
    for x, dash, words in ((570, "", "always imports"), (720, "5 4", "only when needed")):
        d.front.append(f'<path d="M{x - 30} 615H{x - 4}" stroke="{MUTED}" stroke-width="2" stroke-dasharray="{dash}"/>')
        d.text(x + 4, 619, words, 13, anchor="start")
    d.save()


# Positions from one game by the trained agent (models/snake after 15 million moves), with the
# probabilities and value it gave: (apples eaten, body from head to tail, apple, [up, right, down, left], value).
# The agent isn't in git, so they're kept here rather than recomputed.
DECISIONS = [
    (9, [15, 14, 26, 38, 39, 51, 52, 53, 54, 55, 56, 57], 129, [.005, .898, .097, 0], 8.15),
    (18, [57, 69, 81, 93, 105, 117, 129, 141, 140, 139, 138, 137, 136, 135, 134, 133, 121, 109, 97, 85, 73],
     108, [.775, .002, 0, .223], 6.98),
    (13, [41, 42, 43, 44, 45, 33, 34, 22, 23, 11, 10, 9, 21, 20, 32, 31], 111, [0, 0, .569, .43], 8.07),
    (24, [24, 12, 13, 14, 26, 27, 28, 40, 52, 64, 76, 88, 100, 101, 89, 90, 78, 66, 54, 55, 56, 57, 45, 44,
          32, 31, 19], 11, [0, .133, .867, 0], 6.54),
]


def decision():
    from collections import deque
    from rl.env import observe

    scene = 5.0
    total = scene * len(DECISIONS)
    d = Diagram("decision", 880, 470, total,
                "The grid becomes 720 numbers, and the network gives a probability for each move and a value for the position")
    mid = 214
    names = ["up", "right", "down", "left"]
    layer_colors = [BLUE, GOLD, HEAD, "#c48bff", APPLE]
    layer_names = ["body", "clears", "head", "tail", "apple"]
    d.css.append(".bar{transform-box:fill-box;transform-origin:left center}")

    # Headings
    for x, words in ((110, "The grid"), (272, "5 layers"), (406, "720 numbers"), (552, "Neural network"),
                     (758, "Policy head")):
        d.text(x, 52, words, 16, TEXT, weight=600)
    d.text(758, 72, "what should I do?", 13)
    for top_, height in ((106, 236), (352, 92)):
        d.back.append(f'<rect x="640" y="{top_}" width="236" height="{height}" rx="14" fill="{PANEL}" fill-opacity=".45" '
                      f'stroke="{TILE}" stroke-width="1.5"/>')
    d.text(656, 380, "Value head", 16, TEXT, "start", 600)
    d.text(656, 401, "how good is this position?", 13, anchor="start")
    d.text(656, 421, "only used in training", 13, anchor="start")

    # The board, layers and numbers, drawn empty; each scene fills in its own cells
    cell, left, top = 15, 20, mid - 90
    d.back.append(f'<defs><pattern id="board" width="{2 * cell}" height="{2 * cell}" patternUnits="userSpaceOnUse">'
                  f'<rect width="{2 * cell}" height="{2 * cell}" fill="#1b2336"/><rect width="{cell}" height="{cell}" fill="{TILE}"/>'
                  f'<rect x="{cell}" y="{cell}" width="{cell}" height="{cell}" fill="{TILE}"/></pattern>'
                  f'<pattern id="small" width="4" height="4" patternUnits="userSpaceOnUse"><rect width="3.2" height="3.2" fill="{TILE}"/></pattern>'
                  f'<pattern id="flat" width="5" height="5" patternUnits="userSpaceOnUse"><rect width="4" height="4" fill="{TILE}"/></pattern></defs>')
    d.back.append(f'<rect x="{left}" y="{top}" width="{12 * cell}" height="{12 * cell}" fill="url(#board)"/>')
    spot = lambda i: (left + (i % 12 + .5) * cell, top + (i // 12 + .5) * cell)
    lx, ltop = 230, [74 + 58 * k for k in range(5)]
    for k in range(5):
        d.back.append(f'<rect x="{lx}" y="{ltop[k]}" width="48" height="48" fill="url(#small)" transform="translate(.4 .4)"/>')
        d.text(lx + 56, ltop[k] + 28, layer_names[k], 12, layer_colors[k], anchor="start")
    fx, ftop, per_row = 356, mid - 90, 20
    d.back.append(f'<rect x="{fx}" y="{ftop}" width="100" height="180" fill="url(#flat)"/>')
    d.text(406, ftop + 202, "5 x 12 x 12", 13)

    # The network: a sketch, the real one is in network.svg
    columns = [(492, [mid + 26 * (j - 2) for j in range(5)]), (532, [mid + 24 * (j - 3) for j in range(7)]),
               (572, [mid + 24 * (j - 3) for j in range(7)]), (612, [mid + 50 * (j - 1.5) for j in range(4)])]
    value_y = 397
    for (xa, ya), (xb, yb) in zip(columns[:3] + columns[2:3], columns[1:] + [(612, [value_y])]):
        for a in ya:
            for b in yb:
                d.back.append(f'<path d="M{xa} {a}L{xb} {b}" stroke="{LINE}" stroke-opacity=".45" stroke-width="1"/>')
    d.back.append(f'<path d="M618 {value_y}H640" stroke="{LINE}" stroke-width="1.5"/>')
    for x, ys in columns + [(612, [value_y])]:
        for y in ys:
            d.front.append(f'<circle cx="{x}" cy="{y:g}" r="6" fill="{PANEL}" stroke="{BLUE}" stroke-opacity=".8" stroke-width="1.5"/>')
    d.text(512, mid + 126, "3 conv layers,", 13)
    d.text(512, mid + 144, "256 units", 13)

    # The four moves, one row each, lined up with the network's outputs
    rows = columns[-1][1]
    for action, y in enumerate(rows):
        d.back.append(f'<path d="M618 {y:g}H650" stroke="{LINE}" stroke-width="1.5"/>')
        key = f'<rect x="654" y="{y - 14:g}" width="28" height="28" rx="7" fill="{PANEL}" stroke="{LINE}" stroke-width="1.5"/>'
        arrow = f'<path d="M0 -6L6 5H-6Z" fill="{MUTED}" transform="translate(668 {y:g}) rotate({90 * action})"/>'
        d.front.append(key + arrow)
        d.text(690, y + 5, names[action], 13, TEXT, anchor="start")
        d.back.append(f'<rect x="736" y="{y - 6:g}" width="90" height="12" rx="6" fill="{TILE}"/>')

    # Connectors, with a snake running along each in every scene
    starts = [k * scene for k in range(len(DECISIONS))]
    d.edge([(204, mid), (224, mid)], [(t + .3, t + .8) for t in starts])
    d.edge([(330, mid), (350, mid)], [(t + 1.1, t + 1.6) for t in starts])
    d.edge([(462, mid), (482, mid)], [(t + 1.9, t + 2.4) for t in starts])
    # A pulse through the network, column by column
    for c, (x, ys) in enumerate(columns[:3]):
        cls = d.lit([(t + 2.3 + .25 * c, t + 2.5 + .25 * c) for t in starts], .08, .3)
        dots = "".join(f'<circle cx="{x}" cy="{y:g}" r="6"/>' for y in ys)
        d.front.append(f'<g class="{cls}" opacity="0" fill="{HEAD}" fill-opacity=".55" stroke="{HEAD}" stroke-width="1.5">{dots}</g>')

    for k, (score, body, apple, probs, value) in enumerate(DECISIONS):
        t0 = starts[k]
        game = make_game()
        game.body, game.occupied, game.apple = deque(body), set(body), apple
        legal, layers = game.legal_moves(), observe(game)
        choice = max(range(4), key=lambda a: probs[a])
        parts = []

        # The board
        path = "M" + "L".join(f"{x:g} {y:g}" for x, y in map(spot, reversed(body)))
        hx, hy = spot(body[0])
        ax, ay = spot(apple)
        parts.append(f'<circle cx="{ax:g}" cy="{ay:g}" r="5.5" fill="{APPLE}"/>'
                     f'<path d="{path}" fill="none" stroke="#3a9fbd" stroke-width="11" stroke-linecap="round" stroke-linejoin="round"/>'
                     f'<circle cx="{hx:g}" cy="{hy:g}" r="6.5" fill="{HEAD}"/>')
        parts.append(f'<text x="110" y="{top + 12 * cell + 26}" font-size="13" fill="{MUTED}" text-anchor="middle">'
                     f'{score} apples eaten</text>')

        # The layers and the flat list share the same numbers
        layer_cells, flat_cells = [], []
        for c in range(5):
            values = layers[c].reshape(-1)
            peak = values.max() or 1
            for i in map(int, values.nonzero()[0]):
                shade = .35 + .65 * values[i] / peak
                layer_cells.append(f'<rect x="{lx + .4 + 4 * (i % 12)}" y="{ltop[c] + .4 + 4 * (i // 12)}" width="3.2" height="3.2" '
                             f'fill="{layer_colors[c]}" opacity="{shade:.2f}"/>')
                j = c * 144 + i
                flat_cells.append(f'<rect x="{fx + 5 * (j % per_row)}" y="{ftop + 5 * (j // per_row)}" width="4" height="4" '
                                  f'fill="{layer_colors[c]}" opacity="{shade:.2f}"/>')
        parts.append(f'<g class="{d.lit([(t0 + .7, t0 + scene - .5)], .3, .05)}" opacity="0">' + "".join(layer_cells) + "</g>")
        parts.append(f'<g class="{d.lit([(t0 + 1.5, t0 + scene - .5)], .3, .05)}" opacity="0">' + "".join(flat_cells) + "</g>")

        # The probabilities
        for action, y in enumerate(rows):
            p = probs[action]
            if not legal[action]:
                words = f'<text x="781" y="{y + 4:g}" font-size="11" fill="{APPLE}" text-anchor="middle" font-weight="600">BLOCKED</text>'
                parts.append(f'<g class="{d.lit([(t0 + 2.9, t0 + scene - .5)], .2, .05)}" opacity="0">'
                             f'<rect x="736" y="{y - 6:g}" width="90" height="12" rx="6" fill="#4a2029"/>{words}</g>')
                label = "0"
            else:
                grow = d.animate([(0, "transform:scaleX(0)"), (t0 + 2.9, "transform:scaleX(0)"),
                                  (t0 + 3.6, "transform:scaleX(1)"), (t0 + scene - .1, "transform:scaleX(1)"),
                                  (t0 + scene - .05, "transform:scaleX(0)"), (total, "transform:scaleX(0)")],
                                 timing="ease-out")
                color = HEAD if action == choice else BLUE
                if p > 0:
                    parts.append(f'<rect class="bar {grow}" x="736" y="{y - 6:g}" width="{max(90 * p, 3):.1f}" height="12" rx="6" fill="{color}"/>')
                label = f"{p:.2f}" if p >= .01 else "&lt;0.01" if p > 0 else "0.00"
            parts.append(f'<text class="{d.lit([(t0 + 3.2, t0 + scene - .5)], .3, .05)}" opacity="0" x="834" y="{y + 5:g}" '
                         f'font-size="13" fill="{TEXT if legal[action] else APPLE}">{label}</text>')
            # How sure the network is shows in its output node too
            if p > 0:
                parts.append(f'<circle class="{d.lit([(t0 + 3.0, t0 + scene - .5)], .2, .05)}" opacity="0" cx="612" cy="{y:g}" r="6" '
                             f'fill="{HEAD}" fill-opacity="{.2 + .8 * p:.2f}"/>')

        # The value head's estimate
        parts.append(f'<g class="{d.lit([(t0 + 3.0, t0 + scene - .5)], .3, .05)}" opacity="0">'
                     f'<circle cx="612" cy="{value_y}" r="6" fill="{GOLD}"/>'
                     f'<text x="862" y="383" font-size="24" fill="{GOLD}" text-anchor="end" font-weight="600">'
                     f'+{value:.1f}</text></g>')

        # The choice: its row lights up, and the snake is shown where it goes
        y = rows[choice]
        nx, ny = spot(game.neighbours[body[0]][choice])
        pick = d.lit([(t0 + 3.8, t0 + scene - .5)], .25, .05)
        parts.append(f'<g class="{pick}" opacity="0">'
                     f'<rect x="646" y="{y - 20:g}" width="226" height="40" rx="10" fill="none" stroke="{HEAD}" stroke-width="2"/>'
                     f'<rect x="654" y="{y - 14:g}" width="28" height="28" rx="7" fill="{HEAD}"/>'
                     f'<path d="M0 -6L6 5H-6Z" fill="{BACKDROP}" transform="translate(668 {y:g}) rotate({90 * choice})"/>'
                     f'<text x="758" y="327" font-size="16" fill="{HEAD}" text-anchor="middle" font-weight="600">'
                     f'go {names[choice]}</text>'
                     f'<path d="M{hx:g} {hy:g}L{nx:g} {ny:g}" stroke="{HEAD}" stroke-width="3" stroke-dasharray="3 3"/>'
                     f'<circle cx="{nx:g}" cy="{ny:g}" r="6" fill="none" stroke="{HEAD}" stroke-width="2"/></g>')
        d.front.append(f'<g class="{d.lit([(t0, t0 + scene - .5)], .3, .4)}" opacity="0">' + "".join(parts) + "</g>")

    d.text(20, 426, "Real positions, probabilities and values from the trained agent.", 13, anchor="start")
    d.text(20, 446, "Blocked moves always get 0, and the agent goes the most likely way.", 13, anchor="start")
    d.save()


# The start of a game by the trained agent: its seed and first moves (0 up, 1 right, 2 down, 3 left).
# rules.py replays them, so the apples land where they did.
HERO_SEED = 1000
HERO_MOVES = (
    "2333232300000001222221121010000303011111112222222230000303303222222323230010100001010112323233333321"
    "1111111232323230003030011111112222230000333301111100003333332222222222300000030332222222211111111110"
    "0010000000033333333333222222221122211111111100000303330110333333011003233222112332321222111111111000"
    "0000000333333333332111111112222230333323332222211111111111000000000003333223003333332221232112332211"
    "22211111111100000330"
)


def hero():
    from collections import deque

    tick = 1 / 14  # seconds per move
    moves = [int(m) for m in HERO_MOVES]
    play = tick * len(moves)
    total = play + 2.2
    d = Diagram("hero", 560, 652, total, "The trained agent playing Snake")
    cell, left, top = 40, 40, 140
    d.css.append(".grow{transform-box:fill-box;transform-origin:left center}"
                 ".pop{transform-box:fill-box;transform-origin:center}")

    # Replay the game
    game = make_game(seed=HERO_SEED)
    route = list(reversed(game.body))
    lengths, apples, scores = [len(game.body)], [], [0]
    apple_since = 0.0
    for i, action in enumerate(moves, 1):
        apple = game.apple
        ate = game.step(action)
        assert not game.over, "the recorded game ends early"
        route.append(game.body[0])
        lengths.append(len(game.body))
        if ate:
            apples.append((apple, apple_since, i * tick))
            apple_since = i * tick
            scores.append(i * tick)
    apples.append((game.apple, apple_since, None))
    spot = lambda i: (left + (i % 12 + .5) * cell, top + (i // 12 + .5) * cell)

    # Header
    d.text(40, 62, "SNAKE", 28, TEXT, "start", 700)
    d.text(40, 88, "Played by the trained agent", 14, anchor="start")
    d.text(520, 50, "APPLES", 12, anchor="end", extra=' letter-spacing="1"')
    d.back.append(f'<rect x="40" y="104" width="480" height="5" rx="2.5" fill="{TILE}"/>')
    bar = [(0, f"transform:scaleX({3 / 144:.4f})")]
    for score, t in enumerate(scores[1:], 1):
        bar += [(t - .001, bar[-1][1]), (t + .25, f"transform:scaleX({(3 + score) / 144:.4f})")]
    bar += [(play + 1.4, bar[-1][1]), (play + 1.9, f"transform:scaleX({3 / 144:.4f})"), (total, bar[0][1])]
    d.front.append(f'<rect class="grow {d.animate(bar, timing="ease-out")}" x="40" y="104" width="480" height="5" rx="2.5" fill="{HEAD}"/>')
    for score, start in enumerate(scores):
        end = scores[score + 1] if score + 1 < len(scores) else play + 1.9
        frames = [(0, f"opacity:{int(score == 0)}"), (start, "opacity:1"), (end, "opacity:0"), (total, f"opacity:{int(score == 0)}")]
        d.front.append(f'<text class="{d.animate(frames, timing="step-end")}" opacity="{int(score == 0)}" x="520" y="86" '
                       f'font-size="30" fill="{HEAD}" text-anchor="end" font-weight="700">{score}</text>')

    # The board
    d.back.append(f'<defs><pattern id="tiles" width="{2 * cell}" height="{2 * cell}" patternUnits="userSpaceOnUse" x="{left}" y="{top}">'
                  f'<rect width="{2 * cell}" height="{2 * cell}" fill="#1b2336"/><rect width="{cell}" height="{cell}" fill="{TILE}"/>'
                  f'<rect x="{cell}" y="{cell}" width="{cell}" height="{cell}" fill="{TILE}"/></pattern>'
                  f'<radialGradient id="glow"><stop offset="0" stop-color="{APPLE}" stop-opacity=".55"/>'
                  f'<stop offset="1" stop-color="{APPLE}" stop-opacity="0"/></radialGradient></defs>')
    d.back.append(f'<rect x="{left - 16}" y="{top - 16}" width="{12 * cell + 32}" height="{12 * cell + 32}" rx="20" fill="{PANEL}"/>')
    d.back.append(f'<rect x="{left}" y="{top}" width="{12 * cell}" height="{12 * cell}" rx="10" fill="url(#tiles)"/>')
    show = d.lit([(0, play + 1.4)], .3, .5)
    scene = []

    # Apples, each with a glow, and a ring when it's eaten
    breathe = d.animate([(0, "transform:scale(.8)"), (.6, "transform:scale(1.15)"), (1.2, "transform:scale(.8)")], 1.2, "ease-in-out")
    for at, since, eaten in apples:
        x, y = spot(at)
        until = eaten if eaten is not None else total
        first = since == 0
        frames = [(0, f"opacity:{int(first)}"), (since, "opacity:1"), (until, "opacity:0" if eaten else "opacity:1"),
                  (total, f"opacity:{int(first or not eaten)}")]
        scene.append(f'<g class="{d.animate(frames, timing="step-end")}" opacity="{int(first)}">'
                     f'<circle class="pop {breathe}" cx="{x:g}" cy="{y:g}" r="24" fill="url(#glow)"/>'
                     f'<circle cx="{x:g}" cy="{y + 2:g}" r="12" fill="{APPLE}"/>'
                     f'<circle cx="{x - 4:g}" cy="{y - 2:g}" r="3.5" fill="#fff" fill-opacity=".45"/>'
                     f'<path d="M{x:g} {y - 9:g}q2 -6 8 -7q-1 6 -8 7z" fill="{HEAD}"/></g>')
        if eaten:
            ring = d.animate([(0, "opacity:0;transform:scale(.5)"), (eaten - .001, "opacity:0;transform:scale(.5)"),
                              (eaten, "opacity:1;transform:scale(.5)"), (eaten + .45, "opacity:0;transform:scale(1.9)"),
                              (total, "opacity:0;transform:scale(.5)")], timing="ease-out")
            scene.append(f'<circle class="pop {ring}" opacity="0" cx="{x:g}" cy="{y:g}" r="16" fill="none" stroke="{GOLD}" stroke-width="3"/>')

    # The snake: the route it takes, showing only the stretch it covers at each moment.
    # Layers from tail to head give it the game's blue-to-green colouring.
    path = "M" + "L".join(f"{x:g} {y:g}" for x, y in map(spot, route))
    gap = cell * (len(route) + 20)
    start = lengths[0] - 1  # where the head starts in the route
    layers = ((1, 34, "#0a1a2b", "round"), (1, 28, TAIL, "round"), (.75, 28, "#3192c4", "butt"), (.5, 28, "#3fadb6", "butt"),
              (.3, 28, "#4fd3a6", "butt"), (.12, 30, HEAD, "round"))
    for share, width, color, cap in layers:
        frames = []
        for i, length in enumerate(lengths):
            front = cell * (start + i)
            size = max(cell * (length - 1) * share, 1)
            frames.append((i * tick, f"stroke-dasharray:{size:g}px {gap}px;stroke-dashoffset:{size - front:g}px"))
        frames += [(total, frames[-1][1])]
        scene.append(f'<path class="{d.animate(frames)}" d="{path}" fill="none" stroke="{color}" stroke-width="{width}" '
                     f'stroke-linecap="{cap}" stroke-linejoin="round" style="{frames[0][1]}"/>')

    # Eyes, which follow the head and turn with it
    angle, frames = 0, []
    for i in range(len(lengths)):
        if i:
            turn = [-90, 0, 90, 180][moves[i - 1]]
            angle += (turn - angle + 180) % 360 - 180
        x, y = spot(route[start + i])
        frames.append((i * tick, f"transform:translate({x:g}px,{y:g}px) rotate({angle}deg)"))
    frames += [(total, frames[-1][1])]
    eye = lambda side: (f'<circle cx="3" cy="{8 * side}" r="5.5" fill="#fff"/>'
                        f'<circle cx="5" cy="{8 * side}" r="2.8" fill="{BACKDROP}"/>')
    scene.append(f'<g class="{d.animate(frames)}" style="{frames[0][1]}">{eye(-1)}{eye(1)}</g>')

    d.front.append(f'<g class="{show}">' + "".join(scene) + "</g>")
    d.save()


# Filter 49 of the trained agent's first conv layer: 3 x 3 weights for each of the 5 layers, and its bias
FILTER = [
    [[.32, .27, .01], [-.04, -.39, -.11], [-.24, -.46, -.37]],
    [[-.22, .15, .13], [.18, -.02, -.36], [-.11, -.08, -.09]],
    [[.18, .17, -.14], [.48, -.22, -.69], [-.08, -.03, .11]],
    [[-.28, -.37, -.18], [.17, -.07, -.01], [-.04, .05, .04]],
    [[.04, 0, -.03], [.02, .09, -.06], [-.1, .09, .48]],
]
FILTER_BIAS = -.01


def conv():
    import numpy as np
    from collections import deque
    from rl.env import observe

    score, body, apple, *_ = DECISIONS[0]
    game = make_game()
    game.body, game.occupied, game.apple = deque(body), set(body), apple
    layers = np.pad(observe(game), ((0, 0), (1, 1), (1, 1)))  # the border is the padding, all zeros
    weights = np.array(FILTER)
    # The filter at each position: one sum per layer, then all of them plus the bias
    parts = np.array([[[(layers[c, r:r + 3, k:k + 3] * weights[c]).sum() for c in range(5)]
                       for k in range(12)] for r in range(12)])
    sums = parts.sum(2) + FILTER_BIAS
    out = np.maximum(sums, 0)

    # Most positions go by quickly; at these the animation slows down to show the sums
    slow = {(1, 4): "beside the head", (4, 5): "on the body", (5, 5): "just below the body", (9, 8): "next to the apple"}
    quick, pause = .07, 2.6
    starts, t = {}, .6
    for r in range(12):
        for k in range(12):
            starts[r, k] = t
            t += pause if (r, k) in slow else quick
    total = t + 2.4
    d = Diagram("conv", 880, 548, total, "One filter of the first conv layer sliding over the five layers")
    d.css.append(".pop{transform-box:fill-box;transform-origin:center}")
    layer_colors = [BLUE, GOLD, HEAD, "#c48bff", APPLE]
    layer_names = ["body", "clears", "head", "tail", "apple"]

    def stepper(unit):
        """A class that jumps to each position in turn: translate by (column, row) x unit."""
        frames = [(0, "transform:translate(0px,0px)")]
        for (r, k), s in starts.items():
            frames.append((s, f"transform:translate({k * unit:g}px,{r * unit:g}px)"))
        frames.append((total, frames[1][1]))
        return d.animate(frames, timing="step-end")

    for x, words in ((86, "5 layers"), (203, "What it sees"), (295, "x the filter"), (370, "Each layer"),
                     (474, "Add up"), (720, "Output: a new layer")):
        d.text(x, 40, words, 15, TEXT, weight=600)
    d.text(720, 60, "one number for each position", 13)

    small, zoom, tops = 6, 22, [66 + 84 * c for c in range(5)]
    move_small = stepper(small)
    move_zoom = stepper(-zoom)
    for c in range(5):
        y0 = tops[c]
        # The layer, with the padding around it dotted
        d.back.append(f'<rect x="{56 - small}" y="{y0 - small}" width="{14 * small}" height="{14 * small}" rx="3" fill="none" '
                      f'stroke="{LINE}" stroke-dasharray="2 3"/>')
        cells = "".join(f'<rect x="{56 + small * k}" y="{y0 + small * r}" width="{small - .8}" height="{small - .8}" '
                        f'fill="{layer_colors[c] if layers[c, r + 1, k + 1] else TILE}" '
                        f'opacity="{.35 + .65 * layers[c, r + 1, k + 1] / layers[c].max() if layers[c, r + 1, k + 1] else 1:.2f}"/>'
                        for r in range(12) for k in range(12))
        d.back.append(cells)
        d.text(44, y0 + 40, layer_names[c], 12, layer_colors[c], "end")
        d.front.append(f'<rect class="{move_small}" x="{56 - small}" y="{y0 - small}" width="{3 * small}" height="{3 * small}" '
                       f'fill="none" stroke="{TEXT}" stroke-width="1.5"/>')

        # What the window sees, enlarged: the whole padded layer moves behind a 3 x 3 opening
        zx, zy = 170, y0 + 3
        d.back.append(f'<clipPath id="see{c}"><rect x="{zx}" y="{zy}" width="{3 * zoom}" height="{3 * zoom}"/></clipPath>')
        inside = []
        for r in range(14):
            for k in range(14):
                v = layers[c, r, k]
                x, y = zx + k * zoom, zy + r * zoom
                if r in (0, 13) or k in (0, 13):
                    inside.append(f'<rect x="{x}" y="{y}" width="{zoom - 2}" height="{zoom - 2}" fill="{BACKDROP}"/>')
                elif v:
                    inside.append(f'<rect x="{x}" y="{y}" width="{zoom - 2}" height="{zoom - 2}" fill="{layer_colors[c]}" '
                                  f'opacity="{.35 + .65 * v / layers[c].max():.2f}"/>'
                                  f'<text x="{x + 10}" y="{y + 14}" font-size="9" fill="{BACKDROP}" text-anchor="middle" '
                                  f'font-weight="700">{"1" if v == 1 else f"{v:.2f}"[1:]}</text>')
        tiles = "".join(f'<rect x="{zx + k * zoom}" y="{zy + r * zoom}" width="{zoom - 2}" height="{zoom - 2}" fill="{TILE}"/>'
                        for r in range(3) for k in range(3))
        d.back.append(f'<g clip-path="url(#see{c})">{tiles}<g class="{move_zoom}">{"".join(inside)}</g></g>')
        d.back.append(f'<rect x="{zx - 3}" y="{zy - 3}" width="{3 * zoom + 4}" height="{3 * zoom + 4}" rx="4" fill="none" stroke="{TEXT}" stroke-width="1.5"/>')

        # The filter's weights for this layer: green adds, red takes away
        d.text(250, zy + 38, "x", 15, MUTED)
        wx = 262
        for r in range(3):
            for k in range(3):
                w = weights[c, r, k]
                x, y = wx + k * zoom, zy + r * zoom
                d.back.append(f'<rect x="{x}" y="{y}" width="{zoom - 2}" height="{zoom - 2}" rx="3" '
                              f'fill="{HEAD if w > 0 else APPLE}" fill-opacity="{.08 + .8 * abs(w) / .7:.2f}"/>')
                d.text(x + 10, y + 14, f"{w:+.2f}".replace("0.", ".").replace("+.00", "0"), 8.5, TEXT)
        d.text(340, zy + 38, "=", 15, MUTED)
        # Lines gathering the layers into one sum
        d.back.append(f'<path d="M398 {zy + 33}C430 {zy + 33} 420 266 452 266" fill="none" stroke="{LINE}" stroke-width="1.5"/>')

    # The sum, the ReLU and the output
    d.node(474, 266, 72, 56, "Σ", ["+ bias"])
    d.edge([(510, 266), (530, 266)])
    d.node(566, 266, 72, 56, "ReLU", ["below 0 → 0"])
    d.edge([(602, 266), (606, 266)])
    ox, oy, big = 612, 146, 18
    d.back.append(f'<rect x="{ox - 6}" y="{oy - 6}" width="{12 * big + 12}" height="{12 * big + 12}" rx="10" fill="{PANEL}"/>')
    for r in range(12):
        for k in range(12):
            d.back.append(f'<rect x="{ox + k * big}" y="{oy + r * big}" width="{big - 2}" height="{big - 2}" rx="2" fill="{TILE}"/>')
            v = out[r, k]
            at = starts[r, k] + (1.7 if (r, k) in slow else 0)
            frames = [(0, "opacity:0"), (at, "opacity:1"), (total - .5, "opacity:1"), (total - .1, "opacity:0"), (total, "opacity:0")]
            cls = d.animate(frames, timing="step-end")
            fill = (f'fill="{HEAD}" fill-opacity="{.25 + .75 * v / out.max():.2f}"' if v > .005 else f'fill="#2a3550"')
            d.front.append(f'<rect class="{cls}" opacity="0" x="{ox + k * big}" y="{oy + r * big}" width="{big - 2}" height="{big - 2}" rx="2" {fill}/>')
    d.front.append(f'<rect class="{stepper(big)}" x="{ox - 2}" y="{oy - 2}" width="{big + 2}" height="{big + 2}" rx="4" '
                   f'fill="none" stroke="{TEXT}" stroke-width="2"/>')

    # At the slow positions, the numbers
    for (r, k), where in slow.items():
        s = starts[r, k]
        texts = [f'<text x="378" y="{tops[c] + 3 + 38}" font-size="13" fill="{TEXT}" text-anchor="middle">{round(parts[r, k, c], 2) + 0.0:+.2f}</text>'
                 for c in range(5)]
        d.front.append(f'<g class="{d.lit([(s + .35, s + pause - .3)], .2, .2)}" opacity="0">{"".join(texts)}</g>')
        d.front.append(f'<g class="{d.lit([(s + .9, s + pause - .3)], .2, .2)}" opacity="0">'
                       f'<rect x="444" y="298" width="60" height="22" rx="6" fill="{BACKDROP}"/>'
                       f'<text x="474" y="314" font-size="14" fill="{GOLD}" text-anchor="middle" font-weight="600">{sums[r, k]:+.2f}</text></g>')
        d.front.append(f'<g class="{d.lit([(s + 1.4, s + pause - .3)], .2, .2)}" opacity="0">'
                       f'<rect x="536" y="298" width="60" height="22" rx="6" fill="{BACKDROP}"/>'
                       f'<text x="566" y="314" font-size="14" fill="{HEAD if out[r, k] > 0 else MUTED}" text-anchor="middle" '
                       f'font-weight="600">{out[r, k]:.2f}</text></g>')
        d.front.append(f'<text class="{d.lit([(s + .2, s + pause - .3)], .2, .2)}" opacity="0" x="720" y="400" font-size="14" '
                       f'fill="{TEXT}" text-anchor="middle">{where}</text>')

    d.text(720, 430, "Bright: the filter found its pattern here", 13)
    d.text(20, 512, "This is filter 49 of the 64 in conv 1, with its real weights, on a real position. Each filter makes its own layer, "
                    "so conv 1 turns", 13, anchor="start")
    d.text(20, 532, "5 layers into 64. Conv 2 and conv 3 do the same over those 64 layers, so later filters can find bigger patterns.",
           13, anchor="start")
    d.save()


# Two moves from one game by the trained agent, and what PPO's target for each turned out to be.
# values: the value head's estimate at this move and the 10 after it. events: what happened on each of those moves.
LEARNING = [
    dict(move=434, body=[54, 42, 30, 18, 19, 20, 21, 22, 23, 35, 47, 59, 71, 83, 95, 107, 119, 131, 143, 142, 141, 140, 139,
                         127, 115, 103, 102, 114, 126, 125, 113, 101, 89, 77, 65, 53, 41, 29, 17],
         apple=134, action=2, probs=[0, .447, .553, 0], target=5.01, events={},
         values=[3.54, 3.46, 3.39, 3.65, 4.22, 4.59, 5.01, 5.8, 5.75, 5.73, 5.71]),
    dict(move=493, body=[12, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 22, 34, 33, 45, 46, 58, 59, 71, 83, 95, 107, 119, 131, 143, 142,
                         141, 140, 139, 138, 137, 136, 135, 134, 133, 132, 120, 108, 96, 84, 72, 73],
         apple=24, action=2, probs=[0, .006, .994, 0], target=3.16, events={0: "apple", 10: "trapped"},
         values=[6.97, 5.27, 5.55, 5.37, 5.5, 5.66, 5.74, 5.77, 6.05, 6.22, 5.91]),
]


def learning():
    scene = 11.0
    total = scene * len(LEARNING)
    d = Diagram("learning", 880, 560, total, "How the value head's guess is checked against what happened, and how both heads learn from it")
    names = ["up", "right", "down", "left"]
    d.css.append(".grow{transform-box:fill-box;transform-origin:left center}")

    # Fixed layout
    d.text(97, 40, "The position", 15, TEXT, weight=600)
    d.text(265, 40, "Value head", 15, TEXT, weight=600)
    d.text(265, 60, "how good is this?", 13)
    d.text(612, 40, "What happened over the next 10 moves", 15, TEXT, weight=600)
    cell, bx, by = 12, 25, 76
    d.back.append(f'<defs><pattern id="b" width="{2 * cell}" height="{2 * cell}" patternUnits="userSpaceOnUse" x="{bx}" y="{by}">'
                  f'<rect width="{2 * cell}" height="{2 * cell}" fill="#1b2336"/><rect width="{cell}" height="{cell}" fill="{TILE}"/>'
                  f'<rect x="{cell}" y="{cell}" width="{cell}" height="{cell}" fill="{TILE}"/></pattern></defs>')
    d.back.append(f'<rect x="{bx}" y="{by}" width="{12 * cell}" height="{12 * cell}" fill="url(#b)"/>')
    spot = lambda i: (bx + (i % 12 + .5) * cell, by + (i // 12 + .5) * cell)
    d.node(265, 148, 130, 96, "", [])
    # The timeline: 11 moves, the value head's estimate at each, and what each move brought
    tx = [400 + 42 * i for i in range(11)]
    base, chart_top, chart_bottom = 222, 84, 190
    scale = lambda v: chart_bottom - (chart_bottom - chart_top) * v / 8
    for v in (0, 4, 8):
        d.back.append(f'<path d="M{tx[0] - 14} {scale(v):g}H{tx[-1] + 14}" stroke="{TILE}" stroke-width="1"/>')
        d.text(tx[0] - 20, scale(v) + 4, str(v), 11, anchor="end")
    d.back.append(f'<path d="M{tx[0]} {base}H{tx[-1]}" stroke="{LINE}" stroke-width="2"/>')
    for i, x in enumerate(tx):
        d.back.append(f'<circle cx="{x}" cy="{base}" r="5" fill="{PANEL}" stroke="{LINE}" stroke-width="1.5"/>')
        d.text(x, base + 22, "now" if i == 0 else f"+{i}", 11)
    d.text(tx[-1] + 26, scale(8) - 10, "value head's estimate", 11, anchor="end")

    # Bottom row
    d.back.append(f'<rect x="20" y="300" width="250" height="160" rx="14" fill="{PANEL}" fill-opacity=".45" stroke="{TILE}" stroke-width="1.5"/>')
    d.text(36, 326, "Target", 15, TEXT, "start", 600)
    d.text(36, 346, "what the move was really worth", 13, anchor="start")
    for x, title, line in ((290, "Value head learns", "its guess moves towards the target"),
                           (590, "Policy head learns", "the move it made becomes...")):
        d.back.append(f'<rect x="{x}" y="300" width="{280 if x == 290 else 270}" height="160" rx="14" fill="{PANEL}" '
                      f'fill-opacity=".45" stroke="{TILE}" stroke-width="1.5"/>')
        d.text(x + 16, 326, title, 15, TEXT, "start", 600)
        d.text(x + 16, 346, line, 13, anchor="start")
    # The value head's number line
    nx = lambda v: 310 + 240 * v / 10
    d.back.append(f'<path d="M{nx(0)} 400H{nx(10)}" stroke="{LINE}" stroke-width="2"/>')
    for v in range(0, 11, 2):
        d.back.append(f'<path d="M{nx(v):g} 395V405" stroke="{LINE}" stroke-width="1.5"/>')
    d.text(nx(0) - 2, 384, "0", 11)
    d.text(nx(10), 384, "10", 11)

    for k, ex in enumerate(LEARNING):
        t0 = k * scene
        parts = []
        value, target, values = ex["values"][0], ex["target"], ex["values"]
        error = target - value
        good = error > 0
        tone = HEAD if good else APPLE

        # The position
        body, apple, action = ex["body"], ex["apple"], ex["action"]
        path = "M" + "L".join(f"{x:g} {y:g}" for x, y in map(spot, reversed(body)))
        hx, hy = spot(body[0])
        ax, ay = spot(apple)
        nxt = make_game().neighbours[body[0]][action]
        mx, my = spot(nxt)
        parts.append(f'<circle cx="{ax:g}" cy="{ay:g}" r="4.5" fill="{APPLE}"/>'
                     f'<path d="{path}" fill="none" stroke="#3a9fbd" stroke-width="8" stroke-linecap="round" stroke-linejoin="round"/>'
                     f'<circle cx="{hx:g}" cy="{hy:g}" r="5" fill="{HEAD}"/>'
                     f'<path d="M{hx:g} {hy:g}L{mx:g} {my:g}" stroke="{HEAD}" stroke-width="2.5" stroke-dasharray="2 2"/>'
                     f'<text x="97" y="{by + 12 * cell + 20}" font-size="13" fill="{MUTED}" text-anchor="middle">'
                     f'move {ex["move"]}: goes {names[action]}</text>')
        # The prediction
        parts.append(f'<g class="{d.lit([(t0 + .6, t0 + scene - .5)], .3, .05)}" opacity="0">'
                     f'<text x="265" y="160" font-size="34" fill="{GOLD}" text-anchor="middle" font-weight="700">{value:.1f}</text>'
                     f'<text x="265" y="182" font-size="12" fill="{MUTED}" text-anchor="middle">its guess</text></g>')

        # Walking the timeline
        step, walk = .42, t0 + 1.4
        cursor = [(0, "opacity:0"), (walk - .01, "opacity:0")]
        for i, x in enumerate(tx):
            at = walk + i * step
            # The estimate at each move, joined to the one before
            y = scale(values[i])
            dot = f'<circle cx="{x}" cy="{y:g}" r="{4.5 if i else 6}" fill="{GOLD}"/>'
            if i:
                dot = f'<path d="M{tx[i - 1]} {scale(values[i - 1]):g}L{x} {y:g}" stroke="{GOLD}" stroke-width="2" stroke-opacity=".7"/>' + dot
            parts.append(f'<g class="{d.lit([(at, t0 + scene - .5)], .15, .05)}" opacity="0">{dot}'
                         f'<circle cx="{x}" cy="{base}" r="5" fill="{GOLD}"/></g>')
            event = ex["events"].get(i)
            if event:
                label = "+1 apple" if event == "apple" else "+1 apple, -1 trapped"
                color = HEAD if event == "apple" else APPLE
                mark = (f'<circle cx="{x}" cy="{base + 42}" r="7" fill="{APPLE}"/>' if event == "apple" else
                        f'<path d="M{x - 7} {base + 35}l14 14m0 -14l-14 14" stroke="{APPLE}" stroke-width="3" stroke-linecap="round"/>')
                parts.append(f'<g class="{d.lit([(at + .1, t0 + scene - .5)], .2, .05)}" opacity="0">{mark}'
                             f'<text x="{x}" y="{base + 66}" font-size="12" fill="{color}" text-anchor="{"start" if i == 0 else "end"}" '
                             f'font-weight="600">{label}</text></g>')
        if ex["events"].get(10) == "trapped":
            parts.append(f'<g class="{d.lit([(walk + 10 * step + .3, t0 + scene - .5)], .2, .05)}" opacity="0">'
                         f'<circle cx="{tx[-1] + 30}" cy="{scale(0):g}" r="5" fill="none" stroke="{APPLE}" stroke-width="2"/>'
                         f'<text x="{tx[-1] + 38}" y="{scale(0) - 10:g}" font-size="11" fill="{APPLE}" text-anchor="end">game over: 0</text></g>')
        if not ex["events"]:
            parts.append(f'<text class="{d.lit([(walk + 10 * step + .3, t0 + scene - .5)], .2, .05)}" opacity="0" x="{tx[5]}" '
                         f'y="{base + 56}" font-size="12" fill="{MUTED}" text-anchor="middle">no apples, but no danger, and '
                         f'the estimates went up</text>')

        # The target and the error
        reveal = walk + 11 * step + .4
        parts.append(f'<g class="{d.lit([(reveal, t0 + scene - .5)], .3, .05)}" opacity="0">'
                     f'<text x="36" y="392" font-size="34" fill="{TEXT}" font-weight="700">{target:.1f}</text>'
                     f'<text x="36" y="420" font-size="13" fill="{MUTED}">{target:.1f} - {value:.1f} = '
                     f'<tspan fill="{tone}" font-weight="700">{error:+.1f}</tspan></text>'
                     f'<text x="36" y="442" font-size="13" fill="{tone}">{"better" if good else "worse"} than it expected</text></g>')

        # The value head moves its guess towards the target
        learn = reveal + 1.0
        tgt = f'<circle cx="{nx(target):g}" cy="400" r="9" fill="none" stroke="{TEXT}" stroke-width="2"/>' \
              f'<text x="{nx(target):g}" y="384" font-size="12" fill="{TEXT}" text-anchor="middle">target</text>'
        parts.append(f'<g class="{d.lit([(learn - .4, t0 + scene - .5)], .3, .05)}" opacity="0">{tgt}</g>')
        slide = d.animate([(0, "transform:translate(0px,0px)"), (learn, "transform:translate(0px,0px)"),
                           (learn + 1.2, f"transform:translate({.3 * (nx(target) - nx(value)):.1f}px,0px)"),
                           (t0 + scene - .1, f"transform:translate({.3 * (nx(target) - nx(value)):.1f}px,0px)"),
                           (t0 + scene - .05, "transform:translate(0px,0px)"), (total, "transform:translate(0px,0px)")],
                          timing="ease-in-out")
        parts.append(f'<g class="{d.lit([(t0 + 1, t0 + scene - .5)], .3, .05)}" opacity="0"><g class="{slide}">'
                     f'<circle cx="{nx(value):g}" cy="400" r="7" fill="{GOLD}"/>'
                     f'<text x="{nx(value):g}" y="424" font-size="12" fill="{GOLD}" text-anchor="middle">guess</text></g></g>')
        parts.append(f'<text class="{d.lit([(learn, t0 + scene - .5)], .3, .05)}" opacity="0" x="306" y="450" font-size="12" '
                     f'fill="{MUTED}">loss = ({target:.1f} - {value:.1f})² = {error ** 2:.1f}</text>')

        # The policy head makes the move more or less likely
        p = ex["probs"][action]
        y = 398
        key = (f'<rect x="606" y="{y - 14}" width="28" height="28" rx="7" fill="{PANEL}" stroke="{LINE}" stroke-width="1.5"/>'
               f'<path d="M0 -6L6 5H-6Z" fill="{MUTED}" transform="translate(620 {y}) rotate({90 * action})"/>'
               f'<text x="644" y="{y + 5}" font-size="13" fill="{TEXT}">{names[action]}</text>'
               f'<rect x="690" y="{y - 6}" width="120" height="12" rx="6" fill="{TILE}"/>'
               f'<text x="818" y="{y + 5}" font-size="13" fill="{TEXT}">{p:.2f}</text>')
        nudge = 1.12 if good else .88
        grow = d.animate([(0, "transform:scaleX(1)"), (learn + .3, "transform:scaleX(1)"), (learn + 1.5, f"transform:scaleX({nudge})"),
                          (t0 + scene - .1, f"transform:scaleX({nudge})"), (t0 + scene - .05, "transform:scaleX(1)"),
                          (total, "transform:scaleX(1)")], timing="ease-in-out")
        parts.append(f'<g class="{d.lit([(t0 + .3, t0 + scene - .5)], .3, .05)}" opacity="0">{key}'
                     f'<rect class="grow {grow}" x="690" y="{y - 6}" width="{120 * p:.1f}" height="12" rx="6" fill="{BLUE}"/></g>')
        arrow = "M0 8V-8M-6 -2L0 -8L6 -2" if good else "M0 -8V8M-6 2L0 8L6 2"
        parts.append(f'<g class="{d.lit([(learn + .9, t0 + scene - .5)], .3, .05)}" opacity="0">'
                     f'<path d="{arrow}" transform="translate(620 436)" fill="none" stroke="{tone}" stroke-width="2.5" '
                     f'stroke-linecap="round" stroke-linejoin="round"/>'
                     f'<text x="636" y="441" font-size="14" fill="{tone}" font-weight="600">'
                     f'{"more" if good else "less"} likely next time</text></g>')

        d.front.append(f'<g class="{d.lit([(t0, t0 + scene - .5)], .3, .4)}" opacity="0">' + "".join(parts) + "</g>")

    d.text(20, 492, "Real moves, estimates and targets from the trained agent. The target adds up the rewards that followed, each worth 1% less",
           13, anchor="start")
    d.text(20, 512, "per move of waiting, and uses the value head's own later estimates for the rest of the game (GAE). The steps shown are",
           13, anchor="start")
    d.text(20, 532, "exaggerated: each update moves things only a little, using 2,048 moves at once.", 13, anchor="start")
    d.save()


# ---------------------------------------------------------------- tuning

def blend(a, b, t):
    """A colour part-way from hex colour a to b."""
    pa, pb = (int(a[i:i + 2], 16) for i in (1, 3, 5)), (int(b[i:i + 2], 16) for i in (1, 3, 5))
    return "#" + "".join(f"{round(x + (y - x) * t):02x}" for x, y in zip(pa, pb))


def grow(d, start, end, hold_until=None):
    """A class that stretches a bar from nothing to full width between start and end."""
    hold_until = hold_until or d.seconds - .4
    return d.animate([(0, "transform:scaleX(0)"), (start, "transform:scaleX(0)"), (end, "transform:scaleX(1)"),
                      (hold_until, "transform:scaleX(1)"), (d.seconds, "transform:scaleX(0)")])


def tuning():
    window = 3.4
    starts = [1.0 + k * window for k in range(3)]
    d = Diagram("tuning", 880, 460, starts[-1] + window + .6,
                "rl.tune runs the chosen strategy, which uses the Trainer and the Study, then checks the best agent on the test games")
    d.node(120, 80, 200, 66, "configs/tuning/", ["grid, ga or pbt .toml"], "file", lit=[(s - .9, s - .3) for s in starts])
    d.node(120, 220, 200, 72, "rl.tune", ["--strategy grid|ga|pbt"], lit=[(s - .4, s + .2) for s in starts])
    d.node(120, 380, 200, 72, "Final check", ["best agent on the test games,", "copied to models/tuned-*"],
           lit=[(s + window - .9, s + window - .3) for s in starts])
    ys = [110, 220, 330]
    for k, (name, file) in enumerate((("GridSearch", "grid.py"), ("GeneticAlgorithm", "genetic.py"),
                                      ("PopulationBasedTraining", "pbt.py"))):
        d.node(420, ys[k], 250, 66, name, [file], "rl", lit=[(starts[k] + .2, starts[k] + window - 1.2)])
    d.text(420, 52, "decides what to try", 13)
    d.node(735, 150, 220, 72, "Trainer", ["new agent, train, score,", "copy brain, change settings"],
           lit=[(s + .9, s + window - 1.3) for s in starts])
    d.node(735, 290, 220, 72, "Study", ["saves each result,", "so a search can resume"],
           lit=[(s + 1.2, s + window - 1.3) for s in starts])
    d.node(735, 405, 220, 60, "results/<study>/", ["results, agents, graphs"], "file", lit=[(s + 1.8, s + 2.3) for s in starts])
    d.edge([(120, 113), (120, 182)], [(s - .75, s - .2) for s in starts])
    for k, y in enumerate(ys):
        s = starts[k]
        d.edge([(220, 220), (298, 220)] if y == 220 else [(220, 220), (255, 220), (255, y), (293, y)], [(s - .15, s + .5)])
        d.edge([(545, y), (585, y), (585, 150), (623, 150)] if y != 150 else [(545, y), (623, y)], [(s + .5, s + 1.2)])
        d.edge([(545, y), (600, y), (600, 290), (623, 290)], [(s + .8, s + 1.5)])
    d.edge([(735, 326), (735, 373)], [(s + 1.4, s + 2.0) for s in starts])
    d.edge([(120, 256), (120, 342)], [(s + window - 1.4, s + window - .8) for s in starts])
    d.save()


# Real results of the searches run in December 2026 (results/ isn't in the repo, so they're copied here).
# Validation scores: average apples over the 100 validation games. Filling the board takes 141.
GRID_RESULTS = {0.995: 93.05, 0.998: 116.75, 0.999: 121.30}
GRID_TEST = 116.87

# One list per generation, best first: (score, origin). Origin is None in generation 1,
# ("kept", rank) for an elite, or ("parents", rank, rank), ranks in the previous generation.
GA_RESULTS = [
    [(46.26, None), (36.19, None), (36.15, None), (33.76, None), (31.93, None), (26.6, None), (25.85, None), (19.09, None)],
    [(46.26, ("kept", 0)), (36.88, ("parents", 1, 1)), (36.19, ("kept", 1)), (35.11, ("parents", 3, 1)),
     (34.59, ("parents", 2, 4)), (27.42, ("parents", 0, 0)), (26.73, ("parents", 1, 1)), (26.57, ("parents", 5, 2))],
    [(51.39, ("parents", 3, 3)), (46.26, ("kept", 0)), (44.58, ("parents", 0, 2)), (38.1, ("parents", 2, 0)),
     (36.93, ("parents", 2, 2)), (36.88, ("kept", 1)), (35.74, ("parents", 0, 1)), (35.25, ("parents", 0, 2))],
    [(51.39, ("kept", 0)), (46.26, ("kept", 1)), (45.53, ("parents", 0, 0)), (41.63, ("parents", 4, 0)),
     (38.03, ("parents", 1, 4)), (36.07, ("parents", 1, 4)), (32.28, ("parents", 0, 0)), (28.02, ("parents", 0, 0))],
    [(51.39, ("kept", 0)), (46.26, ("kept", 1)), (39.48, ("parents", 1, 0)), (37.25, ("parents", 2, 4)),
     (31.79, ("parents", 0, 2)), (30.09, ("parents", 1, 5)), (24.96, ("parents", 1, 1)), (18.6, ("parents", 0, 0))],
]
GA_TEST = 93.64

# One entry per round: the four agents' scores, and (copied, copier) agent indexes.
PBT_RESULTS = [
    ([25.14, 24.2, 11.5, 16.41], (0, 2)), ([26.8, 32.93, 26.45, 27.81], (1, 2)),
    ([25.92, 50.27, 60.47, 46.27], (2, 0)), ([77.35, 60.09, 60.95, 85.85], (3, 1)),
    ([78.73, 99.22, 62.53, 60.89], (1, 3)), ([84.17, 102.3, 77.07, 105.91], (3, 2)),
    ([82.81, 85.06, 95.75, 85.52], (2, 0)), ([96.55, 113.53, 97.28, 89.41], (1, 3)),
    ([112.93, 94.75, 105.47, 111.48], (0, 1)), ([88.02, 103.85, 88.2, 107.3], (3, 0)),
    ([118.64, 106.04, 115.74, 85.34], (0, 3)), ([124.88, 92.71, 105.25, 100.84], (0, 1)),
    ([17.54, 120.06, 103.94, 28.49], (1, 0)), ([119.58, 105.43, 108.39, 106.4], (0, 1)),
    ([118.78, 102.8, 107.73, 103.41], None),
]
PBT_TEST = 111.24


def tuning_grid():
    total = 10.0
    d = Diagram("tuning-grid", 880, 330, total,
                "Grid search trained one full agent per gamma value. Gamma 0.999 scored best: 121.3 apples on the validation games")
    d.css.append(".bar{transform-box:fill-box;transform-origin:left center}")
    d.text(120, 44, "Setting", 15, TEXT, weight=600)
    d.text(430, 44, "Training, 15 million moves each", 15, TEXT, weight=600)
    d.text(730, 44, "Validation score", 15, TEXT, weight=600)
    best = max(GRID_RESULTS, key=GRID_RESULTS.get)
    for i, ((gamma, score), y) in enumerate(zip(GRID_RESULTS.items(), (95, 170, 245))):
        start = .4 + i * 2.2
        d.node(120, y, 170, 52, f"gamma {gamma}", kind="rl", lit=[(start, start + 2.0)])
        d.front.append(f'<rect x="230" y="{y - 8}" width="400" height="16" rx="8" fill="{TILE}"/>')
        d.front.append(f'<rect class="bar {grow(d, start, start + 2.0)}" x="230" y="{y - 8}" width="400" height="16" rx="8" fill="{BLUE}"/>')
        d.front.append(f'<rect x="670" y="{y - 8}" width="120" height="16" rx="8" fill="{TILE}"/>')
        d.front.append(f'<rect class="bar {grow(d, start + 2.0, start + 2.4)}" x="670" y="{y - 8}" '
                       f'width="{120 * score / 141:.0f}" height="16" rx="8" fill="{HEAD}"/>')
        d.text(730, y + 28, f"{score + 1e-9:.1f} of 141", 13, TEXT if gamma == best else MUTED,
               extra=f' class="{d.lit([(start + 2.2, total - .5)], .2, .4)}" opacity="0"')
    row = list(GRID_RESULTS).index(best)
    y = (95, 170, 245)[row]
    glow = d.lit([(7.3, 9.1)], .2, .4)
    d.front.append(f'<g class="{glow}" opacity="0" fill="none" stroke="{GOLD}"><rect x="28" y="{y - 34}" width="824" height="76" rx="14" '
                   f'stroke-width="2.5"/></g>')
    d.text(830, y + 5, "best", 13, GOLD, "end", extra=f' class="{d.lit([(7.3, 9.1)], .2, .4)}" opacity="0"')
    d.text(440, 312, f"Real results. Every agent used the same random seed, so gamma was the only difference. "
                     f"The winner scored {GRID_TEST:.1f} on the test games.", 13)
    d.save()


def tuning_ga():
    columns = GA_RESULTS
    generations = len(columns)
    step = 2.2
    total = .5 + step * (generations - 1) + 3.6
    d = Diagram("tuning-ga", 880, 470, total,
                "The real genetic algorithm run: each generation kept the best two and bred the rest from good parents")
    low = min(m[0] for c in columns for m in c)
    high = max(m[0] for c in columns for m in c)
    x = lambda g: 90 + 150 * g
    y = lambda i: 78 + 40 * i
    stay = total - 1.0
    for g, column in enumerate(columns):
        t = .5 + step * g
        d.text(x(g), 44, f"Generation {g + 1}", 14, TEXT, weight=600)
        for i, (score, origin) in enumerate(column):
            if origin and origin[0] == "kept":
                d.back.append(f'<path class="{d.lit([(t - .8, stay)], .3)}" opacity="0" d="M{x(g - 1) + 13} {y(origin[1])}'
                              f'L{x(g) - 13} {y(i)}" stroke="{GOLD}" stroke-width="2.5"/>')
            elif origin:
                for parent in sorted(set(origin[1:])):
                    d.back.append(f'<path class="{d.lit([(t - .8, stay)], .3)}" opacity="0" d="M{x(g - 1) + 13} {y(parent)}'
                                  f'L{x(g) - 13} {y(i)}" stroke="{LINE}" stroke-width="1.3"/>')
            color = blend("#2a3550", HEAD, (score - low) / (high - low))
            d.front.append(f'<circle class="{d.lit([(t, stay)], .25)}" opacity="0" cx="{x(g)}" cy="{y(i)}" r="12" '
                           f'fill="{color}" stroke="{BACKDROP}" stroke-width="2"/>')
        d.text(x(g), y(len(column) - 1) + 34, f"best {column[0][0]:.1f}", 13, TEXT,
               extra=f' class="{d.lit([(t + .3, stay)], .25)}" opacity="0"')
    win = .5 + step * (generations - 1) + .8
    d.front.append(f'<circle class="{d.lit([(win, stay)], .2)}" opacity="0" cx="{x(generations - 1)}" cy="{y(0)}" r="18" '
                   f'fill="none" stroke="{GOLD}" stroke-width="2.5"/>')
    d.edge([(x(generations - 1) + 22, y(0)), (735, y(0))], [(win + .2, win + .9)])
    d.node(805, y(0) + 10, 130, 86, "Winner", ["retrained for", "15 million moves:", f"{GA_TEST:.1f} on test"],
           lit=[(win + .9, stay - .5)])

    # Legend and caption
    for k in range(6):
        d.front.append(f'<circle cx="{40 + 22 * k}" cy="420" r="8" fill="{blend("#2a3550", HEAD, k / 5)}"/>')
    d.text(170, 425, "higher score", 13, anchor="start")
    d.front.append(f'<path d="M330 420H362" stroke="{GOLD}" stroke-width="2.5"/>')
    d.text(370, 425, "kept unchanged", 13, anchor="start")
    d.front.append(f'<path d="M520 420H552" stroke="{LINE}" stroke-width="2"/>')
    d.text(560, 425, "parents of a child (crossover, then mutation)", 13, anchor="start")
    d.text(440, 456, f"Real results. Each dot is one member, scored on the validation games after 3 million moves "
                     f"({low:.1f} to {high:.1f} apples).", 13)
    d.save()


def tuning_pbt():
    rounds = len(PBT_RESULTS)
    colors = [HEAD, BLUE, GOLD, "#c48bff"]
    step = .62
    total = .4 + step * rounds + 3.0
    stay = total - .8
    d = Diagram("tuning-pbt", 880, 450, total,
                "The real population-based training run: after each round the weakest agent copied the strongest, then changed its settings a little")
    left, right, top, bottom = 110, 790, 70, 330
    x = lambda r: left + (right - left) * r / (rounds - 1)
    y = lambda score: bottom - (bottom - top) * score / 141
    # Axes
    for value, label in ((0, "0"), (50, "50"), (100, "100"), (141, "141, board full")):
        d.back.append(f'<path d="M{left} {y(value):.1f}H{right}" stroke="{TILE}" stroke-width="1.5"/>')
        d.text(left - 10, y(value) + 5, label.split(",")[0], 12, anchor="end")
    d.text(right + 8, y(141) + 5, "full", 12, anchor="start")
    for r in (0, 4, 9, 14):
        d.text(x(r), bottom + 22, f"{r + 1}", 12)
    d.text((left + right) / 2, bottom + 42, "Round (1 million moves each)", 13, TEXT)
    d.text(38, (top + bottom) / 2, "Validation apples", 13, TEXT, extra=f' transform="rotate(-90 38 {(top + bottom) / 2})"')
    for a, color in enumerate(colors):
        d.front.append(f'<circle cx="{left + 150 * a + 10}" cy="40" r="6" fill="{color}"/>')
        d.text(left + 150 * a + 22, 45, f"agent{a + 1}", 13, TEXT, "start")

    for r, (scores, copy) in enumerate(PBT_RESULTS):
        t = .4 + step * r
        if r:  # lines from the previous round; a copier starts from the agent it copied
            before, previous = PBT_RESULTS[r - 1]
            for a, color in enumerate(colors):
                source = previous[0] if previous and previous[1] == a else a
                d.back.append(f'<path class="{d.lit([(t - .15, stay)], .25)}" opacity="0" d="M{x(r - 1):.1f} {y(before[source]):.1f}'
                              f'L{x(r):.1f} {y(scores[a]):.1f}" stroke="{color}" stroke-width="2.2" fill="none"/>')
        for a, color in enumerate(colors):
            d.front.append(f'<circle class="{d.lit([(t, stay)], .2)}" opacity="0" cx="{x(r):.1f}" cy="{y(scores[a]):.1f}" r="4.5" '
                           f'fill="{color}" stroke="{BACKDROP}" stroke-width="1.5"/>')
        if copy:  # a dashed arrow from the copier's score to the brain it takes
            best, worst = copy
            x0, y0, y1 = x(r) + 7, y(scores[worst]), y(scores[best])
            d.back.append(f'<g class="{d.lit([(t + .2, stay)], .2)}" opacity="0"><path d="M{x0:.1f} {y0 - 7:.1f}V{y1 + 9:.1f}" '
                          f'stroke="{MUTED}" stroke-width="1.5" stroke-dasharray="3 3"/>'
                          f'<path d="M0 0L-7 -4V4Z" fill="{MUTED}" transform="translate({x0:.1f} {y1 + 6:.1f}) rotate(-90)"/></g>')
    # The collapse in round 13, and the final best agent
    r = 12
    t = .4 + step * r
    d.text(x(r) - 14, y(PBT_RESULTS[r][0][0]) + 4, "agent1 falls from 124.9 to 17.5", 12, TEXT, "end",
           extra=f' class="{d.lit([(t + .1, stay)], .2)}" opacity="0"')
    end = .4 + step * (rounds - 1)
    scores = PBT_RESULTS[-1][0]
    best = max(range(4), key=lambda a: scores[a])
    d.front.append(f'<circle class="{d.lit([(end + .4, stay)], .2)}" opacity="0" cx="{x(rounds - 1):.1f}" cy="{y(scores[best]):.1f}" r="10" '
                   f'fill="none" stroke="{GOLD}" stroke-width="2.5"/>')
    d.text(x(rounds - 1) - 14, y(scores[best]) - 14, f"best: {scores[best]:.1f}, and {PBT_TEST:.1f} on test", 13, GOLD, "end",
           extra=f' class="{d.lit([(end + .4, stay)], .2)}" opacity="0"')
    d.text(440, 412, "Dashed arrows: the weakest agent copies the strongest's brain and settings, then multiplies each setting by 0.8 or 1.2.", 13)
    d.text(440, 434, "Real results from 4 agents trained for 15 million moves each.", 13)
    d.save()


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for draw in (pipeline, training_loop, one_move, watching, network, dependencies, decision, hero, conv, learning,
                 tuning, tuning_grid, tuning_ga, tuning_pbt):
        draw()
