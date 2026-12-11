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
    d = Diagram("dependencies", 880, 500, 12, "Which files import which")
    train, score, play = 0.3, 4.2, 8.1
    w, h = 130, 56
    spots = {"evaluate.py": (110, 70, "rl"), "train.py": (340, 70, "rl"), "play.py": (690, 70, "game"),
             "live.py": (480, 190, "rl"), "env.py": (250, 310, "rl"), "network.py": (480, 310, "rl"),
             "view.py": (800, 310, "game"), "rules.py": (440, 430, "game")}
    lit = {"train.py": [train], "live.py": [train + 1.1, play + 1.1], "network.py": [train + 1.1],
           "env.py": [train + 1.1, score + 1.1, play + 1.1], "rules.py": [train + 2.3, score + 2.3, play + 1.7],
           "evaluate.py": [score], "play.py": [play], "view.py": [play + 1.1]}
    for name, (x, y, kind) in spots.items():
        d.node(x, y, w, h, name, kind=kind, lit=[(t, t + .9) for t in lit[name]])
    go = lambda *starts: [(t, t + 1.2) for t in starts]
    d.edge([(310, 98), (310, 280)], go(train + .3))
    d.edge([(375, 98), (375, 310), (413, 310)], go(train + .3))
    d.edge([(405, 70), (480, 70), (480, 160)], go(train + .3))
    d.edge([(110, 98), (110, 310), (183, 310)], go(score + .3))
    d.edge([(75, 98), (75, 445), (373, 445)], go(score + .3))
    d.edge([(415, 190), (220, 190), (220, 280)], go(train + 1.4), dashed=True)
    d.edge([(500, 218), (500, 280)], go(train + 1.4), dashed=True)
    d.edge([(250, 338), (250, 418), (373, 418)], go(train + 1.4, score + 1.4))
    d.edge([(755, 70), (800, 70), (800, 280)], go(play + .3))
    d.edge([(720, 98), (720, 430), (507, 430)], go(play + .3))
    d.edge([(640, 98), (640, 190), (547, 190)], go(play + .3), dashed=True)
    d.edge([(680, 98), (680, 365), (290, 365), (290, 340)], go(play + .3), dashed=True)
    # Legend
    for x, color, words in ((30, BLUE, "rl/"), (90, HEAD, "game/")):
        d.front.append(f'<rect x="{x}" y="468" width="12" height="12" rx="3" fill="{color}"/>')
        d.text(x + 19, 479, words, 13, anchor="start")
    for x, dash, words in ((570, "", "always imports"), (720, "5 4", "only when needed")):
        d.front.append(f'<path d="M{x - 30} 475H{x - 4}" stroke="{MUTED}" stroke-width="2" stroke-dasharray="{dash}"/>')
        d.text(x + 4, 479, words, 13, anchor="start")
    d.save()


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for draw in (pipeline, training_loop, one_move, watching, network, dependencies):
        draw()
