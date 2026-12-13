"""Look inside the trained agent's CNN, four ways, and explain it for a beginner.

    python -m rl.look_inside                       the run called "snake"
    python -m rl.look_inside --run other           another run
    python -m rl.look_inside --model step_000507904.zip   an older checkpoint
    python -m rl.look_inside --fresh               replay the games even if saved results exist
    python -m rl.look_inside --out docs/look_inside.html   update the copy linked from the README

Writes models/<run>/look_inside.html (open it in a browser). The slow part, playing
games, is saved next to it, so later runs only redraw the page.

1. Read the weights      draw the 5 x 3 x 3 numbers of every layer-1 filter
2. Activation maps       feed in one real board, show where each filter fires
3. What excites it most  play games, keep the boards where each filter fires hardest
4. Switch it off         zero one filter at a time and see how many apples the snake loses
"""

import argparse
import time
from html import escape
from pathlib import Path

import numpy as np
import torch

from game.rules import make_game
from rl.env import observe

ROOT = Path(__file__).resolve().parents[1]
NAMES = ["body", "order", "head", "tail", "apple"]
LAYER_MEANING = {
    "body": "1 where any part of the snake is",
    "order": "on each snake square: how many moves until it is free again (small = near the tail)",
    "head": "1 on the head",
    "tail": "1 on the tail",
    "apple": "1 on the apple",
}
PLACES = {(-1, -1): "up-left", (-1, 0): "above", (-1, 1): "up-right",
          (0, -1): "to the left", (0, 0): "on the square itself", (0, 1): "to the right",
          (1, -1): "down-left", (1, 0): "below", (1, 1): "down-right"}

# The game's colours
BACKDROP, PANEL, TILE, TEXT, MUTED = "#0d111c", "#151b2b", "#1f283d", "#ecf1fa", "#9aa7c2"
HEAD, BODY, TAIL, APPLE, GOLD = "#6ef5aa", "#3fae7a", "#2678c8", "#ff5260", "#ffcd60"
WARM, COOL = (255, 159, 67), (90, 169, 255)
ORANGE, BLUE = "#ff9f43", "#5aa9ff"


# ---------------------------------------------------------------- playing

def relu_layers(model):
    """The output of each conv layer, after ReLU: what that layer 'sees'."""
    net = model.policy.features_extractor.net
    return {1: net[1], 2: net[3], 3: net[5]}


def play(model, seeds, hooks=()):
    """Play one game per seed with the agent. Returns (scores, boards, game index of each board)."""
    games = [make_game(seed=s) for s in seeds]
    boards, owners = [], []
    handles = [module.register_forward_hook(fn) for module, fn in hooks]
    try:
        while playing := [(i, g) for i, g in enumerate(games) if not g.over]:
            obs = np.stack([observe(g) for _, g in playing])
            masks = np.array([g.legal_moves() for _, g in playing])
            actions, _ = model.predict(obs, action_masks=masks, deterministic=True)
            boards.append(obs)
            owners.extend(i for i, _ in playing)
            for (_, game), action in zip(playing, actions):
                game.step(int(action))
    finally:
        for h in handles:
            h.remove()
    return [g.score for g in games], np.concatenate(boards), np.array(owners)


def record_peaks(store):
    """Hook that keeps, for every board and filter, the strongest firing and where it was."""
    def hook(module, inputs, out):
        value, where = out.flatten(2).max(dim=2)
        store.append((value.cpu().numpy(), where.cpu().numpy()))
    return hook


def switch_off(channel):
    """Hook that zeroes one filter's output, as if it was never there."""
    def hook(module, inputs, out):
        out = out.clone()
        out[:, channel] = 0
        return out
    return hook


def activations(model, board):
    """Run one board through the network; return each layer's 64 maps of 12 x 12."""
    maps, hooks = {}, []
    for n, module in relu_layers(model).items():
        hooks.append(module.register_forward_hook(
            lambda m, i, out, n=n: maps.__setitem__(n, out[0].cpu().numpy())))
    with torch.no_grad():
        model.policy.features_extractor(torch.as_tensor(board[None], device=model.device))
    for h in hooks:
        h.remove()
    return maps


def experiments(model, games, layer):
    """The slow part: play games recording every filter, then once more per switched-off filter."""
    layers = relu_layers(model)
    seeds = [2_000_000 + i for i in range(games)]   # away from the training seeds
    print(f"Playing {games} games and recording every filter...")
    peaks = {1: [], 3: []}
    scores, boards, owners = play(model, seeds, [(layers[n], record_peaks(peaks[n])) for n in peaks])
    print(f"  {len(boards):,} boards, {np.mean(scores):.1f} apples on average")
    ablated = []
    for f in range(64):
        print(f"\rSwitching off layer-{layer} filter {f + 1}/64...", end="", flush=True)
        ablated.append(play(model, seeds, [(layers[layer], switch_off(f))])[0])
    print()
    data = {"scores": np.array(scores), "boards": boards, "owners": owners,
            "ablated": np.array(ablated), "layer": np.array(layer)}
    for n, found in peaks.items():
        data[f"peak{n}"] = np.concatenate([v for v, _ in found])
        data[f"where{n}"] = np.concatenate([w for _, w in found])
    return data


# ---------------------------------------------------------------- drawing

def mix(rgb, amount):
    base = (31, 40, 61)  # TILE
    r, g, b = (round(base[i] + (rgb[i] - base[i]) * amount) for i in range(3))
    return f"#{r:02x}{g:02x}{b:02x}"


def heat(value, scale):
    """Orange for positive, blue for negative, dark for zero."""
    amount = min(abs(value) / scale, 1.0) if scale else 0.0
    return mix(WARM if value > 0 else COOL, amount)


def grid_svg(values, scale, cell, numbers=False):
    rows, cols = values.shape
    parts = []
    for r in range(rows):
        for c in range(cols):
            v = values[r, c]
            parts.append(f'<rect x="{c * cell}" y="{r * cell}" width="{cell - 1}" height="{cell - 1}" '
                         f'fill="{heat(v, scale)}"><title>{v:+.3f}</title></rect>')
            if numbers:
                parts.append(f'<text x="{c * cell + cell / 2 - 0.5}" y="{r * cell + cell / 2 + 3.5}" '
                             f'text-anchor="middle" font-size="10" fill="{TEXT}">{v:+.2f}</text>')
    return f'<svg width="{cols * cell}" height="{rows * cell}">{"".join(parts)}</svg>'


def board_svg(board, cell=14, mark=None):
    """Draw a board from its 5 layers. mark = a square to circle in gold."""
    size = board.shape[1]
    parts = []
    for r in range(size):
        for c in range(size):
            fill = TILE
            if board[4, r, c]:
                fill = APPLE
            if board[0, r, c]:
                fill = BODY
            if board[3, r, c]:
                fill = TAIL
            if board[2, r, c]:
                fill = HEAD
            parts.append(f'<rect x="{c * cell}" y="{r * cell}" width="{cell - 1}" '
                         f'height="{cell - 1}" rx="2" fill="{fill}"/>')
    if mark is not None:
        r, c = divmod(int(mark), size)
        parts.append(f'<rect x="{c * cell - 2}" y="{r * cell - 2}" width="{cell + 3}" '
                     f'height="{cell + 3}" rx="3" fill="none" stroke="{GOLD}" stroke-width="2"/>')
    return f'<svg width="{size * cell}" height="{size * cell}">{"".join(parts)}</svg>'


def number_table(values, scale=None, digits=2):
    """A small table of numbers, coloured like the grids when a scale is given."""
    rows = []
    for row in values:
        cells = []
        for v in row:
            style = f' style="background:{heat(v, scale)}"' if scale else ""
            text = f"{v:+.{digits}f}" if scale else (f"{v:.{digits}f}" if v else "0")
            cells.append(f"<td{style}>{text}</td>")
        rows.append(f"<tr>{''.join(cells)}</tr>")
    return f'<table class="nums">{"".join(rows)}</table>'


def describe(weights, count=3):
    """The strongest weights of a layer-1 filter, in words."""
    found = sorted(((abs(weights[ch, r, c]), weights[ch, r, c], ch, r, c)
                    for ch in range(5) for r in range(3) for c in range(3)), reverse=True)[:count]
    return [f"{'wants' if v > 0 else 'dislikes'} <b>{NAMES[ch]}</b> {PLACES[(r - 1, c - 1)]} ({v:+.2f})"
            for _, v, ch, r, c in found]


def legend():
    return (f'<div class="key">'
            f'<span style="background:{HEAD}"></span>head <span style="background:{BODY}"></span>body '
            f'<span style="background:{TAIL}"></span>tail <span style="background:{APPLE}"></span>apple '
            f'<span style="background:{TILE}"></span>empty</div>')


def scale_key(negative=True):
    stops = "".join(f'<span style="background:{heat(v, 1)}"></span>'
                    for v in ([-1, -.5, 0, .5, 1] if negative else [0, .33, .66, 1]))
    left = "strongly negative" if negative else "zero (not firing)"
    return f'<div class="scale">{left} {stops} strongly positive</div>'


def code(text):
    return f"<details><summary>How the script does this</summary><pre>{escape(text.strip())}</pre></details>"


# ---------------------------------------------------------------- the page

CSS = f"""
body {{ background:{BACKDROP}; color:{TEXT}; font:15px/1.6 system-ui, sans-serif; margin:0; }}
main {{ max-width:1120px; margin:auto; padding:24px 24px 80px; }}
nav {{ position:sticky; top:0; background:{BACKDROP}ee; padding:10px 0; z-index:2;
       border-bottom:1px solid {TILE}; display:flex; flex-wrap:wrap; gap:6px 18px; font-size:13px; }}
nav a {{ color:{MUTED}; text-decoration:none; }} nav a:hover {{ color:{TEXT}; }}
h1 {{ margin:28px 0 4px; font-size:30px; }}
h2 {{ margin:56px 0 8px; padding-top:20px; border-top:1px solid {TILE}; font-size:24px; }}
h3 {{ margin:28px 0 6px; font-size:17px; }}
p, li {{ color:#c4cde0; max-width:780px; }} b {{ color:{TEXT}; }}
.lead {{ font-size:17px; color:{MUTED}; }}
.box {{ background:{PANEL}; border-left:3px solid {GOLD}; border-radius:6px; padding:10px 16px; margin:16px 0; max-width:780px; }}
.box.plain {{ border-color:{HEAD}; }} .box.warn {{ border-color:{APPLE}; }}
.box h4 {{ margin:0 0 4px; font-size:13px; text-transform:uppercase; letter-spacing:.05em; color:{MUTED}; }}
.box p, .box li {{ margin:4px 0; }}
.cards {{ display:flex; flex-wrap:wrap; gap:10px; }}
.card {{ background:{PANEL}; border-radius:8px; padding:8px 10px; }}
.card h5 {{ margin:0 0 4px; font-size:13px; }}
.card small {{ display:block; color:{MUTED}; font-size:11px; max-width:240px; line-height:1.4; }}
.card.star {{ outline:2px solid {GOLD}; }}
.row {{ display:flex; gap:8px; align-items:flex-end; flex-wrap:wrap; }}
.lab {{ font-size:11px; color:{MUTED}; text-align:center; }}
.dead {{ opacity:.35; }}
.key, .scale {{ font-size:12px; color:{MUTED}; margin:6px 0; }}
.key span, .scale span {{ display:inline-block; width:14px; height:14px; border-radius:2px; vertical-align:middle; margin:0 3px 0 10px; }}
.scale span {{ margin:0; border-radius:0; }}
table {{ border-collapse:collapse; }}
.results td, .results th {{ padding:3px 12px; text-align:left; }} .results th {{ color:{MUTED}; font-weight:500; }}
.nums td {{ width:46px; height:26px; text-align:center; font:12px ui-monospace, monospace; border:1px solid {BACKDROP}; background:{TILE}; }}
.calc {{ display:grid; grid-template-columns:70px auto 20px auto 20px 1fr; gap:8px 6px; align-items:center; margin:12px 0; }}
.calc .op {{ text-align:center; color:{MUTED}; font-size:18px; }}
.calc .name {{ font-weight:600; }}
.bar {{ height:10px; border-radius:3px; }}
.flow {{ display:flex; flex-wrap:wrap; align-items:center; gap:6px; margin:14px 0; font-size:13px; }}
.flow div {{ background:{PANEL}; border-radius:6px; padding:6px 10px; text-align:center; }}
.flow .here {{ outline:2px solid {GOLD}; }}
.flow i {{ color:{MUTED}; font-style:normal; }}
details {{ margin:12px 0; max-width:780px; }} summary {{ cursor:pointer; color:{MUTED}; font-size:13px; }}
pre {{ background:{PANEL}; padding:12px; border-radius:6px; overflow:auto; font-size:12px; }}
dl {{ max-width:780px; }} dt {{ font-weight:600; margin-top:12px; }} dd {{ margin:2px 0 0 0; color:#c4cde0; }}
"""


def section_start(model, board, weights, bias, maps, example):
    inputs = "".join(
        f'<div class="card"><h5>{name}</h5>{grid_svg(board[ch], max(board[ch].max(), 1e-6), 11)}'
        f'<small>{LAYER_MEANING[name]}</small></div>' for ch, name in enumerate(NAMES))

    f, square = example
    r, c = divmod(square, 12)
    w, b = weights[f], bias[f]
    patch = np.pad(board, ((0, 0), (1, 1), (1, 1)))[:, r:r + 3, c:c + 3]
    parts = (patch * w).sum(axis=(1, 2))
    total = parts.sum() + b
    scale = np.abs(w).max()
    lines = "".join(
        f'<div class="name">{name}</div>{number_table(patch[ch])}<div class="op">&times;</div>'
        f'{number_table(w[ch], scale)}<div class="op">=</div><div>adds <b>{parts[ch]:+.3f}</b></div>'
        for ch, name in enumerate(NAMES))
    fired = max(total, 0.0)
    return f"""
<h2 id="start">0. Start here: how a filter works</h2>
<p>Everything on this page is about the <b>first part of the snake's brain</b>, the CNN. Here is the whole
brain again, so you can see where we are looking:</p>
<div class="flow"><div>board<br><i>5 layers of 12&times;12</i></div>&rarr;
<div class="here">conv layer 1<br><i>64 filters</i></div>&rarr;<div>conv layer 2<br><i>64 filters</i></div>&rarr;
<div class="here">conv layer 3<br><i>64 filters</i></div>&rarr;<div>dense<br><i>256 numbers</i></div>&rarr;
<div>policy head<br><i>up / right / down / left</i></div></div>
<p>The highlighted boxes are the parts this page looks at. Layer 1 is the easiest to understand,
because its input is the board itself, so most of the page is about layer 1.</p>

<h3>What the network actually receives</h3>
<p>The snake never sees a picture. Every move, the board is turned into <b>5 grids of numbers</b>,
one per question. This is a real board from your snake's own game:</p>
<div class="row" style="gap:24px;align-items:center">{board_svg(board, 18)}{legend()}</div>
<div class="cards" style="margin-top:12px">{inputs}</div>
<p>Brighter squares mean bigger numbers. Those 5 &times; 144 = 720 numbers are the snake's whole view.</p>

<h3>A filter, worked out by hand</h3>
<p>A <b>filter</b> is a small set of numbers, called <b>weights</b>: one 3 &times; 3 grid for each of the 5 input
layers, so 45 numbers, plus one extra number called the <b>bias</b>. The filter sits on one square at a time
and looks at that square and its 8 neighbours. Here is <b>filter #{f}</b> sitting on the square circled in
gold. We picked this square because it is where the filter fired hardest on this board:</p>
<div class="row" style="gap:24px;align-items:center">{board_svg(board, 18, square)}
<div class="box plain" style="margin:0"><h4>The rule</h4>
<p>For each layer: multiply each of the 9 board numbers by the weight in the same spot, then add them up.<br>
Add the 5 results together, then add the bias.<br>
If the answer is below zero, make it zero. (This step is called <b>ReLU</b>.)</p></div></div>
<div class="calc">
<div></div><div class="lab">board around the square</div><div></div><div class="lab">filter #{f}'s weights</div><div></div><div></div>
{lines}</div>
<p>Adding it up: {" ".join(f"{p:+.3f}" for p in parts)} and the bias {b:+.3f} gives <b>{total:+.3f}</b>.
{"That is above zero, so it stays as it is." if total > 0 else "That is below zero, so ReLU turns it into 0."}
So filter #{f} outputs <b>{fired:.3f}</b> here (the script's own calculation got {maps[1][f].flat[square]:.3f}).</p>
<div class="box plain"><h4>In plain words</h4>
<p>A weight only counts where the board has something. An empty square is 0, and 0 &times; anything = 0.
So a big <span style="color:{ORANGE}">positive</span> weight means "when there is something here, fire more",
and a big <span style="color:{BLUE}">negative</span> weight means "when there is something here, fire less".</p>
<p>The filter then slides to the next square and does the same sum again, all 144 squares. That gives a
12 &times; 12 grid of outputs for this filter. 64 filters give 64 such grids, and that is what layer 2 receives.</p></div>
<p><b>Nobody chose these weights.</b> They started as small random numbers and were nudged thousands of
times during training, in whatever direction helped the snake eat more apples. So the only way to know
what a filter looks for is to look, which is what the next four sections do.</p>
<p>How to read the colours on the rest of the page:</p>{scale_key()}"""


def section_weights(weights, bias, important):
    def card(f, cell, numbers):
        w = weights[f]
        scale = np.abs(w).max()
        grids = "".join(f'<div>{grid_svg(w[ch], scale, cell, numbers)}<div class="lab">{NAMES[ch]}</div></div>'
                        for ch in range(5))
        star = " star" if f in important[:5] else ""
        words = "<br>".join(describe(w, 3 if numbers else 2))
        return (f'<div class="card{star}"><h5>Filter #{f} <span class="lab">bias {bias[f]:+.2f}</span></h5>'
                f'<div class="row">{grids}</div><small style="max-width:none">{words}</small></div>')

    big = "".join(card(f, 34, True) for f in important[:5])
    small = "".join(card(f, 13, False) for f in range(len(weights)))
    return f"""
<h2 id="weights">1. Read the weights</h2>
<p class="lead">The simplest way to look inside: print the numbers and draw them.</p>
<div class="box"><h4>What you are looking at</h4>
<p>Each card is one filter of layer 1: its 45 weights, drawn as five 3 &times; 3 grids, one per input layer
(body, order, head, tail, apple). The <b>middle square</b> of each grid is the square the filter is sitting on;
the other 8 are its neighbours. Hover over any square to see its exact number.</p></div>
<div class="box"><h4>How to read it</h4>
<p>Look for the strongest colours. Say the <b>head</b> grid has a bright orange square on the <b>left</b>.
That means: "this filter fires when the head is just to my left", which is the same as
"I am the square to the right of the head". The sentence under each card names the strongest weights.</p>
<p>Remember the filter sits on <b>every</b> square in turn, not on the head. So "dislikes body above"
means "fires less on squares with snake body directly above them".</p></div>
<h3>The 5 filters your snake relies on most</h3>
<p>These are the 5 filters that cost the most apples when switched off (section 4). They are drawn big, with numbers.</p>
<div class="cards">{big}</div>
<div class="box warn"><h4>Don't expect neat answers</h4>
<p>Some filters are easy to describe ("fires next to the head"). Many are a mix of several things with no
clean name. That is normal: training only cares that the <b>whole</b> network plays well, never that one
filter is easy for a human to read.</p></div>
<h3>All 64 filters of layer 1</h3>
<p>Gold outline = one of the 5 most important.</p>{scale_key()}
<div class="cards">{small}</div>
{code('''
conv1 = model.policy.features_extractor.net[0]   # the first conv layer
weights = conv1.weight    # shape (64, 5, 3, 3): 64 filters x 5 input layers x 3 x 3
bias = conv1.bias         # shape (64,): one bias per filter
''')}"""


def section_maps(board, maps, important):
    blocks = []
    for n, cell in ((1, 7), (3, 7)):
        layer = maps[n]
        scale = layer.max() or 1.0
        strongest = layer.reshape(64, -1).max(1)
        cards = "".join(
            f'<div class="card{" dead" if strongest[f] == 0 else ""}{" star" if n == 1 and f in important[:5] else ""}">'
            f'<h5>#{f}</h5>{grid_svg(layer[f], scale, cell)}</div>' for f in range(64))
        silent = int((strongest == 0).sum())
        blocks.append(f"<h3>Layer {n}: {64 - silent} of 64 filters fired somewhere on this board</h3>"
                      f"<div class='cards'>{cards}</div>")
    return f"""
<h2 id="maps">2. Activation maps</h2>
<p class="lead">Instead of reading the weights, watch the filters at work on a real board.</p>
<div class="box"><h4>What you are looking at</h4>
<p>The board below went through the network. For every filter we kept its full output: one number per
square (the result of the sum from section 0, done on all 144 squares). Each small grid is one filter's
output, laid out like the board. This is called an <b>activation map</b>.</p></div>
<div class="row" style="gap:24px;align-items:center">{board_svg(board, 18)}{legend()}</div>
<div class="box"><h4>How to read it</h4>
<ul><li><b>Bright square</b>: the filter fired strongly there, meaning it found what it looks for.</li>
<li><b>Dark square</b>: output was 0, so the filter found nothing there.</li>
<li><b>Faded card</b>: the filter didn't fire anywhere on this board.</li>
<li><b>Evenly tinted card</b>: the filter gives the same small number on every empty square (that is just
its bias). The interesting parts are where it differs from that.</li></ul>
<p>Compare the bright spots with the board: near the head? Along the body? Around the apple?</p></div>
<p>Colour scale for this section:</p>{scale_key(negative=False)}
{blocks[0]}
<div class="box plain"><h4>Why layer 3 looks different</h4>
<p>A layer-1 filter sees a 3 &times; 3 area. Layer 2 looks at 3 &times; 3 squares of layer 1's output, so it
indirectly sees 5 &times; 5. Layer 3 sees 7 &times; 7. Its maps are smoother and spread out, and they mean things
like "this region is cramped". Its inputs are other filters, not the board, which is why it is much
harder to name what a layer-3 filter does.</p></div>
{blocks[1]}
{code('''
def grab(module, inputs, output):   # a "hook": PyTorch calls it when the layer runs
    saved = output                  # (64, 12, 12): one 12x12 map per filter

layer1 = model.policy.features_extractor.net[1]   # layer 1, after ReLU
layer1.register_forward_hook(grab)
model.policy.features_extractor(board)            # run the board through: grab() is called
''')}"""


def section_favourites(data, important, per_filter=3):
    boards, owners = data["boards"], data["owners"]
    blocks = []
    for n in (1, 3):
        values, where = data[f"peak{n}"], data[f"where{n}"]
        order_filters = list(important[:5]) + [f for f in range(64) if f not in important[:5]] if n == 1 else range(64)
        cards, dead = [], 0
        for f in order_filters:
            order = np.argsort(-values[:, f])
            if values[order[0], f] == 0:
                dead += 1
                cards.append(f'<div class="card dead"><h5>#{f}</h5><small>never fired</small></div>')
                continue
            chosen, seen = [], set()
            for i in order:                 # the top boards, from different games
                if owners[i] not in seen:
                    seen.add(owners[i])
                    chosen.append(i)
                if len(chosen) == per_filter:
                    break
            fires = (values[:, f] > 0).mean()
            pics = "".join(board_svg(boards[i], 8, where[i, f]) for i in chosen)
            star = " star" if n == 1 and f in important[:5] else ""
            cards.append(f'<div class="card{star}"><h5>#{f} <span class="lab">fires on {fires:.0%} of boards</span></h5>'
                         f'<div class="row">{pics}</div></div>')
        note = " The 5 most important filters come first, outlined in gold." if n == 1 else ""
        blocks.append(f"<h3>Layer {n}: {64 - dead} of 64 filters fired at least once</h3><p>{note}</p>"
                      f"<div class='cards'>{''.join(cards)}</div>")
    return f"""
<h2 id="favourites">3. What excites each filter most</h2>
<p class="lead">One board is just one example. Here we look at thousands.</p>
<div class="box"><h4>What you are looking at</h4>
<p>Your snake played {owners.max() + 1} games, which is {len(boards):,} boards. For every board and every filter we
noted how hard the filter fired and on which square. Each card shows the {per_filter} boards where that
filter fired <b>hardest</b> (each from a different game), with the exact square circled in gold.</p></div>
<div class="box"><h4>How to read it</h4>
<p>Look at the circles on one card and ask: <b>what do these three spots have in common?</b> Maybe the
circle is always right next to the head, or always in a corner the snake is about to enter, or always
beside the apple. That common thing is what the filter detects.</p>
<p><b>"Fires on X% of boards"</b> tells you how picky the filter is. Near 100%: something very common, like
"the snake exists". A small percentage: a rare situation.</p>
<p>A filter that <b>never fired</b> is called <b>dead</b>: training pushed it below zero everywhere, so it does
nothing at all.</p></div>
{legend()}
{"".join(blocks)}
{code('''
def hook(module, inputs, output):            # runs on every move of every game
    value, where = output.flatten(2).max(dim=2)
    # value: how hard each filter fired at its strongest square
    # where: which square that was (0..143)
    store.append((value, where))

# After the games: for each filter, sort all boards by value, keep the top 3.
''')}"""


def section_switch_off(data, important):
    baseline = data["scores"].mean()
    ablated = data["ablated"].mean(axis=1)
    layer = int(data["layer"])
    games = len(data["scores"])
    # Each switched-off run replays the same seeds, so compare game by game to judge luck
    noise = float(np.std(data["ablated"] - data["scores"], axis=1, ddof=1).mean() / np.sqrt(games))
    worst = max(baseline - ablated.min(), 1.0)
    rows, lined = [], False
    for f in np.argsort(ablated):
        change = ablated[f] - baseline
        if not lined and change >= -2 * noise:
            lined = True
            rows.append(f'<tr><td colspan="5" style="border-top:1px dashed {MUTED};font-size:12px;color:{MUTED}">'
                        f'above this line: a bigger drop than luck can explain (&plusmn;{2 * noise:.1f} apples)</td></tr>')
        width = abs(change) / worst * 280
        colour = APPLE if change < 0 else HEAD
        star = " &#9733;" if f in important[:5] else ""
        rows.append(f'<tr><td>#{f}{star}</td><td>{ablated[f]:.1f}</td><td>{change:+.1f}</td>'
                    f'<td>{change / baseline:+.0%}</td>'
                    f'<td><div class="bar" style="width:{width:.0f}px;background:{colour}"></div></td></tr>')
    margin = 2 * noise
    clear = int((baseline - ablated > margin).sum())
    unclear = int((abs(baseline - ablated) <= margin).sum())
    lower = int((ablated < baseline).sum())
    better = int((ablated - baseline > margin).sum())
    return f"""
<h2 id="switch">4. Switch it off</h2>
<p class="lead">The most direct test: take a filter out and see what breaks.</p>
<div class="box"><h4>What we did</h4>
<p>First the snake played {games} games normally and ate <b>{baseline:.1f} apples</b> on average. Then we
replayed the <b>same {games} games</b> 64 more times. Each time, one layer-{layer} filter was forced to output 0
everywhere, as if it had been cut out of the brain. Nothing else changed and nothing was retrained.</p>
<p>It's like pulling one wire out of an engine and seeing whether the car still drives.</p></div>
<div class="box"><h4>How to read the table</h4>
<ul><li><b>apples</b>: average apples with that filter switched off.</li>
<li><b>change</b>: compared with {baseline:.1f}. A big red bar means the snake <b>relies</b> on that filter.</li>
<li>A tiny bar means the snake barely needs it: other filters cover the same job.</li></ul></div>
<div class="box warn"><h4>Some of it is luck</h4>
<p>With only {games} games, the result wobbles even when nothing meaningful changed: one game where the
snake gets trapped early moves the average. A rough guide for these results: changes smaller than about
<b>&plusmn;{2 * noise:.1f} apples</b> could be luck. Run with <code>--games 100</code> for steadier numbers (it takes longer).</p></div>
<div class="box plain"><h4>What this says about your snake</h4>
<ul><li><b>{clear}</b> filters cost more apples than luck can explain when removed. These clearly matter.
They are the rows above the dashed line in the table.</li>
<li><b>{unclear}</b> filters changed the score by less than the luck margin. From {games} games alone we can't tell
whether they matter a little or not at all.</li>
<li>Still, <b>{lower} of 64</b> made the snake worse when removed. One small drop could be luck, but so many
drops in the same direction can't all be. Most filters each do a <b>small</b> part of the job.</li>
{"<li><b>%d</b> filters made the snake clearly <b>better</b> when removed. Training is not perfect, and some filters slightly mislead the later layers.</li>" % better if better else ""}
<li>No single filter is essential. Even the most important one leaves the snake at
{ablated.min():.0f} apples. What the snake knows is spread across many filters, which makes it robust.</li>
<li>The order near the top of the table is uncertain too: with more games, #{int(np.argsort(ablated)[0])} might
swap places with the next few. The "5 most important" used on this page are the best guess from these {games} games.</li></ul></div>
<table class="results"><tr><th>filter</th><th>apples</th><th>change</th><th></th><th></th></tr>{"".join(rows)}</table>
{code('''
def switch_off(module, inputs, output):
    output = output.clone()
    output[:, 17] = 0         # filter #17 now outputs nothing
    return output             # a hook that returns something replaces the layer's output

layer1.register_forward_hook(switch_off)   # then play the same games again
''')}"""


def section_summary(run, model_file, important, weights):
    first = important[0]
    return f"""
<h2 id="summary">5. Putting it together</h2>
<ul><li><b>Section 0</b>: a filter is 45 weights plus a bias. It does a multiply-and-add on each 3 &times; 3 patch of the board.</li>
<li><b>Section 1</b> shows <b>what each filter is tuned to</b>, straight from its numbers. Clear for some filters, a mix for others.</li>
<li><b>Section 2</b> shows <b>where</b> the filters fire on one real board.</li>
<li><b>Section 3</b> shows <b>when</b> each filter fires hardest, across thousands of boards.</li>
<li><b>Section 4</b> shows <b>which filters matter</b> to how well the snake plays.</li></ul>
<p>To understand one filter, use all four. Take filter <b>#{first}</b>, the most important one: its weights say it
{describe(weights[first], 1)[0].split(" (")[0]}. Find it in section 3 and check whether the circled spots agree.</p>
<h3>Things to try</h3>
<p>Run these in the project folder, in a terminal with the virtual environment active:</p>
<pre>python -m rl.look_inside --layer 3            switch off layer-3 filters instead
python -m rl.look_inside --games 100          more games: steadier numbers, slower
python -m rl.look_inside --model step_000507904.zip   an early checkpoint (0.5M moves)</pre>
<p>The last one is the most interesting: compare an early version of the snake with the finished one.
Early filters are closer to random noise, and you can see them sharpen as the snake learns.</p>
<p class="lab">This page: run "{escape(run)}", model {escape(model_file)}.</p>"""


def section_glossary():
    terms = [
        ("CNN (convolutional neural network)", "A network built from filters that slide over a grid. It is good at spotting "
         "the same pattern anywhere on the grid, which is why it is used for images and for boards like Snake."),
        ("Layer", "One step of the network. Each layer takes numbers in and passes new numbers on. "
         "Your CNN has 3 conv layers, then a dense layer, then the heads."),
        ("Input layer (channel)", "One of the 5 grids the board is turned into: body, order, head, tail, apple. "
         "Inside the network, each filter's output grid is also a channel for the next layer."),
        ("Filter", "A small pattern detector: 3 &times; 3 weights for each input channel, plus a bias. Layer 1 has 64."),
        ("Kernel", "The 3 &times; 3 grid of weights for one channel. A layer-1 filter is 5 kernels stacked."),
        ("Weight", "One number in a filter. Training changes the weights. A positive weight means 'fire more if something is "
         "here', a negative one means 'fire less'."),
        ("Bias", "One extra number per filter, added at the end. It sets how easily the filter fires."),
        ("ReLU", "The 'below zero becomes zero' rule after each layer. It lets a filter either fire or stay silent."),
        ("Activation / activation map", "A filter's output. Over the whole board, that is a 12 &times; 12 grid called the activation map."),
        ("Fires", "Gives an output above zero: it found what it looks for."),
        ("Dead filter", "A filter that never fires on any board, so it contributes nothing."),
        ("Receptive field", "How much of the board one output can 'see': 3 &times; 3 in layer 1, 5 &times; 5 in layer 2, 7 &times; 7 in layer 3."),
        ("Hook", "A function you attach to a layer in PyTorch. It is called every time the layer runs, so you can read "
         "its output, or replace it."),
        ("Ablation", "The researcher's word for switching parts off to see what they do (section 4)."),
        ("Interpretability", "The field that studies how to understand what is going on inside a trained network. "
         "Everything on this page is a basic interpretability method."),
    ]
    items = "".join(f"<dt>{t}</dt><dd>{d}</dd>" for t, d in terms)
    return f'<h2 id="glossary">Glossary</h2><dl>{items}</dl>'


def important_filters(data):
    """Layer-1 filters, most important first (if section 4 switched off layer 1)."""
    if int(data["layer"]) != 1:
        return list(np.argsort(-data["peak1"].mean(axis=0)))   # fall back: most active first
    return list(np.argsort(data["ablated"].mean(axis=1)))


def pick_example(weights, maps, important):
    """A clear filter for the worked example: of the 10 most important, the one most focused on one input layer."""
    def focus(f):
        per_layer = np.abs(weights[f]).sum(axis=(1, 2))
        return per_layer.max() / per_layer.sum()
    candidates = [f for f in important[:10] if maps[1][f].max() > 0] or [int(maps[1].reshape(64, -1).max(1).argmax())]
    f = max(candidates, key=focus)
    return f, int(maps[1][f].argmax())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="snake")
    parser.add_argument("--model", default="latest.zip", help="file in models/<run>/ to look inside")
    parser.add_argument("--games", type=int, default=32, help="games played for sections 3 and 4")
    parser.add_argument("--layer", type=int, default=1, choices=(1, 2, 3), help="layer to switch off in section 4")
    parser.add_argument("--fresh", action="store_true", help="replay the games even if results are saved")
    parser.add_argument("--out", help="where to write the page (default: next to the model)")
    args = parser.parse_args()

    from sb3_contrib import MaskablePPO
    folder = ROOT / "models" / args.run
    stem = "" if args.model == "latest.zip" else "_" + Path(args.model).stem
    saved = folder / f"look_inside{stem}_L{args.layer}_g{args.games}.npz"
    out = Path(args.out) if args.out else folder / f"look_inside{stem}.html"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = MaskablePPO.load(folder / args.model, device=device)
    started = time.monotonic()

    if saved.exists() and not args.fresh:
        print(f"Using saved results from {saved.name} (add --fresh to replay the games)")
        data = dict(np.load(saved))
    else:
        data = experiments(model, args.games, args.layer)
        np.savez_compressed(saved, **data)

    boards, owners = data["boards"], data["owners"]
    lengths = boards[:, 0].sum(axis=(1, 2))
    candidates = np.flatnonzero((owners == 0) & (lengths >= 15))
    board = boards[candidates[0] if len(candidates) else len(boards) // 2]

    conv1 = model.policy.features_extractor.net[0]
    weights, bias = conv1.weight.detach().cpu().numpy(), conv1.bias.detach().cpu().numpy()
    maps = activations(model, board)
    important = important_filters(data)
    example = pick_example(weights, maps, important)

    html = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Inside your snake's brain</title>
<style>{CSS}</style></head><body><main>
<nav><a href="#start">0. How a filter works</a><a href="#weights">1. Read the weights</a>
<a href="#maps">2. Activation maps</a><a href="#favourites">3. What excites it</a>
<a href="#switch">4. Switch it off</a><a href="#summary">5. Putting it together</a><a href="#glossary">Glossary</a></nav>
<h1>Inside your snake's brain</h1>
<p class="lead">Your snake learned to play by itself, and its brain is a few million numbers nobody chose.
This page uses four simple experiments to find out what some of those numbers do.</p>
<p>Run <b>{escape(args.run)}</b> &middot; trained for <b>{model.num_timesteps:,}</b> moves &middot;
eats <b>{data["scores"].mean():.1f}</b> apples per game on average in these tests.
New words are explained in the <a href="#glossary" style="color:{GOLD}">glossary</a> at the bottom.</p>
{section_start(model, board, weights, bias, maps, example)}
{section_weights(weights, bias, important)}
{section_maps(board, maps, important)}
{section_favourites(data, important)}
{section_switch_off(data, important)}
{section_summary(args.run, args.model, important, weights)}
{section_glossary()}
</main></body></html>"""
    out.write_text(html, encoding="utf-8")
    print(f"Done in {time.monotonic() - started:.0f}s. Open {out}")


if __name__ == "__main__":
    main()
