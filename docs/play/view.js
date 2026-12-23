// Draws the game on a canvas: a copy of game/view.py, so the page looks like the desktop game.

export const CELL = 48, MARGIN = 32, HUD = 104;

const BACKDROP = [13, 17, 28], PANEL = [21, 27, 43];
const TILE_A = [27, 35, 54], TILE_B = [31, 40, 61];
const TEXT = [236, 241, 250], MUTED = [125, 138, 165];
const HEAD = [110, 245, 170], TAIL = [38, 120, 200];
const APPLE = [255, 82, 96], LEAF = [110, 220, 120], GOLD = [255, 205, 96];
const OUTLINE = [10, 30, 45], SHADOW = [17, 23, 37], WHITE = [255, 255, 255];
const FONT = "'Segoe UI', system-ui, -apple-system, Helvetica, Arial, sans-serif";

const SAMPLES = 6;      // points drawn per cell of snake
const GULP_SPEED = 9;   // how fast a swallowed apple travels, in cells per second
const TAU = Math.PI * 2;

const mix = (a, b, t) => a.map((x, i) => Math.trunc(x + (b[i] - x) * t));
const css = c => `rgb(${c[0]},${c[1]},${c[2]})`;
const clamp = (x, lo, hi) => Math.min(hi, Math.max(lo, x));

export class View {
  constructor(canvas, size) {
    this.canvas = canvas;
    this.size = size;
    this.board = size * CELL;
    this.width = this.board + 2 * MARGIN;
    this.height = this.board + HUD + MARGIN;
    this.ctx = canvas.getContext("2d");
    this.particles = [];
    this.clock = 0;
    this.wave = 0;    // drives the wiggle; stops when the snake dies
    this.gulps = [];  // when each recent apple was swallowed
    this.resize();
  }

  resize() {
    const scale = Math.max(1, Math.min(3, window.devicePixelRatio || 1));
    this.canvas.width = Math.round(this.width * scale);
    this.canvas.height = Math.round(this.height * scale);
    this.ctx.setTransform(scale, 0, 0, scale, 0, 0);
  }

  centre(cell) {
    const row = Math.floor(cell / this.size), col = cell % this.size;
    return [MARGIN + (col + 0.5) * CELL, HUD + (row + 0.5) * CELL];
  }

  burst(cell) {
    this.gulps.push(this.clock);
    for (let i = 0; i < 26; i++) {
      const angle = Math.random() * TAU, speed = (1 + Math.random() * 4.5) * CELL;
      this.particles.push({
        at: this.centre(cell), velocity: [Math.cos(angle) * speed, Math.sin(angle) * speed],
        life: 0.3 + Math.random() * 0.35, color: [APPLE, GOLD, HEAD][Math.floor(Math.random() * 3)],
      });
    }
  }

  // ---- shapes

  circle([x, y], r, color) {
    if (r <= 0) return;
    const c = this.ctx;
    c.fillStyle = css(color);
    c.beginPath();
    c.arc(x, y, r, 0, TAU);
    c.fill();
  }

  polygon(points, color) {
    const c = this.ctx;
    c.fillStyle = css(color);
    c.beginPath();
    points.forEach(([x, y], i) => (i ? c.lineTo(x, y) : c.moveTo(x, y)));
    c.closePath();
    c.fill();
  }

  line([x0, y0], [x1, y1], width, color) {
    const c = this.ctx;
    c.strokeStyle = css(color);
    c.lineWidth = width;
    c.lineCap = "round";
    c.beginPath();
    c.moveTo(x0, y0);
    c.lineTo(x1, y1);
    c.stroke();
  }

  roundRect(x, y, w, h, r, color) {
    const c = this.ctx;
    c.fillStyle = typeof color === "string" ? color : css(color);
    c.beginPath();
    c.roundRect(x, y, w, h, r);
    c.fill();
  }

  text(words, size, color, x, y, align = "left", bold = false) {
    const c = this.ctx;
    c.font = `${bold ? 700 : 400} ${size}px ${FONT}`;
    c.fillStyle = css(color);
    c.textAlign = align;
    c.textBaseline = "middle";
    c.fillText(words, x, y);
  }

  // ---- parts of the picture

  drawBackground() {
    const c = this.ctx;
    this.roundRect(0, 0, this.width, this.height, 0, BACKDROP);
    this.roundRect(MARGIN - 8, HUD - 8, this.board + 16, this.board + 16, 18, PANEL);
    c.save();
    c.beginPath();
    c.roundRect(MARGIN, HUD, this.board, this.board, 12);
    c.clip();
    for (let r = 0; r < this.size; r++)
      for (let col = 0; col < this.size; col++)
        this.roundRect(MARGIN + col * CELL, HUD + r * CELL, CELL, CELL, 0, (r + col) % 2 ? TILE_A : TILE_B);
    c.restore();
  }

  drawHud(score, best, label, speed) {
    const left = MARGIN, right = MARGIN + this.board, middle = 44;
    this.text("SNAKE", 26, TEXT, left, middle - 12, "left", true);
    this.text(`${label}  ·  ${speed} moves/s`, 14, MUTED, left, middle + 16);
    for (const [x, name, value, color] of [[right, "BEST", best, GOLD], [right - 100, "APPLES", score, HEAD]]) {
      this.text(name, 14, MUTED, x, middle - 18, "right");
      this.text(String(value), 26, color, x, middle + 10, "right", true);
    }
    this.roundRect(left, 82, right - left, 4, 2, PANEL);
    this.roundRect(left, 82, (right - left) * (score + 3) / this.size ** 2, 4, 2, HEAD);
  }

  drawApple(cell) {
    const c = this.ctx, beat = Math.sin(this.clock * 4), [x, y] = this.centre(cell);
    const glow = CELL * 1.15, gradient = c.createRadialGradient(x, y, 0, x, y, glow);
    gradient.addColorStop(0, "rgba(255,82,96,0.37)");
    gradient.addColorStop(1, "rgba(255,82,96,0)");
    c.fillStyle = gradient;
    c.fillRect(x - glow, y - glow, glow * 2, glow * 2);
    const r = CELL * (0.31 + 0.015 * beat);
    this.circle([x, y + r * 0.1], r, mix(APPLE, [90, 0, 30], 0.35));
    this.circle([x, y], r * 0.96, APPLE);
    this.circle([x - r * 0.35, y - r * 0.35], r * 0.2, mix(APPLE, WHITE, 0.6));
    this.line([x, y - r * 0.8], [x + r * 0.12, y - r * 1.3], 3, [140, 95, 70]);
    c.fillStyle = css(LEAF);
    c.beginPath();
    c.ellipse(x + r * 0.12 + r * 0.375, y - r * 1.15, r * 0.375, r * 0.2, 0, 0, TAU);
    c.fill();
  }

  // Centre line of the snake from head to tail, part-way between two moves.
  snakePath(before, now, t) {
    if (before[0] === now[0]) return now.map(cell => this.centre(cell));
    const [hx0, hy0] = this.centre(before[0]), [hx1, hy1] = this.centre(now[0]);
    const head = [hx0 + (hx1 - hx0) * t, hy0 + (hy1 - hy0) * t];
    if (now.length > before.length) return [head, ...before.map(cell => this.centre(cell))];
    const [tx0, ty0] = this.centre(before[before.length - 1]), [tx1, ty1] = this.centre(before[before.length - 2]);
    const tail = [tx0 + (tx1 - tx0) * t, ty0 + (ty1 - ty0) * t];
    return [head, ...before.slice(0, -1).map(cell => this.centre(cell)), tail];
  }

  // The snake's curvy outline, head to tail: points, sideways directions, distance from head and thickness.
  snakeShape(game, before, t) {
    const path = this.snakePath(before, game.body, t);
    const along = [0];
    for (let i = 1; i < path.length; i++)
      along.push(along[i - 1] + Math.hypot(path[i][0] - path[i - 1][0], path[i][1] - path[i - 1][1]));
    const total = along[along.length - 1];

    // Evenly spaced points along the path
    const n = Math.max(8, Math.floor(total / CELL * SAMPLES) + 1);
    let points = [], segment = 0;
    const distance = [];
    for (let k = 0; k < n; k++) {
      const at = n > 1 ? total * k / (n - 1) : 0;
      while (segment < along.length - 2 && along[segment + 1] < at) segment++;
      const span = along[segment + 1] - along[segment] || 1;
      const f = clamp((at - along[segment]) / span, 0, 1);
      const a = path[segment], b = path[Math.min(segment + 1, path.length - 1)];
      points.push([a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f]);
      distance.push(at / CELL);
    }
    const length = distance[n - 1];

    // Round the corners by averaging each point with its neighbours
    const sums = [[0, 0]];
    for (const [x, y] of points) sums.push([sums[sums.length - 1][0] + x, sums[sums.length - 1][1] + y]);
    points = points.map((_, i) => {
      const reach = Math.min(i, n - 1 - i, Math.floor(SAMPLES * 0.6)), count = 2 * reach + 1;
      return [(sums[i + reach + 1][0] - sums[i - reach][0]) / count, (sums[i + reach + 1][1] - sums[i - reach][1]) / count];
    });

    const sideways = points.map((_, i) => {
      const a = points[Math.max(0, i - 1)], b = points[Math.min(n - 1, i + 1)];
      let dx = b[0] - a[0], dy = b[1] - a[1];
      if (i > 0 && i < n - 1) { dx /= 2; dy /= 2; }
      const norm = Math.max(Math.hypot(dx, dy), 1e-6);
      return [-dy / norm, dx / norm];
    });

    // Slither: the body follows the curve the head made, plus a gentle live wiggle
    const still = before[0] === game.body[0];
    const travelled = still ? game.moves : game.moves - 1 + t;
    points = points.map(([x, y], i) => {
      const size = Math.min(0.035 + distance[i] * 0.06, 0.14);
      const wiggle = size * Math.sin((travelled - distance[i]) * 2.6 + this.wave * 3.0) * CELL;
      return [x + sideways[i][0] * wiggle, y + sideways[i][1] * wiggle];
    });

    // Slim neck, fuller body, pointed tail, and a bulge where an apple is being swallowed
    if (game.moves === 0) this.gulps = [];
    this.gulps = this.gulps.filter(g => (this.clock - g) * GULP_SPEED < length + 2);
    const thickness = distance.map(d => {
      const taper = clamp((length - d) / Math.min(4.0, length * 0.6), 0, 1);
      let bulge = 0;
      for (const g of this.gulps) bulge = Math.max(bulge, Math.exp(-(((d - (this.clock - g) * GULP_SPEED) / 0.45) ** 2)));
      return (0.27 + 0.06 * clamp(d / 1.5, 0, 1)) * (0.12 + 0.88 * Math.sin(taper * Math.PI / 2)) + 0.1 * bulge * taper;
    });
    return { points, sideways, distance, thickness };
  }

  drawTube(points, sideways, radii, colors) {
    for (let i = points.length - 1; i >= 0; i--) {
      if (i && radii[i] < 0.25 * CELL) {
        const [p, q] = [points[i], points[i - 1]];
        const a = sideways[i].map(v => v * radii[i]), b = sideways[i - 1].map(v => v * radii[i - 1]);
        this.polygon([[p[0] + a[0], p[1] + a[1]], [q[0] + b[0], q[1] + b[1]],
                      [q[0] - b[0], q[1] - b[1]], [p[0] - a[0], p[1] - a[1]]], colors[i]);
      }
      this.circle(points[i], radii[i], colors[i]);
    }
  }

  drawSnake(game, before, t, facing) {
    const dead = game.over && game.outcome !== "won";
    const { points, sideways, distance, thickness } = this.snakeShape(game, before, t);
    let headColor = HEAD, tailColor = TAIL;
    if (dead) [headColor, tailColor] = [mix(HEAD, [150, 150, 165], 0.75), mix(TAIL, [90, 90, 105], 0.75)];

    const n = points.length;
    const radii = thickness.map(v => v * CELL);
    const colors = points.map((_, i) => mix(headColor, tailColor, i / (n - 1)));
    const dark = colors.map(c => mix(c, OUTLINE, 0.62)), light = colors.map(c => mix(c, WHITE, 0.22));
    const outer = radii.map(r => r + 2);
    this.drawTube(points.map(([x, y]) => [x, y + CELL * 0.1]), sideways, outer, Array(n).fill(SHADOW));
    this.drawTube(points, sideways, outer, dark);
    this.drawTube(points, sideways, radii, colors);

    // Shine on the upper left, then diamond markings down the back
    for (let i = n - 1; i > 0; i--)
      if (radii[i] > 0.24 * CELL) this.circle([points[i][0] - radii[i] * 0.3, points[i][1] - radii[i] * 0.3], radii[i] * 0.36, light[i]);
    for (let k = 1; k <= Math.floor(distance[n - 1] / 0.8); k++) {
      const i = distance.findIndex(d => d >= k * 0.8);
      if (i < 0 || radii[i] < 0.1 * CELL) continue;
      const side = sideways[i], ahead = [side[1], -side[0]], r = radii[i], p = points[i];
      for (const [scale, color] of [[1.0, mix(colors[i], OUTLINE, 0.42)], [0.45, mix(colors[i], GOLD, 0.6)]]) {
        const f = r * 0.75 * scale, s = r * 0.62 * scale;
        this.polygon([[p[0] + ahead[0] * f, p[1] + ahead[1] * f], [p[0] + side[0] * s, p[1] + side[1] * s],
                      [p[0] - ahead[0] * f, p[1] - ahead[1] * f], [p[0] - side[0] * s, p[1] - side[1] * s]], color);
      }
    }

    // Point the head along the neck, so it swings smoothly through turns
    const neck = Math.min(n - 1, Math.floor(SAMPLES * 0.5));
    let ahead = [points[0][0] - points[neck][0], points[0][1] - points[neck][1]];
    if (Math.hypot(...ahead) < 1) ahead = [[0, -1], [1, 0], [0, 1], [-1, 0]][facing];
    const norm = Math.hypot(...ahead);
    this.drawHead(points[0], [ahead[0] / norm, ahead[1] / norm], headColor, this.centre(game.apple), dead);
  }

  drawHead(head, ahead, color, apple, dead) {
    const unit = CELL, side = [-ahead[1], ahead[0]];
    const at = (forward, across) => [head[0] + (ahead[0] * forward + side[0] * across) * unit,
                                     head[1] + (ahead[1] * forward + side[1] * across) * unit];

    if (!dead && this.clock % 1.5 < 0.35) {  // flickering tongue
      const reach = Math.sin(this.clock % 1.5 / 0.35 * Math.PI) * 0.24;
      const sway = Math.sin(this.clock * 34) * 0.05;
      const mouth = at(0.4, 0), tip = at(0.4 + reach, sway);
      this.line(mouth, tip, 3, APPLE);
      for (const s of [-1, 1])
        this.line(tip, [tip[0] + (ahead[0] + side[0] * s * 0.8) * unit * 0.09,
                        tip[1] + (ahead[1] + side[1] * s * 0.8) * unit * 0.09], 2, APPLE);
    }

    // Wide cheeks narrowing to a rounded snout
    const blobs = [[-0.1, 0.0, 0.31], [0.0, 0.1, 0.3], [0.0, -0.1, 0.3], [0.12, 0.0, 0.31], [0.23, 0.0, 0.24]];
    for (const [grow, shade] of [[2, mix(color, OUTLINE, 0.62)], [0, color]])
      for (const [forward, across, r] of blobs) this.circle(at(forward, across), r * unit + grow, shade);
    this.circle(at(0.14, 0), unit * 0.17, mix(color, WHITE, 0.22));

    for (const s of [-1, 1]) {
      this.circle(at(0.37, s * 0.08), unit * 0.025, mix(color, OUTLINE, 0.7));  // nostril
      const eye = at(0.06, s * 0.23);
      if (dead) {
        const d = unit * 0.08;
        this.line([eye[0] - d, eye[1] - d], [eye[0] + d, eye[1] + d], 3, BACKDROP);
        this.line([eye[0] - d, eye[1] + d], [eye[0] + d, eye[1] - d], 3, BACKDROP);
        continue;
      }
      this.circle(eye, unit * 0.165, mix(color, OUTLINE, 0.62));
      if (this.clock % 3.7 > 3.57) {  // blink
        this.circle(eye, unit * 0.135, color);
        this.line([eye[0] - side[0] * unit * 0.1, eye[1] - side[1] * unit * 0.1],
                  [eye[0] + side[0] * unit * 0.1, eye[1] + side[1] * unit * 0.1], 3, BACKDROP);
        continue;
      }
      this.circle(eye, unit * 0.14, WHITE);
      const look = [apple[0] - eye[0], apple[1] - eye[1]], far = Math.hypot(...look);  // eyes follow the apple
      const pupil = far > 1 ? [eye[0] + look[0] / far * unit * 0.045, eye[1] + look[1] / far * unit * 0.045] : apple;
      this.circle(pupil, unit * 0.085, BACKDROP);
      this.circle([pupil[0] - unit * 0.03, pupil[1] - unit * 0.03], unit * 0.028, WHITE);
    }
  }

  drawParticles(dt) {
    for (const p of this.particles) {
      p.at = [p.at[0] + p.velocity[0] * dt, p.at[1] + p.velocity[1] * dt];
      p.velocity = p.velocity.map(v => v * 0.94);
      p.life -= dt;
      if (p.life > 0) this.circle(p.at, CELL * 0.14 * Math.min(1, p.life / 0.4), p.color);
    }
    this.particles = this.particles.filter(p => p.life > 0);
  }

  drawMessage(title, subtitle) {
    this.roundRect(MARGIN, HUD, this.board, this.board, 12, "rgba(8,11,20,0.69)");
    const x = MARGIN + this.board / 2, y = HUD + this.board / 2;
    this.text(title, 46, TEXT, x, y - 22, "center", true);
    this.text(subtitle, 14, MUTED, x, y + 24, "center");
  }

  draw(game, before, t, facing, { best, label, speed, dt, message }) {
    this.clock += dt;
    if (!game.over) this.wave += dt;
    this.drawBackground();
    this.drawHud(game.score, best, label, speed);
    if (game.outcome !== "won") this.drawApple(game.apple);
    this.drawSnake(game, before, t, facing);
    this.drawParticles(dt);
    if (message) this.drawMessage(...message);
  }
}
