// Runs the page: the game loop, the controls, and the network that picks the agent's moves.
import { DOWN, LEFT, RIGHT, SnakeGame, UP, makeGame, observe } from "./snake.js";
import { View } from "./view.js";

const LIBRARY = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
const ENDINGS = { crashed: "Crashed!", trapped: "Trapped!", starved: "Out of time", won: "Board full!" };
const KEYS = { ArrowUp: UP, w: UP, ArrowRight: RIGHT, d: RIGHT, ArrowDown: DOWN, s: DOWN, ArrowLeft: LEFT, a: LEFT };

const canvas = document.getElementById("game");
const status = document.getElementById("status");
const pauseButton = document.getElementById("pause"), modeButton = document.getElementById("mode");
const speedInput = document.getElementById("speed"), speedLabel = document.getElementById("speed-value");
const view = new View(canvas, 12);
window.addEventListener("resize", () => view.resize());

let human = false, game = makeGame(), best = 0, facing = RIGHT, before = [...game.body];
let progress = 0, overFor = 0, paused = false, started = true, queue = [];
let network = null, loadError = null, nextMove = null;   // nextMove: the agent's move, once worked out

// ---- the network

async function openNetwork() {
  const ort = await import(`${LIBRARY}ort.wasm.min.mjs`);
  ort.env.wasm.wasmPaths = LIBRARY;
  ort.env.wasm.numThreads = 1;          // more would need headers that GitHub Pages can't send
  ort.env.logLevel = "error";
  const session = await ort.InferenceSession.create("play/network.onnx", { executionProviders: ["wasm"] });
  return async board => {
    const { move_scores } = await session.run({ board: new ort.Tensor("float32", board, [1, 5, 12, 12]) });
    return move_scores.data;
  };
}

// The agent's move: the legal move the network scores highest, as in rl/evaluate.py.
async function think(forGame) {
  const scores = await network(observe(forGame));
  const legal = forGame.legalMoves();
  let pick = -1;
  for (let a = 0; a < 4; a++) if (legal[a] && (pick < 0 || scores[a] > scores[pick])) pick = a;
  if (forGame === game && !human) nextMove = pick;
}

openNetwork().then(score => {
  network = score;
  status.textContent = "The network runs in your browser. Nothing is sent to a server.";
  if (!human) think(game);
}).catch(error => {
  loadError = error;
  status.textContent = `Couldn't load the network: ${error}. You can still play yourself.`;
});

// ---- the game

function move(action) {
  before = [...game.body];
  const apple = game.apple;
  facing = action;
  if (game.step(action)) view.burst(apple);
  best = Math.max(best, game.score);
  nextMove = null;
  if (!human && network && !game.over) think(game);
}

function restart() {
  game = human ? new SnakeGame() : makeGame();
  facing = RIGHT;
  before = [...game.body];
  progress = overFor = 0;
  queue = [];
  nextMove = null;
  started = !human;
  if (!human && network) think(game);
}

function setMode(playYourself) {
  human = playYourself;
  modeButton.textContent = human ? "Let the AI play" : "Play it yourself";
  best = 0;
  paused = false;
  pauseButton.textContent = "Pause";
  restart();
  canvas.focus();
}

function steer(action) {
  if (!human || game.over) return;
  const previous = queue.length ? queue[queue.length - 1] : facing;
  if (action !== previous && (action + 2) % 4 !== previous && queue.length < 2) queue.push(action);
  if ((action + 2) % 4 !== facing) started = true;
}

function speed() {
  return Number(speedInput.value);
}

let last = performance.now();
function frame(now) {
  const dt = Math.min((now - last) / 1000, 0.1);
  last = now;
  let message = null;
  if (game.over) {
    progress = Math.min(1, progress + dt * speed());
    overFor += dt;
    if (!human && overFor > 1.6) restart();
    else if (overFor > 0.4) message = [ENDINGS[game.outcome], `${game.score} apples` + (human ? "  ·  Space to play again" : "")];
  } else if (!human && !network) {
    message = loadError ? ["No network", "Press \"Play it yourself\" to play"] : ["Loading", "Downloading the trained network (5 MB)"];
  } else if (!started) {
    message = ["Ready?", "Press an arrow key or swipe to start"];
  } else if (paused) {
    message = ["Paused", "Space to continue"];
  } else {
    progress += dt * speed();
    while (progress >= 1 && !game.over) {
      if (human) {
        progress -= 1;
        move(queue.length ? queue.shift() : facing);
      } else if (nextMove !== null) {
        progress -= 1;
        move(nextMove);
      } else {
        progress = 1;   // still thinking: wait for the network
        break;
      }
    }
  }
  view.draw(game, before, Math.min(progress, 1), facing,
            { best, label: human ? "You" : "AI agent", speed: speed(), dt, message });
  requestAnimationFrame(frame);
}
requestAnimationFrame(frame);

// ---- controls

function togglePause() {
  if (game.over) return restart();
  paused = !paused;
  pauseButton.textContent = paused ? "Continue" : "Pause";
}

pauseButton.addEventListener("click", togglePause);
document.getElementById("restart").addEventListener("click", () => { restart(); canvas.focus(); });
modeButton.addEventListener("click", () => setMode(!human));
speedInput.addEventListener("input", () => { speedLabel.textContent = speed(); });
speedLabel.textContent = speed();

window.addEventListener("keydown", event => {
  if (event.target === speedInput) return;
  const key = event.key.length === 1 ? event.key.toLowerCase() : event.key;
  if (key in KEYS) {
    if (!human) return;
    event.preventDefault();
    steer(KEYS[key]);
  } else if (key === " ") {
    if (event.target.tagName === "BUTTON") return;
    event.preventDefault();
    togglePause();
  } else if (key === "r") {
    restart();
  }
});

// Swipes on a touch screen
let touch = null;
canvas.addEventListener("touchstart", event => {
  const t = event.touches[0];
  touch = [t.clientX, t.clientY];
}, { passive: true });
canvas.addEventListener("touchmove", event => {
  if (!touch || !human) return;
  event.preventDefault();
  const t = event.touches[0], dx = t.clientX - touch[0], dy = t.clientY - touch[1];
  if (Math.max(Math.abs(dx), Math.abs(dy)) < 24) return;
  steer(Math.abs(dx) > Math.abs(dy) ? (dx > 0 ? RIGHT : LEFT) : (dy > 0 ? DOWN : UP));
  touch = [t.clientX, t.clientY];
}, { passive: false });
canvas.addEventListener("touchend", () => { touch = null; });
