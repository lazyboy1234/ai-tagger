// Neural network inference + the exact 53-value observation the agents were trained on.
import { DECISION_FRAMES, FPS, Navigator, GRID_N } from './physics.js';

export const OBS_DIM = 53;
export const QUANT = 8192; // sim/browser_spec.json: integer weights are value * 8192
export const FLUID_QUANT = 128;
const RAYS = 24;
const RAY_MAX = 12;
const RC = Float64Array.from({ length: RAYS }, (_, i) => Math.cos((i * Math.PI) / 12));
const RS = Float64Array.from({ length: RAYS }, (_, i) => Math.sin((i * Math.PI) / 12));
const PROBES = [[0, 0], [0, 2.5], [0, -2.5], [2.5, 0], [-2.5, 0]];

/* ---------------------------------------------------------------- network */

const ACT = {
  tanh: Math.tanh,
  relu: (v) => (v > 0 ? v : 0),
  elu: (v) => (v > 0 ? v : Math.expm1(v)),
  silu: (v) => v / (1 + Math.exp(-v)),
  linear: (v) => v,
};

export class MLP {
  /** layers: [{ W: number[][] ([out][in]), b: number[], act }], optional input mean/std. */
  constructor(layers, { mean = null, std = null, scale = 1 } = {}) {
    if (!layers.length) throw new Error('network has no layers');
    let width = layers[0].W[0].length;
    this.inputs = width;
    this.layers = layers.map(({ W, b, act = 'linear' }, n) => {
      const rows = W.length;
      if (!ACT[act]) throw new Error(`layer ${n}: unknown activation ${act}`);
      if (b.length !== rows) throw new Error(`layer ${n}: ${rows} rows but ${b.length} biases`);
      const w = new Float64Array(rows * width);
      W.forEach((row, r) => {
        if (row.length !== width) throw new Error(`layer ${n}: expected ${width} inputs, got ${row.length}`);
        for (let c = 0; c < width; c++) w[r * width + c] = row[c] / scale;
      });
      const layer = { w, b: Float64Array.from(b, (v) => v / scale), rows, cols: width, act: ACT[act], out: new Float64Array(rows) };
      if (!layer.w.every(Number.isFinite) || !layer.b.every(Number.isFinite)) throw new Error(`layer ${n}: non-finite weight`);
      width = rows;
      return layer;
    });
    this.outputs = width;
    this.mean = mean && Float64Array.from(mean);
    this.std = std && Float64Array.from(std);
    if ((this.mean && this.mean.length !== this.inputs) || (this.std && this.std.length !== this.inputs)) throw new Error('normalisation length mismatch');
    this.x = new Float64Array(this.inputs);
  }

  get parameters() {
    return this.layers.reduce((n, l) => n + l.w.length + l.b.length, 0);
  }

  forward(obs) {
    let x = this.x;
    for (let i = 0; i < this.inputs; i++) {
      x[i] = this.mean || this.std ? (obs[i] - (this.mean?.[i] ?? 0)) / (this.std?.[i] ?? 1) : obs[i];
    }
    for (const { w, b, rows, cols, act, out } of this.layers) {
      for (let r = 0, k = 0; r < rows; r++) {
        let s = b[r];
        for (let c = 0; c < cols; c++, k++) s += w[k] * x[c];
        out[r] = act(s);
      }
      x = out;
    }
    return x;
  }
}

/* ---------------------------------------------------------------- loader */

const POLICIES = ['gen0', 'gen150', 'champ_static', 'champ_rotating', 'champ_fluid'];

function toNetwork(section, root) {
  const norm = { mean: section.obs_mean ?? root.obs_mean, std: section.obs_std ?? root.obs_std };
  if (section.W1) {
    // Worker 1 export: W1,b1,W2,b2,... integers, tanh after every layer.
    const layers = [];
    for (let n = 1; section[`W${n}`]; n++) layers.push({ W: section[`W${n}`], b: section[`b${n}`], act: 'tanh' });
    return new MLP(layers, { ...norm, scale: section.scale ?? root.scale ?? QUANT });
  }
  if (Array.isArray(section.layers)) {
    const layers = section.layers.map((l) => ({ W: l.W ?? l.weight, b: l.b ?? l.bias, act: (l.act ?? l.activation ?? 'linear').toLowerCase() }));
    return new MLP(layers, { ...norm, scale: section.scale ?? root.scale ?? 1 });
  }
  throw new Error('unrecognised layer format');
}

/**
 * Turn browser_weights.json into runnable policies.
 * A policy only counts as trained when it parses, takes 53 inputs, gives 2 outputs and
 * reproduces the file's own `golden` vectors when those are supplied.
 */
export function parseWeights(json) {
  const result = { policies: {}, problems: [], fluid: null, maze: null };
  if (!json || json.placeholder) return result;
  const root = json.policies ? { ...json, ...json.policies } : json;
  for (const name of [...POLICIES, 'runner', 'runner_static', 'runner_rotating', 'runner_fluid']) {
    if (!root[name]) continue;
    try {
      const net = toNetwork(root[name], root);
      if (net.inputs !== OBS_DIM || net.outputs !== 2) throw new Error(`shape ${net.inputs} to ${net.outputs}, expected ${OBS_DIM} to 2`);
      for (const { obs, action } of root[name].golden ?? root.golden?.[name] ?? []) {
        const out = net.forward(obs);
        const err = Math.max(Math.abs(out[0] - action[0]), Math.abs(out[1] - action[1]));
        if (!(err < 1e-3)) throw new Error(`golden vector off by ${err}`);
      }
      result.policies[name] = net;
    } catch (e) {
      result.problems.push(`${name}: ${e.message}`);
    }
  }
  // Agents must play in the maze they were trained in, so the file's own maze wins over js/maze.js.
  const m = root.maze;
  if (m) {
    const rows = (k, n) => Array.isArray(m[k]) && m[k].length && m[k].every((r) => r.length === n && r.every(Number.isFinite));
    if (rows('wall_arcs', 5) && rows('wall_radials', 4) && rows('gap_centers', 2) && m.radii?.length === 7 && m.ring_omega?.length === 7) result.maze = m;
    else result.problems.push('maze: unexpected shape, using js/maze.js');
  }
  const f = root.fluid_u;
  if (f) {
    const flat = Float32Array.from(f.flat(2), (v) => v / (root.fluid_scale ?? FLUID_QUANT));
    if (flat.length === 64 * 64 * 2 && flat.every(Number.isFinite)) result.fluid = flat;
    else result.problems.push(`fluid_u: ${flat.length} values, expected 8192`);
  }
  return result;
}

export async function loadWeights(url = new URL('../weights/browser_weights.json', import.meta.url)) {
  try {
    const res = await fetch(url, { cache: 'no-cache' });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    return parseWeights(await res.json());
  } catch (e) {
    return { policies: {}, problems: [`browser_weights.json: ${e.message}`], fluid: null, maze: null };
  }
}

/** Which exported policy plays a given arena and difficulty. */
export function policyFor(arena, level) {
  return level === 'boss' ? `champ_${arena}` : level;
}

/* ------------------------------------------------------------ observation */

const flowOut = new Float64Array(2);

/** Fill `o` with the 53 trained inputs. Ray geometry is kept in `view` for the "brain rays" overlay. */
export function observe(world, nav, self, target, flow, o, view = null) {
  const { x, y, vx, vy } = self;
  const s2 = vx * vx + vy * vy;
  let hx = 1, hy = 0;
  if (s2 > 0.01) { const s = Math.sqrt(s2); hx = vx / s; hy = vy / s; }
  for (let i = 0; i < RAYS; i++) {
    const dx = hx * RC[i] - hy * RS[i], dy = hx * RS[i] + hy * RC[i];
    const d = world.raycast(x, y, dx, dy, RAY_MAX);
    o[i] = d / RAY_MAX;
    if (view) { view.rays[i * 2] = dx * d; view.rays[i * 2 + 1] = dy * d; }
  }
  const dx = target.x - x, dy = target.y - y;
  const los = world.lineOfSight(self, target);
  o[24] = dx / 18; o[25] = dy / 18; o[26] = Math.hypot(dx, dy) / 36;
  o[27] = target.vx / 7; o[28] = target.vy / 7; o[29] = los ? 1 : 0;
  const r = Math.hypot(x, y);
  o[30] = vx / 7; o[31] = vy / 7; o[32] = r / 18;
  o[33] = r > 1e-10 ? y / r : 0; o[34] = r > 1e-10 ? x / r : 1;
  for (let i = 35; i < 51; i++) o[i] = 0;
  if (world.fluid && flow) {
    PROBES.forEach(([px, py], i) => {
      flow.sample(x + px, y + py, flowOut);
      o[35 + i * 2] = flowOut[0] / 5; o[36 + i * 2] = flowOut[1] / 5;
    });
  }
  let inner = -1;
  while (inner < world.outer && world.R[inner + 1] <= r) inner++;
  for (let side = 0; side < 2; side++) {
    const ring = inner + side;
    if (ring < 0 || ring >= world.outer) continue;
    let best = 1e5, gx = 0, gy = 0;
    for (let k = 0; k < world.nGap; k++) {
      if (world.gapRing[k] !== ring) continue;
      const ax = world.gap[k * 2] - x, ay = world.gap[k * 2 + 1] - y, d = ax * ax + ay * ay;
      if (d < best) { best = d; gx = ax; gy = ay; }
    }
    o[45 + side * 2] = gx / 18; o[46 + side * 2] = gy / 18;
    o[49 + side] = world.rotate ? world.omega[ring] : 0;
  }
  const way = nav.route(world, x, y, target.x, target.y, los);
  o[51] = way.x; o[52] = way.y;
  if (view) { view.x = x; view.y = y; view.los = los; view.wx = way.x; view.wy = way.y; }
  return o;
}

/* ------------------------------------------------------------ controllers */

/** Runs a policy at the trained 10 Hz decision rate. */
export class NeuralAgent {
  constructor(net) {
    this.net = net;
    this.nav = new Navigator();
    this.obs = new Float64Array(OBS_DIM);
    this.view = { rays: new Float64Array(RAYS * 2), x: 0, y: 0, los: false, wx: 1, wy: 0 };
    this.trained = true;
  }

  act(world, self, target, flow, frame) {
    if (frame % DECISION_FRAMES) return;
    observe(world, this.nav, self, target, flow, this.obs, this.view);
    const a = this.net.forward(this.obs);
    self.cx = a[0]; self.cy = a[1];
  }
}

/** Hand-written stand-in used only until trained weights are present. Always labelled CALIBRATING. */
export class StandInTagger {
  constructor(level, rand = Math.random) {
    this.level = level;
    this.rand = rand;
    this.nav = new Navigator();
    this.obs = new Float64Array(OBS_DIM);
    this.view = { rays: new Float64Array(RAYS * 2), x: 0, y: 0, los: false, wx: 1, wy: 0 };
    this.heading = rand() * Math.PI * 2;
    this.trained = false;
  }

  act(world, self, target, flow, frame) {
    if (frame % DECISION_FRAMES) return;
    const { obs: o, view } = this;
    observe(world, this.nav, self, target, flow, o, view);
    if (this.level === 'gen0') {
      this.heading += (this.rand() - 0.5) * 1.3 + (o[0] < 0.12 ? 1.4 : 0);
      self.cx = 0.55 * Math.cos(this.heading); self.cy = 0.55 * Math.sin(this.heading);
      return;
    }
    const boss = this.level === 'boss';
    let x = view.wx, y = view.wy;
    if (boss && view.los) {
      const lead = Math.min(0.7, Math.hypot(target.x - self.x, target.y - self.y) / 9);
      const tx = target.x + target.vx * lead - self.x, ty = target.y + target.vy * lead - self.y, d = Math.hypot(tx, ty) || 1;
      x = tx / d; y = ty / d;
    }
    // Cancel sideways drift so corners are taken cleanly.
    const side = -self.vx * y + self.vy * x, k = boss ? 0.16 : 0.05;
    x += y * side * k; y -= x * side * k;
    const m = (boss ? 1 : 0.72) / Math.max(1e-6, Math.hypot(x, y));
    self.cx = x * m; self.cy = y * m;
  }
}

/** Scripted runner for the AI demo: heads for the reachable spot the tagger is slowest to reach. */
export class Evader {
  constructor() {
    this.nav = new Navigator();
    this.mine = new Int32Array(GRID_N * GRID_N);
    this.theirs = new Int32Array(GRID_N * GRID_N);
    this.goal = null;
    this.next = 0;
  }

  act(world, self, tagger, flow, frame) {
    if (frame % DECISION_FRAMES) return;
    const near = Math.hypot(self.x - tagger.x, self.y - tagger.y);
    if (!this.goal || frame >= this.next || Math.hypot(self.x - this.goal.x, self.y - this.goal.y) < 1) {
      const { mine, theirs, nav } = this;
      nav.distances(world, self.x, self.y, mine);
      nav.distances(world, tagger.x, tagger.y, theirs);
      let best = -1e9, pick = -1;
      for (let k = 0; k < mine.length; k += 3) {
        if (mine[k] < 0 || theirs[k] < 0) continue;
        const lead = theirs[k] - mine[k] * 1.12;
        const score = Math.min(lead, 26) + theirs[k] * 0.28 - mine[k] * 0.1;
        if (score > best) { best = score; pick = k; }
      }
      if (pick >= 0) this.goal = { x: Navigator.x(pick), y: Navigator.y(pick) };
      this.next = frame + (near < 5 ? 0.3 : 1.1) * FPS;
    }
    const los = world.lineOfSight(self, this.goal ?? tagger);
    const way = this.goal ? this.nav.route(world, self.x, self.y, this.goal.x, this.goal.y, los) : { x: 1, y: 0 };
    self.cx = way.x; self.cy = way.y;
  }
}
