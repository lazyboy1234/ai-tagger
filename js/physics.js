// Exact port of sim/sim.cpp (geometry, ray casts, contacts, integration).
// World is XY in metres, +Y north, yaw CCW from +X. 60 Hz frames, 4 substeps.
import { MAZE } from './maze.js';

export const FPS = 60;
export const SUBSTEPS = 4;
export const DT = 1 / (FPS * SUBSTEPS);
export const DECISION_FRAMES = 6;
export const AGENT_RADIUS = 0.42;
export const TAG_RADIUS = 0.92;
export const WALL_HALF = 0.21;
export const CLEAR = AGENT_RADIUS + WALL_HALF; // 0.63 m from a wall centreline
export const TAGGER = 0;
export const RUNNER = 1;
export const ACCEL = [20, 18];
export const CAP = [6.6, 6.2];
export const FLUID_CAP = [9.1, 8.6];
export const DRAG = 0.46;
export const FLUID_DRAG = 2.15;
export const TURN_TAU = 0.09;

export const GRID_N = 145;
const GRID_SIZE = GRID_N * GRID_N;
const EPS = 1e-12;

export class World {
  /** @param {{rotate?:boolean, fluid?:boolean, maze?:object}} opts */
  constructor({ rotate = false, fluid = false, maze = MAZE } = {}) {
    this.maze = maze;
    this.rotate = rotate;
    this.fluid = fluid;
    this.R = maze.radii;
    this.omega = maze.ring_omega;
    this.rings = this.R.length;
    this.outer = this.rings - 1;

    const byRing = (a, b) => a[0] - b[0];
    const arcs = [...maze.wall_arcs].sort(byRing);
    const bars = [...maze.wall_radials].sort(byRing);
    const gaps = maze.gap_centers;
    this.nArc = arcs.length;
    this.nBar = bars.length;
    this.nGap = gaps.length;
    this.arcStart = this.#starts(arcs);
    this.barStart = this.#starts(bars);

    // Base state (phase 0) and current state: arcs [lx,ly,rx,ry], bars [cx,cy], gaps [x,y].
    this.arc0 = new Float64Array(this.nArc * 4);
    this.arc = new Float64Array(this.nArc * 4);
    this.bar0 = new Float64Array(this.nBar * 2);
    this.bar = new Float64Array(this.nBar * 2);
    this.barA = new Float64Array(this.nBar);
    this.barB = new Float64Array(this.nBar);
    this.gap0 = new Float64Array(this.nGap * 2);
    this.gap = new Float64Array(this.nGap * 2);
    this.arcRing = arcs.map((a) => a[0]);
    this.barRing = bars.map((b) => b[0]);
    this.gapRing = gaps.map((g) => g[0]);
    arcs.forEach(([j, , , t0, t1], i) => {
      const r = this.R[j];
      this.arc0.set([Math.cos(t0) * r, Math.sin(t0) * r, Math.cos(t1) * r, Math.sin(t1) * r], i * 4);
    });
    bars.forEach(([, r0, r1, t], i) => {
      this.bar0.set([Math.cos(t), Math.sin(t)], i * 2);
      this.barA[i] = r0;
      this.barB[i] = r1;
    });
    gaps.forEach(([j, t], i) => {
      this.gap0.set([Math.cos(t) * this.R[j], Math.sin(t) * this.R[j]], i * 2);
    });

    this.hit = { x: 0, y: 0, ring: 0, d2: 0 };
    this.walkable = new Uint8Array(GRID_SIZE);
    this.walkTime = NaN;
    this.time = NaN;
    this.setTime(0);
  }

  #starts(list) {
    const s = new Int32Array(this.rings + 1);
    for (const w of list) s[w[0] + 1]++;
    for (let i = 1; i <= this.rings; i++) s[i] += s[i - 1];
    return s;
  }

  phaseOf(ring) {
    return this.rotate ? this.omega[ring] * this.time : 0;
  }

  setTime(t) {
    if (t === this.time) return;
    const first = Number.isNaN(this.time);
    this.time = t;
    if (!this.rotate && !first) return;
    const cs = [];
    for (let j = 0; j < this.rings; j++) {
      const a = this.phaseOf(j);
      cs.push(Math.cos(a), Math.sin(a));
    }
    const spin = (src, dst, ring, stride) => {
      for (let i = 0; i < ring.length; i++) {
        const c = cs[ring[i] * 2], s = cs[ring[i] * 2 + 1];
        for (let k = i * stride; k < (i + 1) * stride; k += 2) {
          const x = src[k], y = src[k + 1];
          dst[k] = x * c - y * s;
          dst[k + 1] = x * s + y * c;
        }
      }
    };
    spin(this.arc0, this.arc, this.arcRing, 4);
    spin(this.bar0, this.bar, this.barRing, 2);
    spin(this.gap0, this.gap, this.gapRing, 2);
  }

  #onArc(k, x, y) {
    if (this.arcRing[k] === this.outer) return true;
    const a = this.arc, i = k * 4;
    return a[i] * y - a[i + 1] * x >= 0 && x * a[i + 3] - y * a[i + 2] >= 0;
  }

  /** Squared distance to the nearest wall centreline within `limit`; closest point lands in this.hit. */
  nearest(x, y, limit) {
    const { R, arc, bar, arcStart, barStart, hit } = this;
    const r = Math.sqrt(x * x + y * y);
    let best = limit * limit;
    for (let j = 0; j < this.rings; j++) {
      if (Math.abs(r - R[j]) < limit) {
        for (let k = arcStart[j]; k < arcStart[j + 1]; k++) {
          if (this.#onArc(k, x, y)) {
            const h = r - R[j];
            if (h * h < best) {
              const s = R[j] / Math.max(r, EPS);
              hit.x = x * s; hit.y = y * s; hit.ring = j; best = h * h;
            }
            break;
          }
          for (let e = k * 4; e < k * 4 + 4; e += 2) {
            const dx = x - arc[e], dy = y - arc[e + 1], d = dx * dx + dy * dy;
            if (d < best) { hit.x = arc[e]; hit.y = arc[e + 1]; hit.ring = j; best = d; }
          }
        }
      }
      if (r > R[j] - limit && r < R[j] + 2.8 + limit) {
        for (let k = barStart[j]; k < barStart[j + 1]; k++) {
          const cx = bar[k * 2], cy = bar[k * 2 + 1];
          const u = Math.min(this.barB[k], Math.max(this.barA[k], cx * x + cy * y));
          const dx = x - cx * u, dy = y - cy * u, d = dx * dx + dy * dy;
          if (d < best) { hit.x = cx * u; hit.y = cy * u; hit.ring = j; best = d; }
        }
      }
    }
    hit.d2 = best;
    return best;
  }

  clearance(x, y, limit) {
    return Math.sqrt(this.nearest(x, y, limit));
  }

  /** Distance along unit direction (dx,dy) to the first wall surface of half width w, at most `max`. */
  raycast(x, y, dx, dy, max, w = WALL_HALF) {
    const { R, arc, bar, arcStart, barA, barB } = this;
    let best = max;
    const r = Math.sqrt(x * x + y * y);
    const b = -(x * dx + y * dy);
    const h = x * dy - y * dx, h2 = h * h, w2 = w * w;
    const cap = (cx, cy) => {
      const ux = cx - x, uy = cy - y;
      const c = ux * dx + uy * dy, e = ux * dy - uy * dx;
      if (c > 0 && c < best + w && e * e < w2) best = Math.min(best, Math.max(0, c - Math.sqrt(w2 - e * e)));
    };
    for (let j = 0; j < this.rings; j++) {
      if (Math.abs(R[j] - r) > best + w) continue;
      for (let side = -1; side <= 1; side += 2) {
        const radius = R[j] + side * w;
        if (h2 > radius * radius) continue;
        const t = Math.sqrt(radius * radius - h2);
        for (let q = -1; q <= 1; q += 2) {
          const a = b + q * t;
          if (a <= 0 || a >= best) continue;
          const vx = x + dx * a, vy = y + dy * a;
          for (let k = arcStart[j]; k < arcStart[j + 1]; k++) {
            if (this.#onArc(k, vx, vy)) { best = a; break; }
          }
        }
      }
      if (j !== this.outer) {
        for (let k = arcStart[j] * 4; k < arcStart[j + 1] * 4; k += 2) cap(arc[k], arc[k + 1]);
      }
    }
    for (let k = 0; k < this.nBar; k++) {
      const cx = bar[k * 2], cy = bar[k * 2 + 1], a = barA[k], z = barB[k];
      const u = cx * x + cy * y;
      if (u + best < a - w || u - best > z + w) continue;
      const s = cx * dy - cy * dx, v = cx * y - cy * x;
      if (Math.abs(s) > EPS) {
        for (let side = -1; side <= 1; side += 2) {
          const t = (side * w - v) / s;
          if (t > 0 && t < best) {
            const along = u + (cx * dx + cy * dy) * t;
            if (along >= a && along <= z) best = t;
          }
        }
      }
      cap(cx * a, cy * a);
      cap(cx * z, cy * z);
    }
    return best;
  }

  /** Straight segment stays clear of walls inflated to half width w. */
  segmentClear(x, y, tx, ty, w = WALL_HALF) {
    const dx = tx - x, dy = ty - y, d = Math.hypot(dx, dy);
    return d < 1e-9 || this.raycast(x, y, dx / d, dy / d, d, w) >= d;
  }

  lineOfSight(a, b) {
    return this.segmentClear(a.x, a.y, b.x, b.y);
  }

  canTag(a, b) {
    const dx = a.x - b.x, dy = a.y - b.y;
    return dx * dx + dy * dy <= TAG_RADIUS * TAG_RADIUS && this.lineOfSight(a, b);
  }

  /** 145 x 145 walkability grid, refreshed when moving walls have moved. */
  grid() {
    const t = this.rotate ? this.time : 0;
    if (this.walkTime === t) return this.walkable;
    this.walkTime = t;
    for (let i = 0; i < GRID_SIZE; i++) {
      const x = (i % GRID_N) * 0.25 - 18, y = Math.floor(i / GRID_N) * 0.25 - 18;
      this.walkable[i] = x * x + y * y < 17.865 * 17.865 && this.nearest(x, y, 0.636) > 0.635 * 0.635 ? 1 : 0;
    }
    return this.walkable;
  }

  /** Push a body out of every wall; velocity into the (possibly moving) wall is removed. */
  resolve(b) {
    const { hit } = this;
    for (let k = 0; k < 512; k++) {
      if (this.nearest(b.x, b.y, 0.63001) >= 0.63001 * 0.63001) return this.#capSpeed(b);
      let nx = b.x - hit.x, ny = b.y - hit.y;
      const inv = 1 / Math.max(EPS, Math.hypot(nx, ny));
      nx *= inv; ny *= inv;
      b.x = hit.x + nx * 0.630011;
      b.y = hit.y + ny * 0.630011;
      const w = this.rotate ? this.omega[hit.ring] : 0;
      const rel = (b.vx + hit.y * w) * nx + (b.vy - hit.x * w) * ny;
      if (rel < 0) { b.vx -= nx * rel; b.vy -= ny * rel; }
    }
    this.#capSpeed(b);
    // Two counter-rotating walls can pinch a body faster than the loop settles: step to the nearest free point.
    if (!this.rotate || this.clearance(b.x, b.y, 0.64) >= CLEAR) return;
    for (let radius = 0.00004; radius < 0.18; radius *= 1.25) {
      for (let k = 0; k < 96; k++) {
        const x = b.x + Math.cos((k * Math.PI) / 48) * radius, y = b.y + Math.sin((k * Math.PI) / 48) * radius;
        if (Math.hypot(x, y) <= 17.87 && this.clearance(x, y, 0.64) > 0.63001) { b.x = x; b.y = y; return; }
      }
    }
  }

  /** Moving walls may shove a body, but never past its own top speed. */
  #capSpeed(b) {
    if (!this.rotate) return;
    const v = Math.hypot(b.vx, b.vy), cap = CAP[b.role];
    if (v > cap) { b.vx *= cap / v; b.vy *= cap / v; }
  }
}

export function makeBody(role, x = 0, y = 0) {
  return { role, x, y, vx: 0, vy: 0, ax: 0, ay: 0, px: x, py: y, cx: 0, cy: 0 };
}

const flowAt = new Float64Array(2);

/** One 1/240 s substep. (cx,cy) is a world XY thrust command with length <= 1. */
export function substep(world, b, cx, cy, flow) {
  let ux = 0, uy = 0;
  const fluid = world.fluid && flow;
  if (fluid) { flow.sample(b.x, b.y, flowAt); ux = flowAt[0]; uy = flowAt[1]; }
  b.ax += (cx - b.ax) * (DT / TURN_TAU);
  b.ay += (cy - b.ay) * (DT / TURN_TAU);
  const speed = Math.hypot(b.vx, b.vy), acc = ACCEL[b.role];
  let fx = b.ax * acc - b.vx * DRAG * speed;
  let fy = b.ay * acc - b.vy * DRAG * speed;
  if (fluid) { fx += (ux - b.vx) * FLUID_DRAG; fy += (uy - b.vy) * FLUID_DRAG; }
  b.vx += fx * DT;
  b.vy += fy * DT;
  const cap = (world.fluid ? FLUID_CAP : CAP)[b.role], v = Math.hypot(b.vx, b.vy);
  if (v > cap) { b.vx *= cap / v; b.vy *= cap / v; }
  b.x += b.vx * DT;
  b.y += b.vy * DT;
  world.resolve(b);
}

/** Advance every body one 60 Hz frame. frame is the integer frame index before the step. */
export function stepFrame(world, bodies, frame, flow) {
  for (const b of bodies) {
    b.px = b.x; b.py = b.y;
    const m = Math.hypot(b.cx, b.cy);
    if (m > 1) { b.cx /= m; b.cy /= m; }
  }
  for (let h = 0; h < SUBSTEPS; h++) {
    world.setTime((frame + (h + 1) / SUBSTEPS) / FPS);
    if (flow?.setFrame) flow.setFrame(frame + h / SUBSTEPS);
    for (const b of bodies) substep(world, b, b.cx, b.cy, flow);
  }
}

/** Shortest-path helper on the shared walkability grid. Same search order as the trainer. */
export class Navigator {
  constructor() {
    this.parent = new Int32Array(GRID_SIZE);
    this.queue = new Int32Array(GRID_SIZE);
    this.stamp = new Int32Array(GRID_SIZE);
    this.mark = 0;
    this.nodes = new Int32Array(12);
    this.out = { x: 1, y: 0 };
  }

  static OFFSETS = [1, GRID_N, -1, -GRID_N, 1 + GRID_N, GRID_N - 1, -GRID_N - 1, 1 - GRID_N];
  static x(k) { return (k % GRID_N) * 0.25 - 18; }
  static y(k) { return Math.floor(k / GRID_N) * 0.25 - 18; }

  cell(grid, x, y) {
    const i = roundHalfAway(x * 4 + 72), j = roundHalfAway(y * 4 + 72);
    if (grid[j * GRID_N + i]) return j * GRID_N + i;
    let best = -1, dist = 1e6;
    for (let v = Math.max(0, j - 6); v <= Math.min(GRID_N - 1, j + 6); v++) {
      for (let u = Math.max(0, i - 6); u <= Math.min(GRID_N - 1, i + 6); u++) {
        const k = v * GRID_N + u;
        if (!grid[k]) continue;
        const dx = x - Navigator.x(k), dy = y - Navigator.y(k), d = dx * dx + dy * dy;
        if (d < dist) { dist = d; best = k; }
      }
    }
    return best;
  }

  /** Unit direction from (x,y) to the farthest visible waypoint on the path to (tx,ty). */
  route(world, x, y, tx, ty, los) {
    const out = this.out;
    const dir = (ax, ay) => {
      const d = 1 / Math.max(EPS, Math.hypot(ax - x, ay - y));
      out.x = (ax - x) * d; out.y = (ay - y) * d;
      return out;
    };
    const clear = (ax, ay) => world.segmentClear(x, y, ax, ay, 0.62999);
    if (los && clear(tx, ty)) return dir(tx, ty);
    const grid = world.grid();
    const start = this.cell(grid, x, y), end = this.cell(grid, tx, ty);
    if (start < 0 || end < 0 || start === end) return dir(tx, ty);
    const { parent, queue, stamp, nodes } = this, mark = ++this.mark;
    let a = 0, b = 1;
    queue[0] = end;
    stamp[end] = mark;
    while (a < b && stamp[start] !== mark) {
      const u = queue[a++];
      for (const o of Navigator.OFFSETS) {
        const v = u + o;
        if (grid[v] && stamp[v] !== mark) { stamp[v] = mark; parent[v] = u; queue[b++] = v; }
      }
    }
    if (stamp[start] !== mark) return dir(tx, ty);
    let n = 0;
    nodes[0] = start;
    while (n < 11 && nodes[n] !== end) { nodes[n + 1] = parent[nodes[n]]; n++; }
    for (let k = n; k > 0; k--) {
      const px = Navigator.x(nodes[k]), py = Navigator.y(nodes[k]);
      if (clear(px, py)) return dir(px, py);
    }
    return dir(Navigator.x(nodes[1]), Navigator.y(nodes[1]));
  }

  /** Step counts from (x,y) to every reachable cell (-1 when unreachable). */
  distances(world, x, y, dist) {
    const grid = world.grid(), { queue } = this;
    dist.fill(-1);
    const s = this.cell(grid, x, y);
    if (s < 0) return dist;
    let a = 0, b = 1;
    queue[0] = s;
    dist[s] = 0;
    while (a < b) {
      const u = queue[a++];
      for (const o of Navigator.OFFSETS) {
        const v = u + o;
        if (grid[v] && dist[v] < 0) { dist[v] = dist[u] + 1; queue[b++] = v; }
      }
    }
    return dist;
  }
}

function roundHalfAway(v) {
  return Math.sign(v) * Math.floor(Math.abs(v) + 0.5);
}

/** Random free position; with `far`, at least `minSteps` grid steps of walking away from it. */
export function spawn(world, nav, rand, far = null, minSteps = 0) {
  const grid = world.grid(), free = [];
  const dist = far ? nav.distances(world, far.x, far.y, new Int32Array(GRID_SIZE)) : null;
  for (let need = minSteps; ; need *= 0.8) {
    for (let k = 0; k < GRID_SIZE; k++) if (grid[k] && (!dist || dist[k] >= need)) free.push(k);
    if (free.length || need < 1) break;
  }
  const k = free[Math.floor(rand() * free.length)];
  return { x: Navigator.x(k), y: Navigator.y(k) };
}

export function rng(seed) {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Turn a player's stick or keys (x, y up to length 1) into a push. Let go and the runner brakes; turn and the
 * sideways slide is cancelled. The push never exceeds 1, so a player has exactly the agents' acceleration.
 */
export function steer(b, x, y) {
  const m = Math.hypot(x, y);
  if (m < 0.02) { b.cx = -0.3 * b.vx; b.cy = -0.3 * b.vy; } else {
    const ix = x / m, iy = y / m, side = 0.3 * (b.vy * ix - b.vx * iy), go = Math.min(1, m);
    b.cx = ix * go + iy * side; b.cy = iy * go - ix * side;
  }
  const n = Math.max(1, Math.hypot(b.cx, b.cy));
  b.cx /= n; b.cy /= n;
}
