// Live 2D Navier-Stokes. Port of sim/flow.cpp: 128 x 128 staggered stable fluids with
// no-slip maze walls, box-averaged to the 64 x 64 field the agents feel and observe.
export const SIM_N = 128;
export const FIELD_N = 64;
export const EXTENT = 19.5;
const L = SIM_N * SIM_N;
const DX = (2 * EXTENT) / SIM_N;
const NU = 0.014;

export class FluidSolver {
  constructor(world) {
    this.world = world;
    const f = () => new Float32Array(L);
    this.vx = f(); this.vy = f(); this.ax = f(); this.ay = f();
    this.u = f(); this.v = f(); this.p = f(); this.q = f(); this.div = f(); this.w = f(); this.inv = f();
    this.jx = f(); this.jy = f(); this.sx = f(); this.sy = f(); this.gx = f(); this.gy = f();
    this.phase = f(); this.rate = f();
    this.wet = new Uint8Array(L); this.fu = new Uint8Array(L); this.fv = new Uint8Array(L);
    this.cells = new Int32Array(L); this.nWet = 0;
    this.t = 0;
    this.build();
  }

  /** Rasterise walls and pumps for the world's current ring angles. */
  build() {
    const { world, wet } = this, R = world.R;
    this.gx.fill(0); this.gy.fill(0);
    for (let k = 0; k < L; k++) {
      const x = ((k % SIM_N) + 0.5) * DX - EXTENT, y = (Math.floor(k / SIM_N) + 0.5) * DX - EXTENT;
      const r = Math.hypot(x, y), q = Math.atan2(y, x), s = Math.sin(q), c = Math.cos(q);
      wet[k] = r < world.R[world.outer] - 0.21 && world.nearest(x, y, 0.21) >= 0.21 * 0.21 ? 1 : 0;
      let lane = 0;
      while (lane < R.length && R[lane] < r) lane++;
      const tan = (lane % 2 ? -1 : 1) * (11.5 + 4.5 * Math.cos(3 * q + lane) + 3 * Math.sin(7 * q - r));
      const rad = 6 * Math.cos(4 * q - r);
      this.jx[k] = -s * tan; this.jy[k] = c * tan;
      this.sx[k] = c * rad; this.sy[k] = s * rad;
      this.phase[k] = 4 * q + r * 0.5;
      this.rate[k] = 5.5 + Math.cos(r * 3 + q * 5);
    }
    // Doorway jets: Gaussian pumps through every ring gap.
    world.maze.gap_centers.forEach(([j, a], i) => {
      const gx = world.gap[i * 2], gy = world.gap[i * 2 + 1];
      const sign = (j + Math.trunc(a * 7)) % 2 ? -1 : 1;
      const i0 = Math.max(0, Math.floor((gx - 6.7 + EXTENT) / DX)), i1 = Math.min(SIM_N - 1, Math.ceil((gx + 6.7 + EXTENT) / DX));
      const j0 = Math.max(0, Math.floor((gy - 6.7 + EXTENT) / DX)), j1 = Math.min(SIM_N - 1, Math.ceil((gy + 6.7 + EXTENT) / DX));
      for (let n = j0; n <= j1; n++) for (let m = i0; m <= i1; m++) {
        const x = (m + 0.5) * DX - EXTENT, y = (n + 0.5) * DX - EXTENT, k = n * SIM_N + m;
        const d = sign * 18 * Math.exp(-((x - gx) ** 2 + (y - gy) ** 2) / 2.8), r = Math.max(1e-9, Math.hypot(x, y));
        this.gx[k] += (x / r) * d; this.gy[k] += (y / r) * d;
      }
    });
    this.nWet = 0;
    for (let k = 0; k < L; k++) {
      this.fu[k] = this.fv[k] = this.inv[k] = 0;
      if (!wet[k]) { this.vx[k] = this.vy[k] = this.p[k] = this.q[k] = this.u[k] = this.v[k] = 0; continue; }
      this.cells[this.nWet++] = k;
      this.fu[k] = wet[k - 1]; this.fv[k] = wet[k - SIM_N];
      this.inv[k] = 1 / Math.max(1, wet[k - 1] + wet[k + 1] + wet[k - SIM_N] + wet[k + SIM_N]);
    }
  }

  /** Start from an exported 64 x 64 frame instead of still air. */
  seed(low) {
    for (let k = 0; k < L; k++) {
      const c = (Math.floor(k / SIM_N) >> 1) * FIELD_N + ((k % SIM_N) >> 1);
      this.vx[k] = this.wet[k] ? low[c * 2] : 0;
      this.vy[k] = this.wet[k] ? low[c * 2 + 1] : 0;
    }
  }

  step(dt = 1 / 60, iterations = 32) {
    const { vx, vy, ax, ay, u, v, div, w, wet, fu, fv, inv, cells, nWet } = this;
    const N = SIM_N, t = this.t, curl = 0.5 / DX, visc = NU / (DX * DX), back = dt / DX;
    const lim = N - 1.001;
    for (let n = 0; n < nWet; n++) {
      const k = cells[n];
      w[k] = curl * (vy[k + 1] - vy[k - 1] - vx[k + N] + vx[k - N]);
    }
    for (let n = 0; n < nWet; n++) {
      const k = cells[n], i = k % N, j = (k - i) / N, x0 = vx[k], y0 = vy[k];
      // Midpoint back-trace.
      let X = i - 0.5 * back * x0, Y = j - 0.5 * back * y0;
      X = X < 0 ? 0 : X > lim ? lim : X; Y = Y < 0 ? 0 : Y > lim ? lim : Y;
      let ii = X | 0, jj = Y | 0, a = X - ii, b = Y - jj, m = jj * N + ii;
      let w00 = (1 - a) * (1 - b), w10 = a * (1 - b), w01 = (1 - a) * b, w11 = a * b;
      const mx = vx[m] * w00 + vx[m + 1] * w10 + vx[m + N] * w01 + vx[m + N + 1] * w11;
      const my = vy[m] * w00 + vy[m + 1] * w10 + vy[m + N] * w01 + vy[m + N + 1] * w11;
      X = i - back * mx; Y = j - back * my;
      X = X < 0 ? 0 : X > lim ? lim : X; Y = Y < 0 ? 0 : Y > lim ? lim : Y;
      ii = X | 0; jj = Y | 0; a = X - ii; b = Y - jj; m = jj * N + ii;
      w00 = (1 - a) * (1 - b); w10 = a * (1 - b); w01 = (1 - a) * b; w11 = a * b;
      const zx = vx[m] * w00 + vx[m + 1] * w10 + vx[m + N] * w01 + vx[m + N + 1] * w11;
      const zy = vy[m] * w00 + vy[m + 1] * w10 + vy[m + N] * w01 + vy[m + N + 1] * w11;
      const lx = vx[k + 1] + vx[k - 1] + vx[k + N] + vx[k - N] - 4 * x0;
      const ly = vy[k + 1] + vy[k - 1] + vy[k + N] + vy[k - N] - 4 * y0;
      // Vorticity confinement keeps the corner eddies alive.
      const gx = Math.abs(w[k + 1]) - Math.abs(w[k - 1]), gy = Math.abs(w[k + N]) - Math.abs(w[k - N]);
      const g = (2.25 * DX * w[k]) / Math.sqrt(gx * gx + gy * gy + 1e-7);
      const ph = this.phase[k], rate = this.rate[k];
      const A = 0.8 + 0.2 * Math.cos(0.98 * t + ph), B = Math.sin(1.61 * t + ph), C = 0.45 + 0.55 * Math.sin(1.3 * t - 0.3 * ph);
      const dx = this.jx[k] * A + this.sx[k] * B + this.gx[k] * C;
      const dy = this.jy[k] * A + this.sy[k] * B + this.gy[k] * C;
      ax[k] = zx + dt * (lx * visc + gy * g + (dx - x0) * rate);
      ay[k] = zy + dt * (ly * visc - gx * g + (dy - y0) * rate);
    }
    for (let n = 0; n < nWet; n++) {
      const k = cells[n];
      u[k] = fu[k] ? 0.5 * (ax[k - 1] + ax[k]) : 0;
      v[k] = fv[k] ? 0.5 * (ay[k - N] + ay[k]) : 0;
    }
    for (let n = 0; n < nWet; n++) {
      const k = cells[n];
      div[k] = u[k + 1] - u[k] + v[k + N] - v[k];
    }
    let p = this.p, q = this.q;
    for (let it = 0; it < iterations; it++) {
      for (let n = 0; n < nWet; n++) {
        const k = cells[n];
        q[k] = 0.22 * p[k] + 0.78 * inv[k] * (p[k - 1] + p[k + 1] + p[k - N] + p[k + N] - div[k]);
      }
      const s = p; p = q; q = s;
    }
    this.p = p; this.q = q;
    for (let n = 0; n < nWet; n++) {
      const k = cells[n];
      if (fu[k]) u[k] -= p[k] - p[k - 1];
      if (fv[k]) v[k] -= p[k] - p[k - N];
    }
    for (let n = 0; n < nWet; n++) {
      const k = cells[n];
      vx[k] = 0.5 * (u[k] + u[k + 1]);
      vy[k] = 0.5 * (v[k] + v[k + N]);
    }
    this.t += dt;
  }

  lowres(out = new Float32Array(FIELD_N * FIELD_N * 2)) {
    const { vx, vy } = this, N = SIM_N;
    for (let c = 0; c < FIELD_N * FIELD_N; c++) {
      const k = (c >> 6) * 2 * N + (c & 63) * 2;
      out[c * 2] = 0.25 * (vx[k] + vx[k + 1] + vx[k + N] + vx[k + N + 1]);
      out[c * 2 + 1] = 0.25 * (vy[k] + vy[k + 1] + vy[k + N] + vy[k + N + 1]);
    }
    return out;
  }
}

/** Bilinear sample of a 64 x 64 field, identical indexing to the trainer. */
export function sampleField(f, x, y, out, scale = 1, add = false) {
  const N = FIELD_N;
  let X = ((x + EXTENT) * N) / (2 * EXTENT) - 0.5, Y = ((y + EXTENT) * N) / (2 * EXTENT) - 0.5;
  X = X < 0 ? 0 : X > N - 1 ? N - 1 : X; Y = Y < 0 ? 0 : Y > N - 1 ? N - 1 : Y;
  const i = Math.min(N - 2, X | 0), j = Math.min(N - 2, Y | 0), a = X - i, b = Y - j, k = (j * N + i) * 2;
  const p = (1 - a) * (1 - b) * scale, q = a * (1 - b) * scale, r = (1 - a) * b * scale, s = a * b * scale;
  const ux = f[k] * p + f[k + 2] * q + f[k + 2 * N] * r + f[k + 2 * N + 2] * s;
  const uy = f[k + 1] * p + f[k + 3] * q + f[k + 2 * N + 1] * r + f[k + 2 * N + 3] * s;
  if (add) { out[0] += ux; out[1] += uy; } else { out[0] = ux; out[1] = uy; }
  return out;
}

/** Time-interpolated live field. Solver runs in a worker, inline when workers are unavailable. */
export class LiveFlow {
  constructor(world, { seed = null, worker = true, WorldClass = null } = {}) {
    this.world = world;
    const n = FIELD_N * FIELD_N * 2;
    this.prev = new Float32Array(n);
    this.next = new Float32Array(n);
    if (seed) { this.prev.set(seed); this.next.set(seed); }
    this.alpha = 1;
    this.owed = 0;
    this.busy = false;
    this.time = 0;
    this.ready = false;
    this.solver = null;
    this.worker = null;
    if (worker && typeof Worker !== 'undefined') {
      try {
        this.worker = new Worker(new URL('./fluid.worker.js', import.meta.url), { type: 'module' });
        this.worker.onmessage = (e) => this.#accept(e.data);
        this.worker.onerror = () => { this.worker?.terminate(); this.worker = null; this.busy = false; this.#inline(seed); };
        this.worker.postMessage({ init: true, maze: world.maze, rotate: world.rotate, fluid: world.fluid, seed });
        this.busy = true;
      } catch { this.worker = null; }
    }
    if (!this.worker) this.#inline(seed);
  }

  #inline(seed) {
    this.solver = new FluidSolver(this.world);
    if (seed) this.solver.seed(seed); else this.solver.t = -2;
    for (let i = 0; i < (seed ? 12 : 120); i++) this.solver.step();
    this.solver.lowres(this.next);
    this.prev.set(this.next);
    this.ready = true;
  }

  #accept(field) {
    this.busy = false;
    if (!this.ready) { this.ready = true; this.prev.set(field); this.next.set(field); this.alpha = 1; return; }
    const done = this.prev;
    this.prev = this.next;
    this.next = field;
    this.alpha = 0;
    this.worker?.postMessage({ recycle: done }, [done.buffer]);
  }

  /** Call once per 60 Hz frame. */
  tick(worldTime) {
    this.time = worldTime;
    this.alpha = Math.min(1, this.alpha + 0.5);
    this.owed = Math.min(4, this.owed + 1);
    if (this.owed < 2 || this.busy || this.alpha < 1) return;
    const steps = this.owed;
    this.owed = 0;
    if (this.worker) {
      this.busy = true;
      this.worker.postMessage({ steps, time: worldTime });
    } else {
      this.solver.step(steps / 60, 20);
      const spare = this.prev;
      this.prev = this.next;
      this.next = this.solver.lowres(spare);
      this.alpha = 0;
    }
  }

  sample(x, y, out) {
    sampleField(this.prev, x, y, out, 1 - this.alpha);
    return sampleField(this.next, x, y, out, this.alpha, true);
  }

  dispose() { this.worker?.terminate(); this.worker = null; }
}

/** Massless tracers. Output per tracer: x0,y0,x1,y1,speed,alpha. */
export class Streamlines {
  constructor(world, count, rand = Math.random) {
    this.world = world;
    this.count = count;
    this.rand = rand;
    this.x = new Float32Array(count); this.y = new Float32Array(count);
    this.age = new Float32Array(count); this.life = new Float32Array(count);
    this.segments = new Float32Array(count * 6);
    this.u = new Float64Array(2);
    for (let i = 0; i < count; i++) { this.#respawn(i); this.age[i] = rand() * this.life[i]; }
  }

  #respawn(i) {
    const { world, rand } = this;
    for (let tries = 0; tries < 12; tries++) {
      const r = 18.2 * Math.sqrt(rand()), a = rand() * Math.PI * 2, x = r * Math.cos(a), y = r * Math.sin(a);
      if (world.nearest(x, y, 0.26) >= 0.26 * 0.26) { this.x[i] = x; this.y[i] = y; break; }
    }
    this.age[i] = 0;
    this.life[i] = 1.2 + rand() * 2.6;
  }

  step(flow, dt) {
    const { world, x, y, u, segments: s } = this, near = 0.235;
    for (let i = 0; i < this.count; i++) {
      this.age[i] += dt;
      if (this.age[i] > this.life[i]) this.#respawn(i);
      const x0 = x[i], y0 = y[i];
      flow.sample(x0, y0, u);
      flow.sample(x0 + u[0] * dt * 0.5, y0 + u[1] * dt * 0.5, u);
      let x1 = x0 + u[0] * dt, y1 = y0 + u[1] * dt;
      if (world.nearest(x1, y1, near) < near * near) {
        // Slide around the wall face; drop tracers a moving wall has swallowed.
        const nx = x1 - world.hit.x, ny = y1 - world.hit.y, d = Math.hypot(nx, ny);
        if (d < 0.1) { this.#respawn(i); x1 = x[i]; y1 = y[i]; s.fill(0, i * 6, i * 6 + 6); continue; }
        x1 = world.hit.x + (nx / d) * near; y1 = world.hit.y + (ny / d) * near;
      }
      const speed = Math.hypot(u[0], u[1]);
      const k = this.age[i] / this.life[i];
      x[i] = x1; y[i] = y1;
      const o = i * 6;
      s[o] = x0; s[o + 1] = y0; s[o + 2] = x1; s[o + 3] = y1; s[o + 4] = speed;
      s[o + 5] = Math.min(1, k * 8, (1 - k) * 4) * Math.min(1, 0.15 + speed * 0.3);
      if (speed < 0.12) this.age[i] += dt * 3;
    }
    return s;
  }
}
