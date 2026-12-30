// Articulated robots posed every frame: planted feet, two-bone IK, lean, bank and lunge.
const SCALE = 1.28; // drawn a little larger than the 0.42 m collision disc so both read from above
export const CAPSULE_STRIDE = 12; // ax ay az ra | bx by bz rb | r g b emissive

const JOINT = [0.045, 0.05, 0.06];
const SKINS = {
  tagger: { body: [0.72, 0.022, 0.026], dark: [0.36, 0.014, 0.018], eye: [1, 0.16, 0.1], glow: [1, 0.12, 0.08] },
  runner: { body: [0.035, 0.6, 0.68], dark: [0.02, 0.34, 0.42], eye: [0.92, 1, 1], glow: [0.35, 0.95, 1] },
};
const mix = (a, b, k) => a + (b - a) * k;
const ease = (a, rate, dt) => 1 - Math.exp(-rate * dt) * (a ?? 1);

export class Robot {
  constructor(kind) {
    this.kind = kind;
    this.skin = SKINS[kind];
    this.reset(0);
  }

  reset(yaw) {
    this.yaw = yaw;
    this.phase = 0;
    this.lean = 0; this.bank = 0; this.reach = 0; this.speed = 0;
    this.history = [];
    this.glows = [];
    this.clock = 0;
  }

  pose(b, other, scene, dt, out, n) {
    const v = Math.hypot(b.vx, b.vy), { skin } = this, chase = this.kind === 'tagger';
    const want = v > 0.35 ? Math.atan2(b.vy, b.vx) : Math.atan2(other.y - b.y, other.x - b.x);
    const turn = Math.atan2(Math.sin(want - this.yaw), Math.cos(want - this.yaw));
    const step = turn * ease(1, 14, dt);
    this.yaw += step;
    this.speed += (v - this.speed) * ease(1, 12, dt);
    const run = Math.min(1, this.speed / 5);
    const rate = dt > 0 ? step / dt : 0;
    this.bank += (Math.max(-0.42, Math.min(0.42, rate * 0.055 * run)) - this.bank) * ease(1, 9, dt);
    this.lean += (0.05 + run * 0.3 - this.lean) * ease(1, 8, dt);
    const gap = Math.hypot(other.x - b.x, other.y - b.y);
    const lunge = chase ? Math.max(0, Math.min(1, (3 - gap) / 1.8)) : 0;
    this.reach += (lunge - this.reach) * ease(1, 10, dt);

    // Trail history in world space, about 0.4 s long.
    this.clock += dt;
    if (dt > 0 && (!this.history.length || this.clock > 1 / 60)) {
      this.clock = 0;
      const h = this.history, l = h.length;
      if (l && Math.hypot(h[l - 2] - b.x, h[l - 1] - b.y) > 2) h.length = 0;
      h.push(b.x, b.y);
      if (h.length > 52) h.splice(0, 2);
    }

    const f = [Math.cos(this.yaw), Math.sin(this.yaw)], s = [f[1], -f[0]];
    // One gait cycle covers `stride` metres, so a planted foot stays where it landed.
    const stride = SCALE * mix(0.9, 2.5, Math.min(1, this.speed / 6.4)), stance = mix(0.6, 0.36, run);
    this.phase = (this.phase + (this.speed * dt) / stride) % 1;
    const w = this.phase * Math.PI * 2, moving = Math.min(1, this.speed / 0.8);
    const bob = Math.sin(w * 2 + 0.6) * 0.035 * run, hipZ = 0.86 - 0.05 * run - this.reach * 0.06 + bob;

    // Body frame: x forward, y right, z up, leaning about the hips.
    const cl = Math.cos(this.lean + this.reach * 0.28), sl = Math.sin(this.lean + this.reach * 0.28), tb = Math.tan(this.bank);
    const world = (x, y, z) => [f[0] * x + s[0] * y, f[1] * x + s[1] * y, z];
    const torso = (x, y, z) => world(x * cl + z * sl, y + tb * z * -0.55, hipZ + z * cl - x * sl);
    const twist = Math.sin(w) * 0.16 * run;

    const cap = (a, ra, c, rb, col, glow = 0) => {
      const o = n++ * CAPSULE_STRIDE;
      out[o] = b.x + a[0] * SCALE; out[o + 1] = b.y + a[1] * SCALE; out[o + 2] = a[2] * SCALE; out[o + 3] = ra * SCALE;
      out[o + 4] = b.x + c[0] * SCALE; out[o + 5] = b.y + c[1] * SCALE; out[o + 6] = c[2] * SCALE; out[o + 7] = rb * SCALE;
      out[o + 8] = col[0]; out[o + 9] = col[1]; out[o + 10] = col[2]; out[o + 11] = glow;
    };
    const ball = (p, r, col, glow) => cap(p, r, p, r, col, glow);
    /** Two-bone IK: middle joint for a chain a->c, bending toward pole. */
    const bend = (a, c, l1, l2, pole) => {
      let d = [c[0] - a[0], c[1] - a[1], c[2] - a[2]], len = Math.hypot(...d);
      const max = (l1 + l2) * 0.995;
      if (len > max) { for (let i = 0; i < 3; i++) c[i] = a[i] + (d[i] * max) / len; d = d.map((q) => (q * max) / len); len = max; }
      d = d.map((q) => q / Math.max(1e-4, len));
      const along = (l1 * l1 - l2 * l2 + len * len) / (2 * Math.max(1e-4, len)), h = Math.sqrt(Math.max(0, l1 * l1 - along * along));
      const k = pole[0] * d[0] + pole[1] * d[1] + pole[2] * d[2];
      const p = pole.map((q, i) => q - d[i] * k), m = Math.hypot(...p) || 1;
      return a.map((q, i) => q + d[i] * along + (p[i] / m) * h);
    };

    // Legs.
    for (const side of [-1, 1]) {
      const u = (this.phase + (side > 0 ? 0.5 : 0)) % 1, reach = (stride * stance) / 2 / SCALE;
      let x, z, kick;
      if (u < stance) { x = mix(reach, -reach, u / stance); z = 0.075; kick = 0; }
      else {
        const k = (u - stance) / (1 - stance), e = k * k * (3 - 2 * k);
        x = mix(-reach, reach, e); z = 0.075 + Math.sin(Math.PI * k) * mix(0.1, 0.3, run); kick = Math.sin(Math.PI * Math.min(1, k * 1.5)) * run;
      }
      x = x * moving + 0.03; z = mix(0.075, z + kick * 0.16, moving); x -= kick * 0.12;
      const hip = world(0, side * 0.115, hipZ), ankle = world(x - 0.04 * run, side * 0.1, z + 0.03);
      const knee = bend(hip, ankle, 0.44, 0.45, [f[0], f[1], 0.25]);
      const toe = world(x + 0.15, side * 0.11, Math.max(0.05, z - 0.03 - kick * 0.1));
      ball(hip, 0.088, JOINT);
      cap(hip, 0.092, knee, 0.07, skin.body);
      ball(knee, 0.076, JOINT);
      cap(knee.map((q, i) => mix(q, ankle[i], 0.14)), 0.074, ankle, 0.054, skin.body);
      cap(ankle, 0.062, toe, 0.055, skin.dark);
    }

    // Pelvis, waist, chest.
    cap(world(0, -0.07, hipZ + 0.02), 0.115, world(0, 0.07, hipZ + 0.02), 0.115, skin.dark);
    cap(torso(0, 0, 0.08), 0.085, torso(0, 0, 0.22), 0.09, JOINT);
    cap(torso(0.015 - twist * 0.3, -0.1, 0.36), 0.155, torso(0.015 + twist * 0.3, 0.1, 0.36), 0.155, skin.body);
    cap(torso(0.02, 0, 0.24), 0.12, torso(0.01, 0, 0.44), 0.15, skin.body);
    cap(torso(-0.13, -0.05, 0.38), 0.07, torso(-0.13, 0.05, 0.38), 0.07, skin.dark);

    // Arms swing against the legs; the tagger throws both hands forward when close.
    for (const side of [-1, 1]) {
      const swing = Math.sin(w + (side > 0 ? 0 : Math.PI)) * mix(0.08, 0.34, run) * moving;
      const sh = torso(side * twist * 0.6, side * 0.265, 0.43);
      const idle = torso(0.1 + swing, side * (0.31 - Math.max(0, swing) * 0.3), 0.1 + Math.abs(swing) * 0.42);
      const grab = torso(0.62 + 0.05 * Math.sin(w * 2 + side), side * 0.17, 0.42);
      const hand = idle.map((q, i) => mix(q, grab[i], this.reach));
      const elbow = bend(sh, hand, 0.29, 0.29, [-f[0] * 0.8 + s[0] * side * 0.5, -f[1] * 0.8 + s[1] * side * 0.5, -0.6]);
      ball(sh, 0.105, skin.body);
      cap(sh, 0.066, elbow, 0.056, skin.body);
      ball(elbow, 0.06, JOINT);
      cap(elbow.map((q, i) => mix(q, hand[i], 0.16)), 0.058, hand, 0.047, skin.body);
      const fx = hand[0] - elbow[0], fy = hand[1] - elbow[1], fz = hand[2] - elbow[2], fl = Math.hypot(fx, fy, fz) || 1;
      ball(hand, 0.056, JOINT);
      for (const k of [-1, 0, 1]) {
        const spread = k * 0.035 * (1 + this.reach);
        const tip = [hand[0] + (fx / fl) * 0.12 + s[0] * spread, hand[1] + (fy / fl) * 0.12 + s[1] * spread, hand[2] + (fz / fl) * 0.12];
        cap([hand[0] + s[0] * k * 0.026, hand[1] + s[1] * k * 0.026, hand[2]], 0.021, tip, 0.015, skin.dark);
      }
    }

    // Head: helmet, ear discs, eyes.
    const neck = torso(0.01, 0, 0.56), head = torso(0.05, 0, 0.74);
    cap(neck, 0.055, head, 0.055, JOINT);
    const at = (x, y, z) => [head[0] + f[0] * x + s[0] * y, head[1] + f[1] * x + s[1] * y, head[2] + z];
    cap(at(-0.03, 0, 0.02), 0.172, at(0.035, 0, -0.01), 0.16, skin.body);
    for (const side of [-1, 1]) cap(at(-0.02, side * 0.155, 0), 0.05, at(-0.02, side * 0.18, 0), 0.042, JOINT);
    const g = this.glows, lamp = (p, ...rest) => g.push([b.x + p[0] * SCALE, b.y + p[1] * SCALE, p[2] * SCALE, ...rest]);
    g.length = 0;
    if (chase) {
      cap(at(0.175, -0.082, 0.045), 0.03, at(0.185, 0.082, 0.045), 0.03, skin.eye, 1);
      lamp(at(0.2, 0, 0.05), 0.5 + scene.danger * 0.3, skin.glow, 0.55 + scene.danger * 0.35);
    } else {
      for (const side of [-1, 1]) {
        ball(at(0.155, side * 0.065, 0.045), 0.045, skin.eye, 1);
        lamp(at(0.18, side * 0.065, 0.05), 0.2, skin.glow, 0.4);
      }
    }
    return n;
  }
}
