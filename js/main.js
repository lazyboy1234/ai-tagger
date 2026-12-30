// Game loop, input and interface.
import { World, makeBody, stepFrame, steer, spawn, rng, Navigator, FPS, TAG_RADIUS, TAGGER, RUNNER } from './physics.js';
import { LiveFlow, Streamlines } from './fluid.js';
import { loadWeights, policyFor, NeuralAgent, StandInTagger, Evader } from './brain.js';
import { Renderer } from './renderer.js';

const ARENAS = {
  static: { name: 'Circular Labyrinth', note: 'Six rings, fixed walls.', place: 'Circular Labyrinth' },
  rotating: { name: 'Rotating Rings', note: 'Every ring turns. Gaps open and close.', place: 'Rotating Rings', rotate: true },
  fluid: { name: 'Fluid Vortex', note: 'The current pushes both of you.', place: 'Fluid Labyrinth', fluid: true },
};
const LEVELS = {
  gen0: { gen: 'Gen 0', rank: 'Rookie' },
  gen150: { gen: 'Gen 150', rank: 'Hunter' },
  boss: { gen: 'Gen 500', rank: 'Boss AI' },
};
const NEAR = 1.8, SAFE = 3, SPAWN_STEPS = 48;
const BEAM = 40, BEAM_HALF = 0.42, BEAM_LEN = 7;

const $ = (id) => document.getElementById(id);
const params = new URLSearchParams(location.search);
const pick = (value, table, alias, fallback) => (table[value] ? value : alias[value] ?? fallback);
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const coarse = matchMedia('(pointer: coarse)').matches;
document.documentElement.classList.toggle('touch', coarse);

const store = {
  get(k) { try { return localStorage.getItem(`ai-tagger.${k}`); } catch { return null; } },
  set(k, v) { try { localStorage.setItem(`ai-tagger.${k}`, v); } catch { /* private mode */ } },
};

const game = {
  state: 'loading',
  arena: pick(params.get('arena') ?? store.get('arena'), ARENAS, { 1: 'static', 2: 'rotating', 3: 'fluid' }, 'fluid'),
  level: pick(params.get('ai') ?? store.get('level'), LEVELS, { 0: 'gen0', 150: 'gen150', 500: 'boss' }, 'boss'),
  frame: 0, // world clock, never rewinds, so rings and currents flow on through a restart
  started: 0,
  misses: 0,
  tagger: makeBody(TAGGER), runner: makeBody(RUNNER),
};
const weights = { policies: {}, problems: [], fluid: null, maze: null };
const nav = new Navigator();
const rand = params.has('seed') ? rng(Number(params.get('seed'))) : Math.random;
const scene = {
  tagger: { x: 0, y: 0, vx: 0, vy: 0 }, runner: { x: 0, y: 0, vx: 0, vy: 0 },
  beam: new Float32Array((BEAM + 1) * 3), view: { rays: new Float64Array(48), los: false, wx: 1, wy: 0 },
  danger: 0, tagFlash: 0, time: 0, wallTime: 0, fluid: false, streamlines: true, rays: false,
};
let renderer, world, flow, tracers;

/* ------------------------------------------------------------------ setup */
function openArena() {
  flow?.dispose();
  world = new World({ rotate: !!ARENAS[game.arena].rotate, fluid: !!ARENAS[game.arena].fluid, ...(weights.maze && { maze: weights.maze }) });
  world.setTime(game.frame / FPS);
  flow = new LiveFlow(world, { seed: world.rotate ? null : weights.fluid });
  tracers = new Streamlines(world, coarse ? 1500 : 2800);
  scene.fluid = world.fluid;
  renderer.setWorld(world, tracers);
}

const trained = () => !!weights.policies[policyFor(game.arena, game.level)];

function makeTagger() {
  const net = weights.policies[policyFor(game.arena, game.level)];
  return net ? new NeuralAgent(net) : new StandInTagger(game.level, rand);
}

function makeRunner() {
  const net = weights.policies[`runner_${game.arena}`] ?? weights.policies.runner;
  return net ? new NeuralAgent(net) : new Evader();
}

function deal() {
  world.setTime(game.frame / FPS);
  const r = spawn(world, nav, rand), t = spawn(world, nav, rand, r, SPAWN_STEPS);
  game.runner = makeBody(RUNNER, r.x, r.y);
  game.tagger = makeBody(TAGGER, t.x, t.y);
  game.hunter = makeTagger();
  game.pilot = game.state === 'play' ? null : makeRunner();
  game.started = game.frame;
  game.misses = 0;
  game.close = false;
  game.tagged = 0;
  scene.tagFlash = 0;
  scene.danger = 0;
  const yaw = Math.atan2(r.y - t.y, r.x - t.x);
  renderer.robots[0].reset(yaw);
  renderer.robots[1].reset(yaw);
}

/* ------------------------------------------------------------------- flow */
function show(state) {
  game.state = state;
  document.body.dataset.state = state;
}

function start() {
  show('play');
  deal();
  snap = true;
  stick.id = null;
  document.activeElement?.blur?.();
  store.set('arena', game.arena); store.set('level', game.level);
  paint();
  $('hint').textContent = coarse ? 'Touch and drag anywhere to run' : $('mouse').checked ? 'Run toward the pointer' : 'WASD or arrow keys to run';
  $('hint').classList.remove('gone');
}

function demo() {
  show('demo');
  deal();
  snap = true;
  paint();
  $('hint').textContent = coarse ? 'Tap to play' : 'Space to play';
  $('hint').classList.remove('gone');
}

function menu() {
  show('menu');
  deal();
  snap = true;
  paint();
}

function finish() {
  const t = (game.frame - game.started) / FPS;
  game.tagged = performance.now();
  scene.tagFlash = 1;
  if (game.state !== 'play') return;
  const key = bestKey(), best = Number(store.get(key)) || 0, record = t > best;
  if (record) store.set(key, t.toFixed(2));
  game.score = t;
  $('final').textContent = t.toFixed(2);
  $('time').textContent = t.toFixed(2).padStart(5, '0');
  $('detail').innerHTML = `${record ? '<b>New best.</b> ' : `Best ${best.toFixed(2)} s. `}${game.misses} near ${game.misses === 1 ? 'miss' : 'misses'}.`;
  $('copy').textContent = 'Copy Score';
  show('over');
  paint();
}

/* Scores against the stand-in never count as scores against the trained agent. */
const bestKey = () => `best.${game.arena}.${game.level}${trained() ? '' : '.calibrating'}`;

function paint() {
  const level = LEVELS[game.level], best = store.get(bestKey()), real = trained();
  const scripted = !weights.policies[`runner_${game.arena}`] && !weights.policies.runner;
  $('mode').textContent = game.state === 'demo' ? `Demo: ${level.gen} vs ${scripted ? 'scripted runner' : 'AI runner'}` : `${level.gen} (${level.rank})`;
  $('best').textContent = best ? `${Number(best).toFixed(2)} s` : 'none yet';
  for (const b of document.querySelectorAll('[data-badge]')) {
    b.textContent = real ? 'REAL TRAINED NEURAL WEIGHTS' : 'CALIBRATING';
    b.classList.toggle('trained', real);
    b.title = real ? 'The tagger is run by the trained network.' : `Trained weights are not loaded, so a scripted stand-in drives the tagger. ${weights.problems.join('; ')}`.trim();
  }
  $('misses').textContent = game.misses;
}

function scoreText() {
  return `I survived ${game.score.toFixed(2)}s against the ${trained() ? '' : 'still calibrating '}${LEVELS[game.level].gen} AI Tagger in the ${ARENAS[game.arena].place}. Can you beat it?`;
}

async function copyScore() {
  const text = scoreText();
  let ok = true;
  try { await navigator.clipboard.writeText(text); } catch {
    const t = Object.assign(document.createElement('textarea'), { value: text });
    document.body.append(t); t.select();
    ok = document.execCommand('copy');
    t.remove();
  }
  $('copy').textContent = ok ? 'Copied' : 'Copy failed';
}

/* ------------------------------------------------------------------ input */
const keys = new Set(), mouse = { x: 0, y: 0, seen: false }, stick = { id: null, x: 0, y: 0, dx: 0, dy: 0 };
const DIRS = { KeyW: [0, 1], ArrowUp: [0, 1], KeyS: [0, -1], ArrowDown: [0, -1], KeyA: [-1, 0], ArrowLeft: [-1, 0], KeyD: [1, 0], ArrowRight: [1, 0] };

function command(b) {
  let x = 0, y = 0;
  for (const k of keys) { x += DIRS[k][0]; y += DIRS[k][1]; }
  if (stick.id !== null) { x = stick.dx; y = stick.dy; }
  else if (!x && !y && $('mouse').checked && mouse.seen) {
    const p = renderer.unproject(mouse.x, mouse.y), dx = p.x - b.x, dy = p.y - b.y, d = Math.hypot(dx, dy);
    if (d > 0.25) { const m = Math.min(1, d / 1.2) / d; x = dx * m; y = dy * m; }
  }
  steer(b, x, y);
}

addEventListener('keydown', (e) => {
  if (e.metaKey || e.ctrlKey || e.altKey) return;
  const inMenu = game.state === 'menu';
  if (DIRS[e.code] && !inMenu) { keys.add(e.code); e.preventDefault(); return; }
  if (e.repeat || game.state === 'loading') return;
  if (e.code === 'Space' || (e.code === 'KeyR' && !inMenu)) {
    if (e.code === 'Space' && document.activeElement?.matches('button:focus-visible, .switch input:focus-visible')) return;
    e.preventDefault();
    start();
  } else if (e.code === 'Escape' && !inMenu) menu();
});
addEventListener('keyup', (e) => keys.delete(e.code));
addEventListener('blur', () => keys.clear());

const canvas = $('view');
canvas.addEventListener('pointerdown', (e) => {
  if (game.state === 'demo') { start(); return; }
  if (e.pointerType === 'mouse' || game.state !== 'play' || stick.id !== null) return;
  document.documentElement.classList.add('touch');
  Object.assign(stick, { id: e.pointerId, x: e.clientX, y: e.clientY, dx: 0, dy: 0 });
  canvas.setPointerCapture(e.pointerId);
  $('stick').style.transform = `translate(${e.clientX}px, ${e.clientY}px)`;
});
addEventListener('pointermove', (e) => {
  if (e.pointerType === 'mouse') { mouse.x = e.clientX; mouse.y = e.clientY; mouse.seen = true; return; }
  if (e.pointerId !== stick.id) return;
  const dx = e.clientX - stick.x, dy = e.clientY - stick.y, d = Math.hypot(dx, dy), m = d < 6 ? 0 : Math.min(1, d / 42) / d;
  stick.dx = dx * m; stick.dy = -dy * m;
});
for (const t of ['pointerup', 'pointercancel']) addEventListener(t, (e) => { if (e.pointerId === stick.id) stick.id = null; });
canvas.addEventListener('contextmenu', (e) => e.preventDefault());

let zoom = Number(params.get('zoom')) || 1;
canvas.addEventListener('wheel', (e) => { e.preventDefault(); zoom = clamp(zoom * Math.exp(e.deltaY * 0.001), 0.7, 1.5); }, { passive: false });

/* -------------------------------------------------------------- simulation */
function tick() {
  const { tagger, runner } = game, f = game.frame;
  flow.tick(f / FPS);
  world.setTime(f / FPS);
  if (game.tagged) { tagger.cx = tagger.cy = runner.cx = runner.cy = 0; } else {
    game.hunter.act(world, tagger, runner, flow, f);
    if (game.pilot) game.pilot.act(world, runner, tagger, flow, f); else command(runner);
  }
  stepFrame(world, [tagger, runner], f, flow);
  game.frame++;
  if (game.tagged) return;
  if (world.canTag(tagger, runner)) { finish(); return; }
  const d = Math.hypot(tagger.x - runner.x, tagger.y - runner.y);
  if (d < NEAR && world.lineOfSight(tagger, runner)) game.close = true;
  if (game.close && d > SAFE) {
    game.close = false;
    game.misses++;
    const m = $('misses');
    m.textContent = game.misses;
    m.classList.remove('bump'); void m.offsetWidth; m.classList.add('bump');
  }
}

/* --------------------------------------------------------------- rendering */
const lerp = (a, b, k) => a + (b - a) * k;
function place(out, b, k) { out.x = lerp(b.px, b.x, k); out.y = lerp(b.py, b.y, k); out.vx = b.vx; out.vy = b.vy; }

function sense() {
  const t = scene.tagger, yaw = renderer.robots[0].yaw, { beam, view } = scene;
  for (let i = 0; i <= BEAM; i++) {
    const a = yaw + (i / BEAM - 0.5) * 2 * BEAM_HALF, dx = Math.cos(a), dy = Math.sin(a), d = world.raycast(t.x, t.y, dx, dy, BEAM_LEN);
    beam[i * 3] = t.x + dx * d; beam[i * 3 + 1] = t.y + dy * d; beam[i * 3 + 2] = d;
  }
  if (!scene.rays) return;
  const h = Math.hypot(t.vx, t.vy) > 0.1 ? Math.atan2(t.vy, t.vx) : 0;
  for (let i = 0; i < 24; i++) {
    const dx = Math.cos(h + (i * Math.PI) / 12), dy = Math.sin(h + (i * Math.PI) / 12), d = world.raycast(t.x, t.y, dx, dy, 12);
    view.rays[i * 2] = dx * d; view.rays[i * 2 + 1] = dy * d;
  }
  const v = game.hunter.view;
  view.los = v.los; view.wx = v.wx; view.wy = v.wy;
}

function aim(dt) {
  const t = scene.tagger, r = scene.runner, wide = innerWidth > 720;
  if (game.state === 'menu') {
    renderer.follow(0, -0.6, wide ? 42 : 41, dt, snap, wide ? Math.min(0.36, 300 / innerWidth) : 0, wide ? 0 : 0.42);
  } else {
    const dx = t.x - r.x, dy = t.y - r.y, d = Math.hypot(dx, dy), k = Math.min(0.32, 4 / Math.max(d, 1));
    renderer.follow(r.x + dx * k, r.y + dy * k, clamp(9 + d * 0.8, 14, 21) * zoom, dt, snap);
  }
  snap = false;
}

function overlays() {
  const live = game.state === 'play';
  const pulse = 0.62 + 0.38 * Math.sin(scene.time * (7 + scene.danger * 9));
  $('danger').style.opacity = live || game.state === 'over' ? (scene.danger * pulse).toFixed(3) : 0;
  const a = $('arrow'), p = renderer.project(scene.tagger.x, scene.tagger.y, 0.8), w = innerWidth, h = innerHeight, m = 30;
  const off = (live || game.state === 'demo') && (p.x < 0 || p.y < 0 || p.x > w || p.y > h);
  a.style.visibility = off ? 'visible' : 'hidden';
  if (off) {
    const cx = w / 2, cy = h / 2, dx = p.x - cx, dy = p.y - cy, k = Math.min((cx - m) / Math.abs(dx || 1), (cy - m) / Math.abs(dy || 1));
    a.style.transform = `translate(${cx + dx * k}px, ${cy + dy * k}px) rotate(${Math.atan2(dy, dx)}rad)`;
  }
  const s = $('stick');
  s.style.visibility = live && stick.id !== null ? 'visible' : 'hidden';
  if (stick.id !== null) s.firstElementChild.style.transform = `translate(${stick.dx * 42}px, ${-stick.dy * 42}px)`;
  if (live || game.state === 'demo') {
    const t = game.tagged && game.state === 'demo' ? game.lastTime : (game.frame - game.started) / FPS;
    game.lastTime = t;
    $('time').textContent = t.toFixed(2).padStart(5, '0');
    if (live && t > 4) $('hint').classList.add('gone');
  }
}

let last = 0, owed = 0, snap = true;
const pace = { sum: 0, n: 0 };

function frame(now) {
  requestAnimationFrame(frame);
  const real = Math.min(0.1, Math.max(0, (now - last) / 1000));
  last = now;
  adapt(real);
  // A tag plays out in slow motion for a moment, then the bodies settle.
  const since = game.tagged ? (now - game.tagged) / 1000 : 0;
  const rate = game.tagged ? (since < 0.9 ? 0.3 : 0) : 1;
  owed += real * rate;
  for (let i = 0; owed >= 1 / FPS && i < 6; i++) { owed -= 1 / FPS; tick(); }
  if (owed > 1 / FPS) owed = 0;
  if (rate === 0) flow.tick(world.time);
  if (game.tagged && since > 1.7 && game.state !== 'over') deal();
  if (game.state !== 'play' && game.state !== 'over' && !game.tagged && game.frame - game.started > 60 * FPS) deal();

  const k = game.tagged && rate === 0 ? 1 : owed * FPS;
  place(scene.tagger, game.tagger, k);
  place(scene.runner, game.runner, k);
  scene.time += real;
  scene.wallTime = (game.frame - 1 + k) / FPS;
  scene.tagFlash = Math.max(0, scene.tagFlash - real * 1.3);
  const d = Math.hypot(scene.tagger.x - scene.runner.x, scene.tagger.y - scene.runner.y);
  const near = game.tagged ? 0.5 * scene.tagFlash : clamp((SAFE - d) / (SAFE - TAG_RADIUS), 0, 1) * (world.lineOfSight(scene.tagger, scene.runner) ? 1 : 0.45);
  scene.danger += (near - scene.danger) * (1 - Math.exp(-real * 12));
  scene.streamlines = $('streams').checked;
  scene.rays = $('rays').checked && game.state !== 'menu';

  const flowDt = Math.min(real, 1 / 30);
  if (scene.streamlines) tracers.step(flow, flowDt);
  renderer.resize();
  aim(real);
  sense();
  renderer.draw(scene, scene.streamlines ? flowDt : real, real * rate);
  overlays();
}

/** Trade resolution for frame rate on slow GPUs, and give it back when there is room. */
function adapt(dt) {
  if (dt <= 0 || dt >= 0.1 || document.hidden) return;
  pace.sum += dt;
  if (++pace.n < 45) return;
  const ms = (pace.sum / pace.n) * 1000;
  pace.sum = 0; pace.n = 0;
  pace.ms = ms;
  if (params.has('fixed')) return;
  if (ms > 19.5 && renderer.scale > 0.5) { renderer.scale = Math.max(0.5, renderer.scale * 0.85); pace.held = 12; }
  else if (ms < 17.5 && renderer.scale < 1 && --pace.held < 0) { renderer.scale = Math.min(1, renderer.scale * 1.08); pace.held = 12; }
}

/* -------------------------------------------------------------------- boot */
function cards(box, name, table, current, body, change) {
  for (const [id, item] of Object.entries(table)) {
    const label = document.createElement('label');
    label.className = 'card';
    label.innerHTML = `<input type="radio" name="${name}" value="${id}"${id === current ? ' checked' : ''}>${body(item)}`;
    label.firstChild.addEventListener('change', () => change(id));
    box.append(label);
  }
}

async function boot() {
  let n = 0;
  cards($('arenas'), 'arena', ARENAS, game.arena, (a) => `<b>${++n}. ${a.name}</b><span>${a.note}</span>`, (id) => { game.arena = id; openArena(); deal(); paint(); });
  cards($('levels'), 'level', LEVELS, game.level, (l) => `<b>${l.gen}</b><span>${l.rank}</span>`, (id) => { game.level = id; deal(); paint(); });
  $('how').textContent = coarse ? 'Touch and drag anywhere to run. Stay out of reach.' : 'Run with WASD or the arrow keys. Stay out of reach.';
  $('setup').addEventListener('submit', (e) => { e.preventDefault(); start(); });
  $('watch').addEventListener('click', demo);
  $('again').addEventListener('click', start);
  $('copy').addEventListener('click', copyScore);
  $('to-menu').addEventListener('click', menu);
  $('mouse').checked = store.get('mouse') === '1';
  $('mouse').addEventListener('change', (e) => store.set('mouse', e.target.checked ? '1' : '0'));
  for (const s of document.querySelectorAll('.switch input')) s.addEventListener('change', () => s.blur());
  if (params.has('rays')) $('rays').checked = true;

  const pending = loadWeights(); // downloads while the shaders compile
  renderer = new Renderer(canvas, { lowPower: coarse });
  Object.assign(weights, await pending);
  if (weights.problems.length) console.warn('Weights:', weights.problems.join('; '));
  openArena();
  if (params.has('autoplay')) start(); else if (params.has('demo')) demo(); else menu();
  last = performance.now();
  requestAnimationFrame(frame);
}

window.__tagger = { game, scene, weights, pace, start, demo, menu, scoreText, get renderer() { return renderer; }, get flow() { return flow; }, get world() { return world; } };
boot().catch((e) => { console.error(e); $('fatal').textContent = e.message; $('fatal').hidden = false; });
