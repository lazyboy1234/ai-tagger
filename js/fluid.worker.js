import { World } from './physics.js';
import { FluidSolver } from './fluid.js';

let world, solver, spare = null, rebuilt = 0, cost = 0;

onmessage = ({ data }) => {
  if (data.recycle) { spare = data.recycle; return; }
  if (data.init) {
    world = new World({ rotate: data.rotate, fluid: data.fluid, maze: data.maze });
    solver = new FluidSolver(world);
    if (data.seed) solver.seed(data.seed); else solver.t = -4;
    for (let i = 0; i < (data.seed ? 12 : 240); i++) solver.step();
  } else {
    if (world.rotate && Math.abs(data.time - rebuilt) > 0.09) {
      world.setTime(data.time);
      solver.build();
      rebuilt = data.time;
    }
    // Slow devices take one longer step instead of falling behind.
    const t0 = performance.now(), n = cost > 9 ? 1 : data.steps;
    for (let i = 0; i < n; i++) solver.step(data.steps / 60 / n, cost > 9 ? 18 : 32);
    cost += ((performance.now() - t0) / n - cost) * 0.1;
  }
  const field = solver.lowres(spare ?? undefined);
  spare = null;
  postMessage(field, [field.buffer]);
};
