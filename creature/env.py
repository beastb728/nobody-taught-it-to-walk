"""Many worlds at once. MuJoCo steps them in C threads; senses and rewards are vectorised numpy."""
import copy
import mujoco
import numpy as np
from mujoco import rollout
from .body import build, BOULDER_R, CELL, DEPTH, GRID, HALF, NQ, NU, NV
from .levels import GOAL, START, Rival

SUB, DT, HIST, EP_LEN = 8, 0.04, 16, 500       # physics substeps, control period (s), memory (steps), episode (steps)
PROP, GOALD, SCAN, EST, PRIV = 30, 3, 49, 9, 19
_g = np.linspace(-.66, .66, 7)
SCAN_XY = np.stack(np.meshgrid(_g, _g), -1).reshape(-1, 2)


def rotmat(q):
    w, x, y, z = q.T
    return np.stack([1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y), 2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x),
                     2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)], -1).reshape(-1, 3, 3)


class Worlds:
    def __init__(self, n, threads=10, boulders=0, seed=0, rival=None):
        self.n, self.rng, self.rival = n, np.random.default_rng(seed), rival
        base = build(boulders)
        self.base, self.boulders = base, boulders
        self.models = [copy.copy(base) for _ in range(n)]
        self.datas = [mujoco.MjData(base) for _ in range(threads)]
        self.scratch = mujoco.MjData(base)
        self.pool = rollout.Rollout(nthread=threads)
        self.nstate = mujoco.mj_stateSize(base, mujoco.mjtState.mjSTATE_FULLPHYSICS)
        self.state = np.zeros((n, self.nstate))
        self.state[:, 1:1 + base.nq] = base.qpos0
        self.qpos = self.state[:, 1:1 + NQ]
        self.qvel = self.state[:, 1 + base.nq:1 + base.nq + NV]
        self.leg_bodies = [[base.body(f"{b}{k}").id for b in ("hip", "knee")] for k in range(4)]
        self.leg_geoms = [[base.geom(f"{b}{k}").id for b in ("up", "lo")] for k in range(4)]
        self.h = np.zeros((n, GRID, GRID), np.float32)
        self.alive = np.ones((n, 4))
        self.strength = np.ones((n, NU))
        self.friction = np.ones(n)
        self.gravity = np.tile([0, 0, -9.81], (n, 1))
        self.target = np.zeros((n, 2))
        self.act = np.zeros((n, NU))
        self.hist = np.zeros((n, HIST, PROP), np.float32)
        self.t = np.zeros(n, int)
        self.dist = np.ones(n)
        self.level, self.scored, self.leg_time = [None] * n, np.zeros(n, bool), np.full(n, -1)
        self.p_damage, self.chaos = 0.0, 0.0       # curriculum knobs, 0..1
        self.results = []                          # (was_flat, lost_leg, success)

    # ---- changing a world ----
    def set_land(self, i, h):
        self.h[i] = h
        self.models[i].hfield_data[:] = np.clip((h.ravel() + DEPTH) / (2 * DEPTH), 0, 1)

    def set_physics(self, i):
        m, b = self.models[i], self.base
        m.opt.gravity[:] = self.gravity[i]
        m.geom_friction[0, 0] = self.friction[i]
        s = self.strength[i] * np.repeat(self.alive[i], 2)
        m.actuator_gainprm[:, 0] = b.actuator_gainprm[:, 0] * s
        m.actuator_biasprm[:, 1] = b.actuator_biasprm[:, 1] * s
        for k in range(4):
            a = self.alive[i, k]
            for bid in self.leg_bodies[k]:
                m.body_mass[bid] = b.body_mass[bid] * max(a, .01)
                m.body_inertia[bid] = b.body_inertia[bid] * max(a, .01)
            for gid in self.leg_geoms[k]:
                m.geom_contype[gid], m.geom_conaffinity[gid] = (2, 1) if a else (0, 0)
        mujoco.mj_setConst(m, self.scratch)

    def ground(self, i, xy):
        ix, iy = np.clip(np.rint((np.asarray(xy) + HALF) / CELL).astype(int), 0, GRID - 1)
        return self.h[i, iy, ix]

    def place(self, i, xy, yaw=0.0):
        self.qpos[i] = 0
        self.qpos[i, :2], self.qpos[i, 2] = xy, self.ground(i, xy) + .33
        self.qpos[i, 3], self.qpos[i, 6] = np.cos(yaw / 2), np.sin(yaw / 2)
        self.qvel[i], self.act[i], self.hist[i], self.t[i] = 0, 0, 0, 0
        self.dist[i] = np.linalg.norm(self.target[i] - xy)

    def reset(self, i):
        r = self.rng
        c = self.chaos * r.random()
        hurt = r.random() < self.p_damage           # the injured mostly practise on flat ground
        self.level[i] = l = self.rival.flat if hurt and r.random() < .6 else self.rival.pick()
        self.set_land(i, l.h)
        self.alive[i] = 1
        self.leg_time[i] = -1
        if hurt:
            self.leg_time[i] = 0 if r.random() < .4 else r.integers(25, 120)
        self.strength[i] = r.uniform(1 - .35 * c, 1 + .1 * c, NU)
        self.friction[i] = r.uniform(1 - .75 * c, 1 + .2 * c)
        g, tilt, a = 9.81 * r.uniform(1 - .5 * c, 1 + .2 * c), r.uniform(0, .2 * c), r.uniform(0, 2 * np.pi)
        self.gravity[i] = g * np.array([np.sin(tilt) * np.cos(a), np.sin(tilt) * np.sin(a), -np.cos(tilt)])
        self.set_physics(i)
        if l is self.rival.flat:
            xy = r.uniform(-3, 3, 2)
            self.target[i] = self.random_target(xy)
        else:
            xy, self.target[i] = START + r.uniform(-.3, .3, 2), GOAL + [0, r.uniform(-1, 1)]
        self.scored[i] = False
        self.place(i, xy, r.uniform(-np.pi, np.pi))

    def random_target(self, xy):
        a, d = self.rng.uniform(0, 2 * np.pi), self.rng.uniform(1.5, 5)
        return np.clip(xy + d * np.array([np.cos(a), np.sin(a)]), -5, 5)

    def rip(self, i, k):
        self.alive[i, k] = 0
        self.set_physics(i)

    # ---- senses ----
    def sense(self, rocks=None):
        R = rotmat(self.qpos[:, 3:7])
        gdir = self.gravity / np.linalg.norm(self.gravity, axis=1, keepdims=True)
        f = R[:, :2, 0] / (np.linalg.norm(R[:, :2, 0], axis=1, keepdims=True) + 1e-6)
        prop = np.concatenate([np.einsum("nij,ni->nj", R, gdir), self.qvel[:, 3:6] * .25,
                               self.qpos[:, 7:15], self.qvel[:, 6:14] * .1, self.act], 1).astype(np.float32)
        self.hist = np.concatenate([self.hist[:, 1:], prop[:, None]], 1)
        d = self.target - self.qpos[:, :2]
        dist = np.linalg.norm(d, axis=1)
        turn = lambda v: np.stack([v[:, 0]*f[:, 0] + v[:, 1]*f[:, 1], v[:, 1]*f[:, 0] - v[:, 0]*f[:, 1]], 1)
        goal = np.concatenate([turn(d / (dist[:, None] + 1e-6)), np.minimum(dist, 2)[:, None] / 2], 1)
        px = self.qpos[:, :1] + SCAN_XY[:, 0]*f[:, :1] - SCAN_XY[:, 1]*f[:, 1:]
        py = self.qpos[:, 1:2] + SCAN_XY[:, 0]*f[:, 1:] + SCAN_XY[:, 1]*f[:, :1]
        ix = np.clip(np.rint((px + HALF) / CELL).astype(int), 0, GRID - 1)
        iy = np.clip(np.rint((py + HALF) / CELL).astype(int), 0, GRID - 1)
        z = self.h[np.arange(self.n)[:, None], iy, ix]
        if rocks is not None:
            for p in rocks:
                z = np.where(np.hypot(px - p[0], py - p[1]) < BOULDER_R, np.maximum(z, p[2] + BOULDER_R), z)
        scan = np.clip(z - self.qpos[:, 2:3] + .28, -.6, .6) * 3
        vel = np.concatenate([turn(self.qvel[:, :2]), self.qvel[:, 2:3]], 1)
        est = np.concatenate([self.alive, vel, self.friction[:, None],
                              np.linalg.norm(self.gravity, axis=1, keepdims=True) / 9.81], 1)
        priv = np.concatenate([est, self.strength, gdir[:, :2] * 3], 1)
        return dict(now=np.concatenate([prop, goal, scan], 1).astype(np.float32),
                    hist=self.hist.reshape(self.n, -1), priv=priv.astype(np.float32))

    # ---- time ----
    def physics(self, action):
        a = np.clip(action, -2, 2)
        self.prev, self.act = self.act, a
        ctrl = np.repeat((a * .5)[:, None], SUB, 1)
        out, _ = self.pool.rollout(self.models, self.datas, self.state, ctrl, nstep=SUB)
        new = out[:, -1]
        bad = ~np.isfinite(new).all(1) | (np.abs(new[:, 1:]) > 200).any(1)
        new[bad] = self.state[bad]
        self.state[:] = new
        self.t += 1
        return bad

    def fallen(self):
        up = rotmat(self.qpos[:, 3:7])[:, 2, 2]
        return up, (up < .2) | (self.qpos[:, 2] < -.35) | (np.abs(self.qpos[:, :2]) > HALF - .15).any(1)

    def step(self, action):
        bad = self.physics(action)
        up, dead = self.fallen()
        dead |= bad
        new = np.linalg.norm(self.target - self.qpos[:, :2], axis=1)
        # a damaged creature earns full marks at a careful pace, so lunging and crashing doesn't pay
        cap = np.where(self.alive.min(1) < 1, .5, 1.2)
        speed = np.clip((self.dist - new) / DT, -cap, cap) * 1.2 / cap
        self.dist = new
        hit = new < .35
        load = np.square(np.clip(40 * (self.act * .5 - self.qpos[:, 7:15]), -14, 14)).mean(1)
        rew = (2 * speed + .2 * up + .1 - .002 * load - .02 * np.square(self.act - self.prev).sum(1)
               - .03 * np.square(self.qvel[:, 3:5]).sum(1) - .1 * np.square(self.qvel[:, 2])) * .2
        rew += 2.0 * hit - 8.0 * dead
        over = self.t >= EP_LEN
        for i in np.flatnonzero(hit & ~dead):
            self.score(i, True)
            flat = self.level[i] is self.rival.flat
            self.target[i] = self.random_target(self.qpos[i, :2]) if flat else np.array([-self.target[i, 0], 0])
            self.dist[i] = np.linalg.norm(self.target[i] - self.qpos[i, :2])
        for i in np.flatnonzero(self.t == self.leg_time):
            self.rip(i, self.rng.integers(4))
        for i in np.flatnonzero(self.rng.random(self.n) < .012 * self.chaos):
            self.qvel[i, :2] += self.rng.uniform(-1, 1, 2)
        done = dead | over
        final = None
        if (over & ~dead).any():                    # time ran out: the critic needs the true last view
            keep = self.hist
            final = self.sense()
            self.hist = keep
        for i in np.flatnonzero(done):
            self.score(i, False)
            self.reset(i)
        return self.sense(), rew.astype(np.float32), dead, over & ~dead, final

    def score(self, i, ok):
        if self.scored[i]:
            return
        self.scored[i] = True
        l = self.level[i]
        lost = self.alive[i].min() == 0
        if l is not self.rival.flat and not lost:
            l.record(ok)
        self.results.append((l is self.rival.flat, lost, ok))
