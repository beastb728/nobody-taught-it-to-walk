"""The rival: evolves obstacle courses that sit at the edge of what the creature can do."""
import numpy as np
from .body import GRID, HALF

GENES = ["rough", "stairs", "gaps", "blocks", "waves"]
X = np.linspace(-HALF, HALF, GRID)
START, GOAL = np.array([-4.8, 0.0]), np.array([4.8, 0.0])


def make_level(genes, seed):
    """Heights [y, x] in metres. Flat pads at both ends, obstacles in five slots between them."""
    rng = np.random.default_rng(seed)
    rough, stairs, gaps, blocks, waves = genes
    xx, yy = np.meshgrid(X, X)
    h = rng.uniform(-1, 1, (GRID, GRID)) * 0.07 * rough
    h += 0.14 * waves * np.sin(xx * rng.uniform(1.5, 3) + rng.uniform(0, 6)) * np.cos(yy * rng.uniform(.5, 2))
    h *= np.clip((4.2 - np.abs(xx)) / 0.5, 0, 1)
    kinds = [k for k, g in (("stairs", stairs), ("gaps", gaps), ("blocks", blocks)) if g > 0.05]
    for c in (-3.2, -1.6, 0.0, 1.6, 3.2):
        if not kinds:
            break
        kind, d = rng.choice(kinds), np.abs(xx - c)
        if kind == "stairs":
            h += 0.2 * stairs * ((d < .65).astype(float) + (d < .3))
        elif kind == "gaps":
            h[d < max(0.06, 0.3 * gaps)] = -0.9
        else:
            for _ in range(3):
                by, s = rng.uniform(-2, 2), rng.uniform(.12, .15 + .35 * blocks)
                h[(d < .2) & (np.abs(yy - by) < s)] = 0.6
    return h.astype(np.float32)


class Level:
    def __init__(self, genes, seed):
        self.genes, self.seed = np.clip(genes, 0, 1), int(seed)
        self.h = make_level(self.genes, self.seed)
        self.p, self.n = 0.5, 0                       # running success rate, number of attempts

    def record(self, ok):
        self.n += 1
        self.p += (float(ok) - self.p) / min(self.n + 1, 12)


class Rival:
    """Keeps a pool of courses. Beaten or hopeless ones die; the nearly-beaten ones have mutant children."""

    def __init__(self, size=96, seed=0):
        self.rng = np.random.default_rng(seed)
        self.size, self.beaten, self.hopeless = size, 0, 0
        self.flat = Level(np.zeros(5), 0)
        self.pool = [self.spawn(None) for _ in range(size)]

    def spawn(self, parent):
        g = np.zeros(5) if parent is None else parent.genes.copy()
        for i in self.rng.choice(5, self.rng.integers(1, 3), replace=False):
            g[i] += self.rng.uniform(0, .15) if parent is None else self.rng.normal(.04, .1)
        return Level(g, self.rng.integers(1 << 31))

    def pick(self):
        if self.rng.random() < 0.25:
            return self.flat
        w = np.array([l.p * (1 - l.p) + .03 for l in self.pool])
        return self.pool[self.rng.choice(len(self.pool), p=w / w.sum())]

    def evolve(self):
        for i, l in enumerate(self.pool):
            if l.n >= 8 and (l.p > .85 or l.p < .08):
                won = l.p > .85
                self.beaten += won
                self.hopeless += not won
                near = [q for q in self.pool if q.n >= 4 and .25 < q.p]
                parent = l if won else (near[self.rng.integers(len(near))] if near else None)
                self.pool[i] = self.spawn(parent)

    def difficulty(self):
        return np.mean([l.genes for l in self.pool], 0)

    def state(self):
        return dict(levels=[(l.genes.tolist(), l.seed, l.p, l.n) for l in self.pool],
                    beaten=int(self.beaten), hopeless=int(self.hopeless))

    def load(self, s):
        self.pool = []
        for g, seed, p, n in s["levels"]:
            l = Level(np.array(g), seed)
            l.p, l.n = p, n
            self.pool.append(l)
        self.beaten, self.hopeless = s["beaten"], s["hopeless"]
