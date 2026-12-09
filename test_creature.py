"""Scores a saved brain with no exploration noise.   python test_creature.py [path.pt]"""
import sys
import numpy as np
import torch
from creature.brain import Brain
from creature.env import Worlds
from creature.levels import Rival

c = torch.load(sys.argv[1] if len(sys.argv) > 1 else "runs/main/latest.pt", weights_only=False)
net = Brain(); net.load_state_dict(c["net"]); torch.set_num_threads(2)
N = 128


def trial(name, leg_at=None, courses=False):
    rival = Rival(); rival.load(c["rival"])
    if not courses:
        rival.pick = lambda: rival.flat
    w = Worlds(N, 4, rival=rival, seed=7)
    for i in range(N): w.reset(i)
    o, first, when = w.sense(), np.zeros(N), np.full(N, -1)       # 1 reached a target, 2 fell, 0 neither
    hits, noticed, lost = np.zeros(N), np.full(N, -1), np.full(N, -1)
    live = np.ones(N, bool)
    for t in range(499):
        if t == leg_at:
            for i in range(N):
                lost[i] = i % 4; w.rip(i, lost[i])
            o = w.sense()
        with torch.no_grad():
            mu, g, _ = net(torch.from_numpy(o["now"]), torch.from_numpy(o["hist"]))
        if leg_at is not None and t >= leg_at:
            p = g[:, :4].sigmoid().numpy()[np.arange(N), lost]
            noticed = np.where((noticed < 0) & (p < .5) & live, t - leg_at, noticed)
        old = w.target.copy()
        o, r, dead, cut, _ = w.step(mu.numpy().astype(np.float64))
        got = (np.abs(w.target - old).sum(1) > 1e-9) & ~dead & live
        if leg_at is None or t > leg_at: hits += got
        live &= ~dead
    s = f"{name:34s} reached a target {np.mean(hits > 0):4.0%}   targets in 20 s {hits.mean():.1f}   fell {np.mean(~live):4.0%}"
    if leg_at is not None: s += f"   noticed in {np.median(noticed[noticed >= 0]) * .04:.2f} s"
    print(s, flush=True)


print("generation", c["it"])
trial("flat, four legs")
trial("rival's courses, four legs", courses=True)
trial("flat, leg gone from the start", leg_at=0)
trial("flat, leg ripped off mid-walk", leg_at=60)
