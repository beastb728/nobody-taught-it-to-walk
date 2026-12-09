"""Train the creature. Saves as it goes; run again to resume.   python train.py [--hours 8] [--fresh]"""
import argparse, json, os, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from creature.brain import Brain
from creature.env import Worlds
from creature.levels import GENES, Rival

ap = argparse.ArgumentParser()
ap.add_argument("--hours", type=float, default=8)
ap.add_argument("--envs", type=int, default=256)
ap.add_argument("--threads", type=int, default=10)
ap.add_argument("--run", default="runs/main")
ap.add_argument("--fresh", action="store_true", help="start over, ignoring the saved brain")
ap.add_argument("--limp-only", action="store_true", help="practise only walking on flat ground with a missing leg")
A = ap.parse_args()
T, EPOCHS, BATCH, GAMMA, LAM, KL = 32, 4, 2048, .99, .95, .012
run = Path(A.run); run.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(6)
pidfile = run / "train.pid"
if pidfile.exists() and Path(f"/proc/{pidfile.read_text()}/cmdline").exists() \
        and b"train.py" in Path(f"/proc/{pidfile.read_text()}/cmdline").read_bytes():
    raise SystemExit("already training (pid " + pidfile.read_text() + ")")

pidfile.write_text(str(os.getpid()))

rival = Rival(seed=int(time.time()))
w = Worlds(A.envs, A.threads, rival=rival, seed=int(time.time()))
net, lr, it, steps = Brain(), 1e-3, 0, 0
opt = torch.optim.Adam(net.parameters(), lr)
skill = dict(flat=0., course=0., limp=0.)           # running success rates
if A.fresh:
    for f in run.iterdir():
        f.unlink()
if (run / "latest.pt").exists():
    c = torch.load(run / "latest.pt", weights_only=False)
    net.load_state_dict(c["net"]); opt.load_state_dict(c["opt"]); rival.load(c["rival"])
    lr, it, steps, skill, w.p_damage, w.chaos = c["lr"], c["it"], c["steps"], c["skill"], c["p_damage"], c["chaos"]
    print("resumed at generation", it)


def save(name):
    tmp = run / (name + ".tmp")
    torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), rival=rival.state(), lr=lr, it=it, steps=steps,
                    skill=skill, p_damage=w.p_damage, chaos=w.chaos), tmp)
    os.replace(tmp, run / name)


if A.limp_only:
    rival.pick, w.p_damage, w.chaos = lambda: rival.flat, 1., 0.
for i in range(A.envs):
    w.reset(i)
w.t[:] = w.rng.integers(0, 400, A.envs)
o = {k: torch.from_numpy(v) for k, v in w.sense().items()}
t0, tlog = time.time(), time.time()
while time.time() - t0 < A.hours * 3600:
    if it in (0, 10, 25, 50, 100, 200, 350) or it % 500 == 0:
        save(f"gen_{it:06d}.pt")
    buf = {k: [] for k in ("now", "hist", "priv", "a", "lp", "mu", "v", "r", "dead", "cut", "boot")}
    with torch.no_grad():
        for _ in range(T):
            mu, _, _ = net(o["now"], o["hist"])
            d = net.dist(mu); a = d.sample()
            for k in o: buf[k].append(o[k])
            buf["a"].append(a); buf["mu"].append(mu); buf["lp"].append(d.log_prob(a).sum(1))
            buf["v"].append(net.value(o["now"], o["priv"]))
            s, r, dead, cut, final = w.step(a.numpy().astype(np.float64))
            boot = torch.zeros(A.envs)
            if final is not None:
                boot = net.value(torch.from_numpy(final["now"]), torch.from_numpy(final["priv"])) * torch.from_numpy(cut)
            for k, v in (("r", r), ("dead", dead), ("cut", cut)): buf[k].append(torch.from_numpy(v))
            buf["boot"].append(boot)
            o = {k: torch.from_numpy(v) for k, v in s.items()}
        last = net.value(o["now"], o["priv"])
        b = {k: torch.stack(v) for k, v in buf.items()}
        adv, g = torch.zeros_like(b["r"]), 0
        for t in reversed(range(T)):
            go = (~(b["dead"][t] | b["cut"][t])).float()
            nv = last if t == T - 1 else b["v"][t + 1]
            g = b["r"][t] + GAMMA * (nv * go + b["boot"][t]) - b["v"][t] + GAMMA * LAM * go * g
            adv[t] = g
        ret = adv + b["v"]
        f = {k: b[k].flatten(0, 1) for k in ("now", "hist", "priv", "a", "lp", "mu")}
        adv, ret = adv.flatten(), ret.flatten()
        adv = (adv - adv.mean()) / (adv.std() + 1e-6)
        old_std = net.logstd.clamp(-2.5, 0).exp().clone()
    kls, gl = [], []
    for _ in range(EPOCHS):
        for j in torch.randperm(len(adv)).split(BATCH):
            mu, guess, _ = net(f["now"][j], f["hist"][j])
            d = net.dist(mu); ratio = (d.log_prob(f["a"][j]).sum(1) - f["lp"][j]).exp()
            pi = -torch.min(ratio * adv[j], ratio.clamp(.8, 1.2) * adv[j]).mean()
            vl = F.smooth_l1_loss(net.value(f["now"][j], f["priv"][j]), ret[j])
            truth = f["priv"][j]
            legs = F.binary_cross_entropy_with_logits(guess[:, :4], truth[:, :4])
            el = legs + F.mse_loss(guess[:, 4:], truth[:, 4:9])
            loss = pi + vl + .5 * el - .003 * d.entropy().sum(1).mean()
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step()
            with torch.no_grad():
                kl = torch.distributions.kl_divergence(torch.distributions.Normal(f["mu"][j], old_std), d).sum(1).mean().item()
            kls.append(kl); gl.append(legs.item())
            lr = max(lr / 1.3, 5e-5) if kl > 2 * KL else min(lr * 1.1, 1e-3) if kl < KL / 2 else lr
            for p in opt.param_groups: p["lr"] = lr
    it += 1; steps += A.envs * T
    for flat, lost, ok in w.results:
        k = "limp" if lost else "flat" if flat else "course"
        skill[k] += (.02 if lost else .005) * (ok - skill[k])
    w.results.clear(); rival.evolve()
    # once it can walk, the world gets stranger and starts breaking its legs
    if skill["flat"] > .8 and not A.limp_only:
        w.chaos = min(1., w.chaos + .002); w.p_damage = min(.5, w.p_damage + .003)
    if it % 10 == 0:
        row = dict(gen=it, steps=steps, reward=round(b["r"].mean().item() / .04, 3), **{k: round(v, 3) for k, v in skill.items()},
                   chaos=round(w.chaos, 3), damage=round(w.p_damage, 3), beaten=int(rival.beaten), hopeless=int(rival.hopeless),
                   genes=dict(zip(GENES, rival.difficulty().round(3).tolist())), kl=round(float(np.mean(kls)), 4),
                   leg_loss=round(float(np.mean(gl)), 4), std=round(old_std.mean().item(), 3),
                   sps=int(10 * A.envs * T / (time.time() - tlog)), time=time.time())
        tlog = time.time()
        with open(run / "metrics.jsonl", "a") as fh: fh.write(json.dumps(row) + "\n")
        print(row, flush=True); save("latest.pt")
save("latest.pt")
pidfile.unlink(missing_ok=True)
