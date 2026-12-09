"""Live world. Runs the physics and the brain, streams both to the browser.   python serve.py  ->  http://127.0.0.1:8420"""
import asyncio, base64, json, os, signal, subprocess, sys, time
from pathlib import Path
import mujoco
import numpy as np
import torch
from aiohttp import web, WSMsgType
from creature.body import GRID, HALF, NQ, NV
from creature.brain import Brain
from creature.env import DT, Worlds
from creature.levels import GENES, GOAL, START, X, Level

ROOT = Path(__file__).parent
RUN, PORT, ROCKS = ROOT / "runs/main", int(os.environ.get("PORT", 8420)), 6
torch.set_num_threads(1)
XX, YY = np.meshgrid(X, X)


def trainer_pid():
    try:
        pid = int((RUN / "train.pid").read_text())
        return pid if b"train.py" in Path(f"/proc/{pid}/cmdline").read_bytes() else None
    except (OSError, ValueError):
        return None


class World:
    def __init__(self):
        self.w = Worlds(3, threads=3, boulders=ROCKS)
        self.n, self.mode, self.clients, self.paused = 1, "free", set(), False
        self.tilt, self.g, self.ice, self.course, self.next_rock = [0, 0], 9.81, False, None, 0
        self.brains, self.names, self.mtime = [Brain() for _ in range(3)], ["newborn"] * 3, 0
        self.arrived, self.falls, self.down = [0] * 3, [0] * 3, [0] * 3
        self.finish, self.clock, self.want = [None] * 3, 0.0, "latest"
        self.choose("latest")
        self.flat()

    # ---- brains ----
    def snapshots(self):
        return sorted(int(p.stem[4:]) for p in RUN.glob("gen_*.pt"))

    def load(self, slot, which):
        p = RUN / ("latest.pt" if which == "latest" else f"gen_{int(which):06d}.pt")
        if not p.exists():
            return None
        c = torch.load(p, weights_only=False)
        self.brains[slot].load_state_dict(c["net"])
        self.names[slot] = c["it"]
        if which == "latest":
            self.mtime = p.stat().st_mtime
        return c

    def choose(self, which):
        self.want = which
        self.load(0, which)

    # ---- building the world ----
    def land(self, h):
        for i in range(3):
            self.w.set_land(i, h)
        self.send(self.land_msg())

    def land_msg(self):
        q = (self.w.h[0] * 1000).astype("<i2")
        return dict(land=base64.b64encode(q.tobytes()).decode(), grid=GRID, half=HALF)

    def physics(self):
        tx, ty = self.tilt
        d = np.array([np.tan(tx), np.tan(ty), -1.0])
        for i in range(3):
            self.w.gravity[i] = self.g * d / np.linalg.norm(d)
            self.w.friction[i] = .12 if self.ice else 1.0
            self.w.set_physics(i)

    def spawn(self, i, xy):
        self.w.place(i, np.asarray(xy, float), 0.0)
        self.down[i] = 0

    def heal(self):
        self.w.alive[:] = 1
        self.physics()

    def flat(self):
        self.mode, self.n, self.course = "free", 1, None
        self.heal()
        self.park_rocks()
        self.land(np.zeros((GRID, GRID), np.float32))
        for i in range(3):
            self.w.target[i] = (2.5, 1)
            self.spawn(i, (0, 0))
        self.arrived, self.falls = [0] * 3, [0] * 3

    def rival_course(self):
        p = RUN / "latest.pt"
        pool = torch.load(p, weights_only=False)["rival"]["levels"] if p.exists() else []
        good = [l for l in pool if l[3] >= 3 and .2 < l[2] < .85] or pool
        good = sorted(good, key=lambda l: -sum(l[0]))[:12]
        g, seed, prob, n = good[np.random.randint(len(good))] if good else ([.2] * 5, 1, .5, 0)
        self.course = dict(genes=dict(zip(GENES, g)), p=prob, tries=n)
        return Level(np.array(g), seed).h

    def start_course(self, race):
        self.heal()
        self.park_rocks()
        h = self.rival_course()
        self.mode, self.n = ("race", 3) if race else ("course", 1)
        self.land(h)
        if race:
            s = self.snapshots()
            latest = self.load(2, "latest")
            early = [g for g in s if g <= 50] or s[:1]
            mid = [g for g in s if 50 < g <= max(100, (latest["it"] if latest else 0) // 3)] or early
            if early:
                self.load(0, early[-1]); self.load(1, mid[-1])
        for i in range(3):
            lane = (i - 1) * .9 if race else 0
            self.w.target[i] = GOAL + [0, lane]
            self.spawn(i, START + [0, lane])
        self.arrived, self.falls, self.finish, self.clock = [0] * 3, [0] * 3, [None] * 3, 0.0

    # ---- rocks ----
    def rock(self, k):
        w, b = self.w, self.w.base
        return w.state[:, 1 + NQ + 7*k:1 + NQ + 7*k + 7], w.state[:, 1 + b.nq + NV + 6*k:1 + b.nq + NV + 6*k + 6]

    def rock_on(self, k, on):
        for m in self.w.models:
            g, b = m.geom(f"rock{k}").id, m.body(f"rock{k}").id
            m.geom_contype[g] = m.geom_conaffinity[g] = 3 if on else 0
            m.body_gravcomp[b] = 0 if on else 1

    def park_rocks(self):
        for k in range(ROCKS):
            self.rock_on(k, False)
            q, v = self.rock(k)
            q[:], v[:] = [k, 0, -20, 1, 0, 0, 0], 0

    def throw(self, pos, vel):
        k = self.next_rock
        self.next_rock = (k + 1) % ROCKS
        self.rock_on(k, True)
        q, v = self.rock(k)
        q[:], v[:] = [*pos, 1, 0, 0, 0], [*vel, 0, 0, 0]

    # ---- orders from the browser ----
    def order(self, m):
        op, w = m.get("op"), self.w
        at = np.clip([float(m.get("x", 0)), float(m.get("y", 0))], -5.5, 5.5)
        if op == "target" and self.mode != "race":
            w.target[0] = at
        elif op in ("wall", "pit"):
            h = w.h[0].copy()
            if op == "wall":
                d = at - w.qpos[0, :2]
                d = d / (np.linalg.norm(d) + 1e-6)                 # across its path
                a = np.abs((XX - at[0]) * d[0] + (YY - at[1]) * d[1]) < .16
                mask = a & (np.abs((YY - at[1]) * d[0] - (XX - at[0]) * d[1]) < .7)
                for i in range(self.n):
                    mask &= np.hypot(XX - w.qpos[i, 0], YY - w.qpos[i, 1]) > .5
                h[mask] = .6
            else:
                h[np.hypot(XX - at[0], YY - at[1]) < .42] = -.9
            self.land(h)
        elif op == "boulder":
            self.throw((*at, w.ground(0, at) + 2.2), (0, 0, 0))
        elif op == "shove":
            for i in range(self.n):
                d = w.qpos[i, :2] - at
                w.qvel[i, :2] += 2.4 * d / (np.linalg.norm(d) + 1e-6)
                w.qvel[i, 2] += .6
        elif op == "leg":
            k = int(m["k"]) % 4
            w.alive[:, k] = 0 if w.alive[0, k] else 1
            self.physics()
        elif op == "heal": self.heal()
        elif op == "tilt":
            self.tilt = np.clip([float(m["x"]), float(m["y"])], -.35, .35).tolist(); self.physics()
        elif op == "gravity": self.g = float(np.clip(float(m["v"]), 1.5, 20)); self.physics()
        elif op == "ice": self.ice = bool(m["on"]); self.physics()
        elif op == "flat": self.choose(self.want); self.flat()
        elif op == "course": self.choose(self.want); self.start_course(False)
        elif op == "race": self.start_course(True)
        elif op == "brain" and self.mode != "race":
            self.choose("latest" if m["v"] == "latest" else int(m["v"]))
        elif op == "pause": self.paused = bool(m["on"])
        elif op == "train":
            pid = trainer_pid()
            if m["on"] and not pid:
                subprocess.Popen([sys.executable, "train.py", "--threads", "8"], cwd=ROOT, start_new_session=True,
                                 stdout=open(ROOT / "runs/train.log", "a"), stderr=subprocess.STDOUT)
            elif not m["on"] and pid:
                os.kill(pid, signal.SIGTERM)

    # ---- time ----
    def tick(self):
        w = self.w
        on = [k for k in range(ROCKS) if self.rock(k)[0][0, 2] > -5]
        for k in range(ROCKS):
            q, v = self.rock(k)
            if k not in on or q[:, 2].min() < -3:
                self.rock_on(k, False)
                q[:], v[:] = [k, 0, -20, 1, 0, 0, 0], 0
        o = w.sense([self.rock(k)[0][0, :3] for k in on])
        act, info = np.zeros((3, 8)), []
        with torch.no_grad():
            for i in range(self.n):
                mu, g, (mem, hid, _) = self.brains[i](torch.from_numpy(o["now"][i:i+1]), torch.from_numpy(o["hist"][i:i+1]))
                if self.finish[i] is None or self.mode != "race":
                    act[i] = mu[0].numpy()
                g = g[0]
                info.append(dict(legs=g[:4].sigmoid().tolist(), vel=g[4:7].tolist(), fric=g[7].item(), grav=g[8].item(),
                                 mem=mem[0, :64].tolist(), hid=hid[0, :64].tolist(), act=mu[0].tolist()))
        w.physics(act)
        self.clock += DT
        up, dead = w.fallen()
        for i in range(self.n):
            near = np.linalg.norm(w.target[i] - w.qpos[i, :2]) < .35
            self.down[i] = self.down[i] + 1 if dead[i] else 0
            if self.down[i] > 25:
                self.falls[i] += 1
                self.spawn(i, self.safe_spot() if self.mode == "free" else (START if self.mode == "course" else START + [0, (i-1)*.9]))
            elif near and self.mode == "race":
                self.finish[i] = self.finish[i] or round(self.clock, 1)
            elif near:
                self.arrived[i] += 1
                w.target[i] = self.safe_spot() if self.mode == "free" else [-np.sign(w.target[i, 0]) * 4.8, 0]
        r = lambda a, d=3: [round(float(x), d) for x in a]
        return dict(c=[dict(q=r(w.qpos[i], 4), alive=r(w.alive[i], 0), target=r(w.target[i]), gen=self.names[i],
                            arrived=self.arrived[i], falls=self.falls[i], finish=self.finish[i] if self.mode == "race" else None,
                            down=bool(dead[i]),
                            speed=round(float(np.linalg.norm(w.qvel[i, :2])), 2)) for i in range(self.n)],
                    mind={k: r(v, 2) if isinstance(v, list) else round(v, 2) for k, v in info[-1].items()},
                    rocks=[r(self.rock(k)[0][0]) for k in on] if self.mode != "race" else [], mode=self.mode, clock=round(self.clock, 1),
                    tilt=self.tilt, g=self.g, ice=self.ice, course=self.course)

    def safe_spot(self):
        for _ in range(50):
            p = self.w.rng.uniform(-4.5, 4.5, 2)
            near = self.w.h[0][np.hypot(XX - p[0], YY - p[1]) < .6]
            if np.abs(near).max() < .25 and np.linalg.norm(p - self.w.qpos[0, :2]) > 1.5:
                return p
        return np.zeros(2)

    def send(self, msg):
        s = json.dumps(msg)
        for q in self.clients:
            if q.qsize() < 20:
                q.put_nowait(s)

    async def loop(self):
        nxt, last = time.perf_counter(), 0
        while True:
            if self.clients and not self.paused:
                try:
                    self.send(self.tick())
                except Exception as e:                       # a bad order must not kill the world
                    print("tick failed:", repr(e), flush=True); self.flat()
            if time.time() - last > 4:
                last = time.time()
                p = RUN / "latest.pt"
                if self.want == "latest" and self.mode != "race" and p.exists() and p.stat().st_mtime != self.mtime:
                    self.load(0, "latest")
                self.send(dict(snaps=self.snapshots(), training=bool(trainer_pid())))
            nxt = max(nxt + DT, time.perf_counter() - DT)
            await asyncio.sleep(max(0, nxt - time.perf_counter()))


async def socket(req):
    if req.headers.get("Origin", "").split("//")[-1] != req.host:
        raise web.HTTPForbidden()
    world, ws, q = req.app["world"], web.WebSocketResponse(), asyncio.Queue()
    await ws.prepare(req)
    await ws.send_str(json.dumps(world.land_msg()))
    await ws.send_str(json.dumps(dict(snaps=world.snapshots(), training=bool(trainer_pid()))))
    world.clients.add(q)

    async def pump():
        while True:
            await ws.send_str(await q.get())
    task = asyncio.create_task(pump())
    try:
        async for m in ws:
            if m.type == WSMsgType.TEXT:
                try:
                    world.order(json.loads(m.data))
                except Exception as e:
                    print("bad order:", m.data[:100], repr(e), flush=True)
    finally:
        task.cancel(); world.clients.discard(q)
    return ws


async def metrics(req):
    f = RUN / "metrics.jsonl"
    rows = [json.loads(l) for l in f.read_text().splitlines() if l.endswith("}")] if f.exists() else []
    if len(rows) > 240:
        rows = [rows[i] for i in np.linspace(0, len(rows) - 1, 240).astype(int)]
    return web.json_response(rows)


async def start(app):
    app["world"] = World()
    app["task"] = asyncio.create_task(app["world"].loop())

if __name__ == "__main__":
    app = web.Application()
    app.on_startup.append(start)
    app.router.add_get("/ws", socket)
    app.router.add_get("/metrics", metrics)
    app.router.add_get("/", lambda r: web.FileResponse(ROOT / "web/index.html"))
    app.router.add_static("/", ROOT / "web")
    print(f"open http://127.0.0.1:{PORT}")
    web.run_app(app, host="127.0.0.1", port=PORT, print=None)
