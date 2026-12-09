<div align="center">

# Nobody taught it to walk.<br>Now try to stop it.

**A four-legged jelly blob learns to walk from nothing on a laptop CPU.<br>
Then you rip off a leg, and it works out a limp in a fraction of a second.**

![The creature limping on three legs, its torn-off leg lying behind it](docs/limping.jpg)

</div>

It starts out knowing nothing. No walking animation, no hand-written gait, no physics formulas: just eight motors, a
sense of balance, and a reward for getting closer to a pink beacon. A few minutes of trial and error later it's walking.
A few hours later it's crossing rough ground, climbing stairs, and limping on three legs while you drop boulders on it,
tilt the floor, and turn the ground to ice.

Everything runs locally: physics in [MuJoCo](https://mujoco.org), learning in PyTorch, and a live 3D world in your
browser with [Three.js](https://threejs.org). No GPU needed.

## Play god

| | |
|---|---|
| ![Three generations racing across the same course](docs/race.jpg) | ![The creature weaving between blocks on an evolved course](docs/course.jpg) |
| **Generation race.** A newborn-ish brain, a middle one and the newest run the same course side by side. | **The rival's courses.** A second process breeds obstacle courses just past what the creature can do. |

In the live world you can:

- **Rip off any leg** (keys `1`–`4`, or click it in the body diagram), then put it back.
- **Drop walls, dig pits, throw boulders, shove it** by clicking the ground.
- **Bend physics:** tilt the floor, change gravity from moon-light to crushing, turn the ground to ice.
- **Move the target** anywhere with a click, and watch it turn and chase.
- **Read its mind:** see which legs it *believes* work, its guess at grip and gravity, and its neurons firing.
- **Watch it grow up:** a time-lapse that replays saved brains from newborn to now.

The creature never sees a boulder in training and never practised on a tilted floor at this angle. What it learned was
to adapt, so most of what you throw at it is new to it.

## Quick start

```bash
git clone https://github.com/beastb728/nobody-taught-it-to-walk
cd nobody-taught-it-to-walk
python3 -m venv .venv
.venv/bin/pip install torch mujoco aiohttp numpy
```

Train a creature, then open the world (the page picks up the newest brain while training runs, so you can do both):

```bash
.venv/bin/python train.py --hours 3
```

```bash
./run.sh
```

Then open <http://127.0.0.1:8420>. Training saves every few seconds and resumes where it left off.

| Command | What it does |
|---|---|
| `python train.py --hours 8` | Train, or keep training the saved brain |
| `python train.py --fresh` | Wipe the saved brain and start from a newborn |
| `python train.py --limp-only` | Practise walking on three legs only (see below) |
| `python test_creature.py` | Score the newest brain on 128 trials per test, no exploration noise |
| `./run.sh` | The live world on port 8420 (`PORT=9000 ./run.sh` to change it) |

## What to expect on a laptop

Measured on an Intel i5-12450H (8 cores, no GPU), about 9,000 creature-steps a second while learning:

| After | It can |
|---|---|
| ~2 minutes | Walk to a target on flat ground |
| ~5 minutes | Handle mild courses, shoves, odd gravity and low grip |
| ~1 hour, with limp practice | Keep walking after losing any leg |
| ~9 hours (255 million steps) | Everything below |

Scores for the brain at generation 31,179, from `test_creature.py`:

| Test | Reaches a target | Falls over | Notices the lost leg in |
|---|---|---|---|
| Flat ground, four legs | 100% | 0% | |
| The rival's courses, four legs | 67% | 5% | |
| A leg missing from the start | 100% | 2% | 0.36 s |
| A leg ripped off mid-walk | 97% | 4% | 0.20 s |

## How it works

```
                       ┌──────────────────── the last 0.64 s of its own movement
                       ▼
              ┌─────────────────┐   "back-left leg gone, grip 0.4, 0.9 g, moving 0.6 m/s"
              │     memory      │──────────────────────┐
              └─────────────────┘                      ▼
 balance, joints,                              ┌──────────────┐
 the goal, and the  ─────────────────────────▶ │    actor     │──▶ 8 motor targets, 25 times a second
 ground around it                              └──────────────┘
```

**The body.** A soft-looking ellipsoid with four stubby two-jointed legs and eight position-controlled motors. The physics
body is rigid; the jelly wobble is drawn on top.

**What it senses.** Its tilt, spin, joint angles and speeds, the direction and distance of the target, and a 7×7 grid of
ground heights around it. No camera: numbers are thousands of times cheaper to learn from than pixels.

**The memory that diagnoses itself.** A small network reads the last 16 steps of its movement and guesses what's wrong:
which legs work, how fast it's really moving, the grip, the gravity. During training the simulator knows the true answers,
so those guesses are learned by plain supervised learning. The actor then acts on the guesses, which is why it can switch
to a limp without any retraining. This is close to *Rapid Motor Adaptation* (Kumar et al., 2021), with the memory and
the actor trained together instead of in two phases.

**The critic gets to cheat.** The value network, used only during training, sees the true damage, motor strengths and
floor tilt. That makes learning faster and costs nothing at run time.

**The rival.** An evolutionary search, not a neural network. It keeps a pool of 96 courses built from five genes
(roughness, stairs, gaps, blocks, waves). Courses the creature beats over 85% of the time are retired and replaced by
harder mutants; ones it almost never beats are scrapped. It favours courses it wins about half the time, where there is the
most to learn. A quarter of the time it serves flat ground so basics are never forgotten.

**Many worlds at once.** 256 copies of the world step together through MuJoCo's multithreaded C rollout. Each has its own
terrain, gravity, grip, motor strengths and damage. All senses and rewards are vectorised NumPy, so Python is never the
bottleneck. PPO with an adaptive learning rate does the learning.

**Curriculum.** Once it reaches flat targets 80% of the time, the world gets stranger: random shoves, gravity from 0.5 to
1.2 g, floors tilted up to 11°, grip down to ice, weaker motors, and legs ripped off mid-episode.

## The bug that taught it to crash

The first long run learned to walk beautifully and stalled at limping: **3%** success on three legs after 16 million
steps. It knew perfectly well a leg was gone (it noticed within 0.6 s). It just didn't care.

The reward paid about 0.4 per step for moving toward the target and charged 2 for falling over. So a fall cost the same
as five steps of running, and the best a three-legged creature could do was **lunge at full speed and crash**. More
training would only have made it better at crashing.

The fix: an injured creature earns full marks at a careful 0.5 m/s, so lunging stops paying, and a fall now costs 8. After
eight minutes of practice it reached a target 27% of the time on three legs; after 40 minutes, 99%.

Mixed training then slowly wore the skill down again, because the injured creatures were being handed the hardest worlds
too. Sending them mostly to flat ground with milder conditions fixed it. That's what `--limp-only` is for: if you train
from scratch and limping stalls, give it 30–60 minutes of that, then carry on normally.

## Project layout

```
creature/
  body.py        the MuJoCo body, generated as XML
  env.py         256 worlds in parallel: senses, rewards, damage and chaos
  brain.py       memory, actor and critic
  levels.py      course generator and the evolving rival
train.py         PPO training loop; saves to runs/main/
test_creature.py deterministic scoring
serve.py         the live world: physics, brain, WebSocket stream
web/             the browser front end (Three.js bundled, works offline)
```

Saved brains go to `runs/main/`: `latest.pt`, snapshots like `gen_000500.pt` for the race and time-lapse, and
`metrics.jsonl` for the learning curves.

## Limits

- **Gaps.** It never learned to cross them, and the rival gave up on them. A pit is your best weapon.
- **Short sight.** It only senses ground within about 0.7 m, so a long wall or a dead end can trap it.
- **One missing leg at most.** It never trained with two gone; expect a sad crawl.
- **Training slows the laptop.** The viewer still runs smoothly beside it; stop training from the page.

## Ideas for next

- Gap-jumping practice, the same way limping was taught.
- A longer-range height scan so it can plan around walls.
- Training with two legs missing.
- Different bodies: six legs, a snake, a hopper.

## Credits

Built on [MuJoCo](https://github.com/google-deepmind/mujoco), [PyTorch](https://pytorch.org),
[aiohttp](https://docs.aiohttp.org) and [Three.js](https://threejs.org) (MIT, bundled in `web/vendor/`).
