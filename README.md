# Hotel Delivery Robot with an Active Two-Axis Tray

NYU course project (Reinforcement Learning and Optimal Control for Autonomous
Systems I), Project 5.

**Research question.** Along a known route, can a delivery robot jointly control
its speed and two tray angles (pitch and roll) to shorten delivery time while
keeping a freestanding cup upright and avoiding collisions?

The payload is a tall cup of about 330 mL standing freely on a tilting tray. The
robot knows where corridors, doorways and intersections are, but it can detect a
pedestrian only after the person becomes visible. A separate path follower
handles steering; the policy chooses the target speed and the two tray angles.
Whether the policy learns to slow down before occluded doorways is a hypothesis
we test, so no doorway speed limit is imposed on it.

Methods: reference controllers (preset speed profile with a fixed or
gravity-feedforward tray) and SAC as the learning method. MPC and a second
learning algorithm (PPO) are extensions if time permits.

## Status

| Part | State |
| --- | --- |
| Simulator v0 | Servo and chassis-tilt models, prescribed route generator, liquid-slosh payload, tray-only Gymnasium env (`sim/core.py`, `sim/tray_env.py`). Kept for reference; superseded by v1. |
| Simulator v1 (current) | Closed-loop speed: policy target speed -> speed loop with acceleration limits and drive lag -> position along the route -> doorway distance, pedestrian visibility, collision and arrival. Corridor with one turn and one doorway (blind or open), a pedestrian who may step out, a shared emergency-brake rule, door-threshold bumps, and a rigid-body rocking model of a freestanding tall cup with a tip-over event (`sim/delivery.py`, `sim/cup.py`, `sim/delivery_env.py`). SAC training and held-out evaluation for groups A/B/C (`rl/train_delivery.py`, `rl/evaluate_delivery.py`). |
| Hardware (planned) | IMU, battery and wireless module fixed inside the cup and a second IMU on the tray; two-axis 3D-printed gimbal. Chassis and servo models (candidates: Waveshare UGV02, DS3218) and purchase status to be confirmed by the hardware lead. |

**Payload criterion: cup tip-over.** Each episode records a tip label (0/1), the
time of the first confirmed tip, collisions and the delivery time. A tray tilted
on purpose with the cup still upright counts as not tipped. On hardware, tipping
is judged from the angle between the cup axis and the tray normal and its
duration, calibrated on labeled real tip-overs and bump-recovery recordings. If
the simulator only implements a quasi-static criterion, those results are
reported as "risk threshold exceeded".

## Key idea

During acceleration the effective gravity on the payload is `g - a`. Tilting the
tray to

```
pitch = atan(a_x / g),   roll = atan(a_y / g)
```

keeps the cup aligned with it, so the robot can brake and turn harder before the
cup is at risk. This formula says nothing about *how fast* to drive; the learned
policy chooses speed and tray angles together.

## Repository layout

```
sim/              Simulation (numpy core + Gymnasium envs)
  delivery.py       v1 core: corridor layout, pedestrian, speed loop, emergency brake, bumps, tray, cup
  cup.py            v1 freestanding cup: rocking about the base edge, tip-over event
  delivery_env.py   v1 Gymnasium env (groups B and C), observations, reward, episode outcome
  dynamics.py       Servo model (shared) and v0 liquid-slosh model
  routes.py, core.py, tray_env.py   v0 prescribed-route, tray-only simulator
control/
  reference.py      v1 group A: preset speed profile (tray driven by the feedforward inner loop)
  baselines.py      v0 tray controllers
rl/
  train_delivery.py     v1: train SAC for group B or C, keep the best model on validation seeds
  evaluate_delivery.py  v1: all groups on the same held-out test cases, rates with 95% intervals,
                        approach-speed figure (blind vs open doorway, no pedestrian)
  train.py, evaluate.py v0
docs/             Preliminary report source
firmware/         ESP32 code for the tray (to be added)
experiments/      Real-robot trial protocol and data log template
tests/            Unit tests (stdlib unittest; env tests skip if gymnasium is missing)
```

### Simulator v1 in one paragraph

Route: straight corridor (4-8 m), a 90-degree turn (radius 0.5-0.9 m), straight corridor (3-6 m) to
the room door, 0-2 threshold strips. One doorway on a straight part, blind or open with equal
probability. With probability 0.5 a pedestrian starts walking out of it when the robot is 1.5-4 m
away (0.8-1.4 m/s, 30% stop in the corridor for 0.5-2 s). Pedestrian timing is identical for blind
and open doorways; only visibility differs (blind: visible once in the corridor). Shared robot rules:
speed loop (+1.5 / -2.0 m/s^2, drive lag 80-160 ms), 1.2 m/s top speed, docking cap at the goal, and
an emergency brake (4 m/s^2) when a visible pedestrian is in or entering the lane within stopping
distance. The tray (+-15 deg, servo delay/lag/rate limit) runs a 200 Hz gravity feedforward inner
loop; group C adds a learned correction (+-30% of the range). The cup (base radius 23-29 mm, centre of
mass 75-95 mm high) rocks about its base edge once |p_t| / p_n > r / h and is counted as tipped when
its centre of mass passes over the edge. Physics 200 Hz, policy 25 Hz, domain randomization on cup,
servo, drive and suspension parameters. Seeds: training `seed*1000+i`, validation 20000+, test 10000+.

## Setup

Python 3.11 or 3.12 is recommended (PyTorch wheels lag behind the newest Python).

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e .
```

Or with plain pip: `python -m venv .venv && source .venv/bin/activate && pip install -e .`

## Quick start

```bash
python -m unittest discover -s tests -t . -v                        # model and env checks
python -m rl.train_delivery --group B --timesteps 300000            # learned speed + feedforward tray
python -m rl.train_delivery --group C --timesteps 300000            # learned speed + learned tray correction
python -m rl.evaluate_delivery --model runs/<group B run> --model runs/<group C run>
```

`rl.evaluate_delivery` always includes group A (preset cruise speeds 0.6 / 0.9 / 1.2 m/s, with the
feedforward tray, and with a fixed tray for experiment 1). On a 10-core laptop 300k SAC steps take
about 10-15 minutes.

## Reproducing the second preliminary report (Table I, Fig. 1)

Run from the repository root on this branch. SAC uses two hidden layers of 256 units
(`rl/train_delivery.py`); evaluation uses 500 held-out test cases (seeds 10000+) and 100
no-pedestrian approach layouts, each with a blind and an open doorway.

```bash
for s in 0 1 2; do
  python -m rl.train_delivery --group B --seed $s --timesteps 300000 --n-envs 8 --name groupB_s$s
  python -m rl.train_delivery --group C --seed $s --timesteps 300000 --n-envs 8 --name groupC_s$s
done
python -m rl.evaluate_delivery --n-test 500 \
  --model runs/groupB_s0 --model runs/groupB_s1 --model runs/groupB_s2 \
  --model runs/groupC_s0 --model runs/groupC_s1 --model runs/groupC_s2
python -m rl.aggregate_seeds results/summary_<time>.csv results/episodes_<time>.csv results/results_3seeds.md  # Table I
python -m rl.plot_approach_seeds                                                                              # Fig. 1
```

## Reproducing the final report (Tables II–IV, Figs. 2–3)

In addition to the commands above (300k-step runs):

```bash
for g in B C; do for s in 0 1 2; do
  python -m rl.train_delivery --group $g --seed $s --timesteps 900000 --n-envs 8 --name group${g}_900k_s$s
done; done
python -m rl.evaluate_delivery --n-test 500 --cruise 1.2 \
  --model runs/groupB_900k_s0 --model runs/groupB_900k_s1 --model runs/groupB_900k_s2 \
  --model runs/groupC_900k_s0 --model runs/groupC_900k_s1 --model runs/groupC_900k_s2   # Table I, 900k rows
python -m rl.plot_approach_seeds _900k                                                   # approach-speed figure
python -m rl.robustness --model runs/groupB_s0 ... --out results/robustness.csv          # Table II (seeds 70000+)
python -m rl.robustness --tray-ablation --out results/tray_ablation.csv                  # feedforward without preview
python -m rl.brake_rule --out results/brake_rule.csv                                    # Table III, two brake rules
python -m rl.plot_training                                                               # Fig. 3, validation curves
```

`rl/robustness.py` tests conditions never used in training: faster and later pedestrians, a low-friction
floor and a slippery patch before the doorway (`DeliveryParams.floor_mu`, `wet_patch`), and the IMU-only
feedforward used by the firmware (`ff_preview=False`). `DeliveryParams.brake_in_zone=False` gives the
alternative emergency-brake rule discussed in Section V-C. All options default to the training setup.

## Planned experiments

1. **Tray control at a preset speed:** fixed vs. feedforward tray under the same
   braking, turning and bump conditions; tip-over counts.
2. **Core simulation, one corridor with one blind doorway:**

   | Group | Speed and tray control | Purpose |
   | --- | --- | --- |
   | A | Preset speed profile + feedforward tray | Reference |
   | B | Learned speed + the same feedforward tray | Effect of learned speed (A vs. B) |
   | C | Jointly learned speed, pitch and roll | Added value of joint control (B vs. C) |

   Same held-out routes, pedestrian settings, visible information, control limits
   and external braking rule for all groups. Report trials, success, tip-over and
   collision rates, and delivery time of successful episodes. On no-pedestrian
   trials, compare approach speed at the blind doorway with a matched open
   corridor segment.

## Conventions

- Body frame: x forward, y left, z up. Units: SI (m, s, rad).
- Tray angle sign: positive pitch/roll leans the tray *into* the acceleration
  (front/left edge down), so the ideal tray angle has the same sign as `a_x`/`a_y`.
- v0 environment: 100 Hz control, ±20° tray limit (hardware values will be set
  after system identification).

## Roadmap

| Dates | Work |
| --- | --- |
| Nov 19–21 | Preliminary report and this repository |
| Nov 22–26 | Closed-loop speed, corridor with one blind doorway and cup model in simulation; first SAC runs; confirm and order parts |
| Nov 27–Dec 3 | Experiment 1 in simulation; training for groups B and C; tray assembly; pre-report |
| Dec 4–9 | Experiment 2 results and the no-pedestrian approach-speed comparison; hardware trials if ready |
| Dec 10 / Dec 17 | Presentation / final report |

MPC and PPO are optional extensions after the core simulation.

## Team roles

| Role | Owns |
| --- | --- |
| Hardware | Cup and tray electronics, gimbal assembly, system identification, parts status |
| Modeling and simulation | `sim/`: closed-loop speed, corridor and doorway scenario, cup model |
| Reference controllers | `control/`: feedforward and preset speed profiles; optional MPC |
| Reinforcement learning | `rl/`: SAC training for groups B and C, reward and curriculum |
| Experiments and reporting | `experiments/`, evaluation runs, plots, report |
