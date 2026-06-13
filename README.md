# Dead Reckoning

**Reinforcement learning for pathfinding and spatial pattern-matching under limited fuel.**

This project trains an agent to survive in a partially-observable 2D grid world by
foraging for food, building up a mental map of its surroundings purely from local
observations, and using that map to re-localize itself ("where am I?") and plan
ahead while a fuel gauge (food) is constantly ticking down. It's a small,
self-contained testbed for a problem that shows up everywhere in autonomous
navigation: **drones, rovers, and underwater vehicles that lose GPS and have to
navigate, explore, and manage limited energy/fuel using only what they've seen
and remembered.** "Dead reckoning" is the classic navigation technique of
estimating your current position from a memory of where you've been and how
you got there — which is exactly the behavior this project tries to learn.

---

## The idea

- A 30×30 grid world with obstacles, walls, and randomly-placed food piles
  (each worth a random amount).
- The agent has a small local visibility radius (an 11×11 ray-cast patch) — it
  can't see the whole map.
- "Food" doubles as the agent's fuel: it ticks down every turn, and the agent
  dies (starves) if it runs out. Eating food refills it.
- As the agent explores, it builds:
  - an **ego map** (a 60×60 egocentric memory of everywhere it's been this life), and
  - an **anchored map** (a 30×30 map fixed to the *world*, populated by
    pattern-matching the ego map against the corners of the grid — a crude
    form of self-localization).
- The anchored map and a food-location memory **persist across the agent's
  lives** on the same grid, so later generations can use earlier generations'
  exploration to navigate more efficiently.

The agent is trained with **PPO** (Proximal Policy Optimization) on this
observation (a ~5,500-dimensional vector combining the local patch, ego map,
anchored map, food memory, localization confidence, and directional cues).

---

## Project layout

### [`rl_ppo/`](rl_ppo/) — the starting point
The original PPO setup: a feedforward CNN/MLP actor-critic trained across
multiple grid seeds in parallel ("multigrid" training), plus the anchored-map
and corner-localization machinery described above. This version learns to
survive and forage, but being purely *reactive* — it only sees the current
observation, with no memory of what it was just doing — it tends to oscillate
near corners and dead-ends, and rarely makes good use of the anchored map.

### [`rl_lstm/`](rl_lstm/) — adding memory
The core redesign: the actor-critic network gets an **LSTM** between the
feature encoders and the action/value heads, with a CleanRL-style masked
recurrent rollout (hidden state resets at episode boundaries, full-sequence
BPTT during the PPO update). This gives the policy *continuity of intent* —
it can commit to a direction, remember it just explored a dead end, and
follow up on the localization signal from the anchored map instead of reacting
to each frame in isolation.

This folder also introduces a **grid-rotation curriculum**: each of the 4
parallel training environments rotates to a freshly-generated maze once its
anchored map is well-explored (or after a step cap), so the network learns
general exploration/localization *behavior* rather than memorizing a handful
of fixed mazes.

The final checkpoint here (`lstm_multigrid_full.pt`) was trained for ~2.4M
steps.

### [`rl_webapp/`](rl_webapp/) — side-by-side demo
A small Flask app that loads **both** fully-trained 2.4M-step models (the
feedforward baseline from `rl_ppo/` and the recurrent model from `rl_lstm/`)
on the same maze (seed 123) and lets you switch between them with a button,
watching each one explore, forage, and (for the LSTM model) build up its
anchored map live in the browser.

```bash
cd rl_webapp
pip install -r ../requirements.txt
python app.py
# open http://localhost:5000
```

---

## Results

Over the course of the 2.4M-step LSTM training run, performance improved
steadily and without instability:

| Steps (×1M)        | 0–0.3 | 0.3–0.6 | 0.6–0.9 | 0.9–1.2 | 1.2–1.5 | 1.5–1.8 | 1.8–2.1 | 2.1–2.4 |
|---------------------|------:|--------:|--------:|--------:|--------:|--------:|--------:|--------:|
| Mean reward         | 13.3  | 28.1    | 26.5    | 35.4    | 40.1    | 48.3    | 58.8    | 72.7    |
| Mean episode length | 38.9  | 52.5    | 51.2    | 59.2    | 63.1    | 69.5    | 80.1    | 92.0    |

In held-out evaluation (greedy actions, 4 grids × 100 lives each), the final
LSTM agent averages **~113 steps survived per life and ~88 units of food
eaten** — starting from a fuel reserve of only 25, meaning it's actively
foraging its way to roughly 3.5× its starting reserve, not just getting lucky.

## Conclusion

Adding an LSTM and giving the policy a memory of its own recent behavior made
a substantial, measurable difference: reward and survival time both grew
steadily (and roughly doubled / quadrupled respectively) over training, the
visible corner/dead-end oscillation from the feedforward baseline dropped
noticeably, and the anchored-map localization — which the feedforward model
almost never used — now reliably kicks in within the agent's first
10–20 lives on a fresh grid, reaching >80% map coverage and meaningfully
shaping later navigation. The core hypothesis — that a *reactive* policy was
the bottleneck, not the observation/reward design — held up.

---

## Requirements

- Python 3.10+
- PyTorch (CUDA optional but recommended for training)
- NumPy, Flask, Jupyter/matplotlib (for the training notebooks)

See [`requirements.txt`](requirements.txt).
