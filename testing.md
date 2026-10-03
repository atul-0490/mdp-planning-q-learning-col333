# How to test COL333 A2

Local only. Do not put this file in `submission.zip`.

Run every command from the repo root:

```bash
cd ~/Desktop/PARTH-RATHI/CS5/SEM\ 5/COL333/COL333-A2
export PYTHONPATH="$PWD/.devlibs"
```

`PYTHONPATH` has to be the repo-root `.devlibs`. Setting it from `A2-starter-code/part_a` points at a folder that does not exist. `python3-tk` is required because `part_a/env.py` imports `turtle`. Confirm both with:

```bash
python3 -c "import tkinter,numpy,cv2,PIL,matplotlib,imageio; print('ok')"
```

`learn=` is seconds spent inside `learn_policy`. It must stay under the `T` you passed. If it does not, Gradescope scores that run as `None`.

The printed `score` is the same quantity as `run.py`: each step does `total = reward + df * total`, so the last reward has weight 1.

Do not use `A2-starter-code/part_b/run.py` on this machine. That file imports `ta_agents`. Local Part B scoring is `dev/run_b.py`.

## Targets

| Check | Pass |
|---|---|
| Part A test 1, T=60 | score above ~8 |
| Part A test 2, T=900 | score above ~4.8 |
| Part A test 3, T=60 | finishes, legal actions, any positive score |
| Part B, T=240 | score above ~5.0 |
| Part B, T=60 | a real policy already (sanity check uses this budget) |
| `learn=` | strictly less than `T` on every run |

## 1. Scores and learning time

Part A. Arguments are episodes, budget in seconds, then test ids:

```bash
python3 dev/eval_a.py 300 60 1 2 3
python3 dev/eval_a.py 50 2 1 2 3
python3 dev/eval_a.py 300 900 2
```

Each line prints `score`, standard error, episode length, fort / pirate / timeout rates, treasures collected, `init=`, `learn=`, sweep count, and `gamma`. The `T=2` run is the anytime check: a usable policy must already exist.

Part B. Arguments are budget, then episodes:

```bash
python3 dev/run_b.py 60 200
python3 dev/run_b.py 240 200
```

The line prints `learn=`, training steps, episodes, states visited, then `score`, standard error, length, crash rate, and mean speed.

Training noise is larger than the eval error bar. Before trusting a Part B number, repeat the same command three times, or use the sweep harness below.

## 2. Sanity check (what Gradescope runs first)

```bash
python3 dev/check_submission.py
```

This scans both `agent.py` files for illegal imports, then runs Part A test 3 and Part B at `T=60` with 10 episodes and no GIFs. It prints `learn=` and `score`, and ends with `sanity check: OK`. A submission that fails this is not evaluated.

## 3. Part A correctness

```bash
python3 dev/verify_a.py bf
```

`bf` builds the joint MDP by brute force on test 3 and compares values and the greedy policy with the agent. This is the fast check.

```bash
python3 dev/verify_a.py sim
```

`sim` rolls the learned policy in `env.py` and checks that `V*(start)` matches the empirical return on tests 1, 2, and 3 (20000 episodes each). Slow. A line ending in `OK` is a match. `MISMATCH` is a bug.

```bash
python3 dev/verify_a.py all
```

runs both.

## 4. Part A time sweeps and large maps

Public tests at several budgets (400 episodes each). Learning is short; the rollouts dominate:

```bash
python3 dev/stress_a.py budget
```

`T` here is 1, 2, 5, 15, 60. `learn=` must stay under each of those, and the score should already be close to the T=60 score by T=2.

30×30 maps with ring-shaped pirate regions. Default rings are 6, 10, and 12:

```bash
python3 dev/stress_a.py big
python3 dev/stress_a.py big 8 14
```

Watch `fort=`. If the exact solver is skipped, the ship still has to reach the fort.

Solid square pirate regions on a 30×30 map. Arguments are `T`, then side lengths. `--runs` and `--cap` are optional:

```bash
python3 dev/stress_block_a.py 60 4 8 12 --runs=100
```

`exact=True` means the joint value function was solved. `joint=` is the state-space size in millions.

One Bellman sweep under `cProfile`, on a generated 30×30 layout:

```bash
python3 dev/profile_a.py
```

## 5. Part B reference policies

No learning. Argument is the number of episodes (default 30):

```bash
python3 dev/eval_b.py 200
```

Prints `noop`, `always_fast`, and a hand heuristic. The learned agent should beat the heuristic. Rough local reference: noop near −2, always-accelerate worse, heuristic near 6.7.

`dev/heur_b.py` searches a family of reactive rules and prints the best scores. It does not train the agent.

```bash
python3 dev/diag_b.py 60
```

Trains for 60 s, prints the score, then a slice of the greedy policy and the tail of a few episodes. Optional `key=value` overrides follow `T`, same keys as `run_b.py`.

## 6. Optional sweeps

Part A planning discount. Arguments are episodes, `T`, then test ids. Compares the file discount against 0.995, 0.999, and 1.0. `d=` is the paired difference versus the file discount:

```bash
python3 dev/sweep_a.py 300 60 1 2 3
```

`dev/compare_a.py` is an older discount / step-cost comparison. Arguments are episodes, then test ids:

```bash
python3 dev/compare_a.py 300 1 2
```

Part B hyperparameters. Several independent trains, because one seed lies. The `--` separates the command from the configs. Each config is comma-separated `key=value` pairs:

```bash
python3 dev/sweep_b.py 60 200 3 -- "age_levels=4" "age_levels=6"
```

That is `T=60`, 200 eval episodes, 3 training repeats. Current defaults worth keeping unless a 3-seed run clearly wins: `age_levels=4`, `use_lane=0`.

Extra overrides on a single train go on `run_b.py` itself:

```bash
python3 dev/run_b.py 60 200 crash_scale=10 age_levels=4
```

## 7. Watch a policy (GIFs)

This is the PDF command. It writes one GIF per episode into `--output_dir`, so wall-clock time is mostly rendering. Use it to look at behaviour, not to measure `learn=`.

Part A, from `A2-starter-code/part_a` (still with `PYTHONPATH` set to the repo-root `.devlibs`):

```bash
mkdir -p /tmp/a1
python3 run.py \
  --layout_file tests/1/layout.txt \
  --prob_file tests/1/prob.txt \
  --num_runs 5 --T 60 --output_dir /tmp/a1
```

Swap `tests/1` for `tests/2` or `tests/3`.

## 8. Zip

Only after sections 1 and 2 pass. `report.txt` line 1 must be the real name and entry number. `group.txt` is entry numbers, one per line. Both are still placeholders until those are filled in.

```bash
python3 dev/make_submission.py
unzip -l submission.zip
```

Unzipping must show only:

```text
submission/part_a/agent.py
submission/part_b/agent.py
submission/report.txt
submission/group.txt
```

## Files this uses

| Command | What it measures |
|---|---|
| `dev/eval_a.py` | Part A score, `init=`, `learn=` |
| `dev/run_b.py` | Part B score, `learn=`, crash, speed |
| `dev/check_submission.py` | Gradescope sanity check |
| `dev/verify_a.py` | Part A value and simulator match |
| `dev/stress_a.py` | Anytime budgets and 30×30 rings |
| `dev/stress_block_a.py` | 30×30 solid pirate blocks |
| `dev/profile_a.py` | cProfile of one Part A solve |
| `dev/eval_b.py` | noop / always-fast / heuristic |
| `dev/diag_b.py` | Part B policy and crash trace |
| `dev/sweep_a.py` | Part A discount sweep |
| `dev/sweep_b.py` | Part B hyperparameter sweep, multi-seed |
| `dev/make_submission.py` | `submission.zip` |
