# Sequential Decision-Making: Exact MDP Planning and Tabular Q-Learning

Two agents for stochastic control. Part A uses vectorised value iteration on an exact model of a grid-world "treasure hunt" with moving pirates. Part B is a tabular Q-learning driver for a 4-lane highway simulator whose dynamics and rewards are unknown to it.

![Python](https://img.shields.io/badge/Python-3.10%20%7C%20NumPy-3776AB) ![Course](https://img.shields.io/badge/IIT%20Delhi-COL333-8A2BE2)

## Overview

**Part A: TreasureHunt (known model).**
- A ship sails an N × N sea (up to 30 × 30) toward a fort, collecting two treasures and avoiding two pirates that random-walk inside their own regions.
- Wind makes each move succeed only with probability p_s.
- The agent builds the full MDP over (ship, pirate 1, pirate 2, remaining treasures) and solves it exactly within a time budget. It uses a factorised Bellman backup, so no transition matrix is ever built.

**Part B: Highway (unknown model).**
- A car learns, only by interacting with the simulator, to drive as far as possible without crashing.
- It controls speed and lane, observing only coarse distance buckets to the next car in each lane.
- The agent is tabular Q-learning with state abstraction, a one-feature memory, double Q-learning and vectorised experience replay.

Both agents are anytime: a complete policy exists early and improves until the time budget, with a safety margin before the evaluator's hard timeout.

## Highlights

- **Factorised exact value iteration (Part A).** Ship and pirates move independently, so P(c′,i′,j′ | c,i,j,a) = P_ship · P_1 · P_2. A full backup is a few NumPy gathers over a (|region 1|, |region 2|, |cells|) array, with `Q_a = R_s + q·Σ_k W_k + (p_s − q)·W_a`. Land is dropped from the indexing and each pirate is indexed only over its own region. The vectorised backup agrees with brute-force value iteration to 2e-10.
- **Treasure DAG decomposition.** The treasure mask can only lose bits, so the four masks are solved in topological order, each as an independent converging sub-problem.
- **Matching the real objective.** The evaluator gives the final fort/capture payoff full weight however late it arrives. The agent therefore treats the task as a stochastic shortest-path problem and plans with γ = max(df, 0.999). This favours safe arrival over fast arrival: +0.38 on public test 2.
- **Scales to 30 × 30.** A mean-field relaxation (pirates replaced by their occupancy distribution) warm-starts V and is the fallback above 6e7 joint states. Tables switch to float32 for large masks. Synthetic 30 × 30 maps with 7.5e7 states finish inside a 60 s budget.
- **State abstraction + memory (Part B).**
  - Only the own lane and its two neighbours matter in one step, so the state keeps (speed, d_own, d_left, d_right) and mirrors lanes, giving about 4× more samples per state.
  - A distance bucket hides whether a gap is safe at full speed, so a memory feature tracks distance travelled since the own-lane bucket last changed. This feature alone raised the score from 6.2 to 8.4.
- **Sample-efficient Q-learning (Part B).**
  - Double Q-learning and a Robbins–Monro step size `α = 1/(1+N)^0.8`.
  - Collision reward scaled ×10 to match the 1000-step episode horizon.
  - Vectorised replay (one `np.bincount` of mean TD errors per batch) between simulator bouts.
  - A smaller state space under tight time budgets.

## How it works

```
Part A  learn_policy(T):
  parse layout/prob ─► cell + per-pirate-region indexing, successor table nxt[k][c]
  mean-field VI (warm start / fallback) ─► exact VI per treasure mask (3 → {1,2} → 0)
  tolerance ladder 1e-2 … 1e-12, policy table replaced after every sweep
  get_action: O(1) table lookup

Part B  learn_policy(T):
  ε-greedy episodes (ε 1.0 → 0.05 over 60 % of T) ─► double-Q updates + replay buffer
  abstract state (speed, d_own, d_left, d_right, memory) with lane mirroring
  get_action: greedy over Q, untried actions masked; memory reset at episode boundaries
```

- [`A2-starter-code/part_a/agent.py`](A2-starter-code/part_a/agent.py): the value-iteration agent (~570 lines).
- [`A2-starter-code/part_b/agent.py`](A2-starter-code/part_b/agent.py): the Q-learning agent (~480 lines).
- [`report.txt`](report.txt): the 2-page design report.

## Results

All scores use the course's `run.py` return. TA baselines are from the assignment handout.

| Part | Setting | Our agent | TA baseline |
|---|---|---|---|
| A | public test 1 (10 × 10) | 8.07 | ~8 (T = 60 s) |
| A | public test 2 (30 × 30) | 4.93 | ~4.8 (T = 900 s) |
| A | public test 3 | 7.77 | — |
| B | T = 20 s | ~8.2 | — |
| B | T = 60 s | ~8.4 | — |
| B | T = 200–240 s | ~8.5–8.9 | ~5.0 |

- **Part A**: scores are means over 1000 evaluation episodes. All public tests converge to a residual below 1e-11 in under 0.25 s.
- **Part B**: mean speed is about 3.0 of 4 and collisions about 5–10 %.

Scores are from [`report.txt`](report.txt); the ablations behind them are in [`handover.md`](handover.md).

## Getting started

Python 3.10 with the course packages. `run.py` uses `SIGALRM`, so use Linux or macOS (WSL on Windows).

```bash
conda create -n ai_a2 python=3.10 && conda activate ai_a2
pip install -r A2-starter-code/requirments.txt
```

Part A, the course runner (trains for `T` seconds, then evaluates and writes GIFs):

```bash
cd A2-starter-code/part_a
python run.py --layout_file tests/1/layout.txt --prob_file tests/1/prob.txt \
              --num_runs 10 --T 60 --output_dir ./outputs/1
```

Faster local evaluation and checks without rendering (from the repo root):

```bash
python dev/eval_a.py 300 60 1 2 3      # Part A: episodes, T, test ids
python dev/verify_a.py bf              # Part A: compare against brute-force value iteration
python dev/run_b.py 60 200             # Part B: train for 60 s, score 200 episodes
python dev/check_submission.py         # import scan + both parts at T = 60
```

`part_b/run.py` imports the course's private baseline module, so use `dev/run_b.py` for Part B locally. [`testing.md`](testing.md) lists every harness (stress tests on 30 × 30 maps, sweeps, policy dumps).

## Project structure

```
A2-starter-code/
  part_a/agent.py, part_b/agent.py   our agents
  part_a/env.py, run.py, tests/, images/, part_b/env.py, run.py   course-provided
dev/          evaluation, verification, stress-test and sweep harnesses; PLAN.md
checker/      third-party benchmark suites with reference scores
report.txt    design report
testing.md    how to run every check
```

## Team & acknowledgements

Built by Atul Kumar with Parth Rathi.

Course project for COL333: Principles of Artificial Intelligence, IIT Delhi (2026).

The environments, runners, public tests and images in `A2-starter-code/` were provided by the course staff (only the two `agent.py` files are ours). `checker/` comes from a separate community checker repository (`COL333-A2-CHECKER`).
