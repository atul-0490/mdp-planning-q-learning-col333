# COL333 A2 — Session Handover

## Update 2026-10-05 (Atul, branch `atul`) — checker session, stopped mid-way

Nothing committed; `part_a/agent.py` and `part_b/agent.py` untouched. Full details in `llm.md` Progress Log (2026-10-05).

- Run checker in WSL: `~/ai_a2/bin/python -u checker/benchmark.py evaluate --part a|b --project-dir .` (needs SIGALRM; use `-u` + `nohup` or output is lost).
- Checker scores **forward** discounted return; `run.py` scores **reverse** (last reward weight 1). Target = run.py, checker must also improve.
- Baseline logs: `dev/tmp/base/eval_b.log` (complete), `dev/tmp/base/eval_a.log` (suites 1–2 complete, suite 3 stopped at case 410). Baseline agent copies: `dev/tmp/base/agent_{a,b}.py`.
- Candidates: `dev/tmp/cand/agent_a.py` (run.py-exact D/F planner + cap hazard, +172 on suite_001[:200], public tests ≥ baseline); `dev/tmp/cand/agent_b.py` (env toggles `A2_B_K`, `A2_B_RNG`, `A2_B_HEUR`; k=20 gate ≈ +1310 on suite_001[:300] of B). B gate not yet checked at T=60 with run.py metric.
- New dev tools: `dev/analyze_checker.py` (group/compare logs), `dev/ab_public_a.py`, `dev/deep_a.py` (many-run re-score), `dev/trace_a.py`; `dev/run_b.py` accepts `A2_AGENT=<path>`.
- Remove the `A2_*` env-var toggles before copying a candidate into `agent.py`.

**Date:** 2026-09-30
**Repo:** `/home/parth/Desktop/PARTH-RATHI/CS5/SEM 5/COL333/COL333-A2`
**Branch:** `parth` (exists, checked out, **no commits of agent work yet** — HEAD is still `add065c INITIAL COMMIT`)
**This file is local-only. Do not put it in `submission.zip`.**

The last user request in this session was: understand the PDF, stay on `parth`, write a detailed competitive implementation plan, and strictly obey submission rules. The session ran long before that plan was written as a file; this handover is the continuation document. Then the user asked for `handover.md`.

---

## 1. Stop and read this first

### Hard rules (failure = exclusion / score reduction)

- Modify **only** `A2-starter-code/part_a/agent.py` and `A2-starter-code/part_b/agent.py`.
- Also fill `report.txt` and `group.txt` (submission extras, not starter-code).
- **Do not touch** `env.py`, `run.py`, tests, `requirments.txt`, images.
- `agent.py` may import **numpy + stdlib only**. No sklearn/cv2/matplotlib/threading/multiprocessing/subprocess.
- Single CPU, 64 GB RAM. No threads/processes.
- `run.py` wraps `learn_policy(T)` in `signal.alarm(T)`. If the alarm fires, **score becomes `None`**. Always finish early with a margin.
- Gradescope zip: unzipping `submission.zip` must yield a folder with `part_a/agent.py`, `part_b/agent.py`, `report.txt`, `group.txt` **and nothing else**. Use `python3 dev/make_submission.py`.
- Sanity check: Part A test 3 @ T=60, Part B @ T=60. Must pass or the submission is not evaluated.
- Relative grading: ~80% vs TA baselines, ~20% efficiency at smaller T.

### TA baselines to beat

| Part | Setting | TA score |
|---|---|---|
| A | test 1, T=60 s | ~8 |
| A | test 2, T=900 s | ~4.8 |
| B | T≈240 s (max ~4 min) | ~5.0 |

N may be up to 30×30. Hidden tests exist.

### Scoring quirk (both parts)

`run.py` does `rewards = reward + df * rewards`, i.e.

```
score = Σ_t  df^(L-t) · r_t
```

The **last** reward has weight 1. This is **not** textbook `Σ df^t r_t`.

- Part A episode cap: `2 * N^2` steps. Fort bonus always has weight 1; survival matters more than arriving early.
- Part B episode: 1000 steps or crash. With df=0.99, `(1-df^L)/(1-df) ≈ 100`, so
  `score ≈ 3 * mean_speed − 5 * P(crash)` (speed is 1..4; env reward is `0.03 * s_{t+1}` when not crashing).

Local Part B `run.py` imports `from ta_agents import Agent`. **Do not “fix” that file.** Autograder will import `agent`. Local eval is `python3 dev/run_b.py`.

---

## 2. Git / workspace state

```
branch: parth (tracks nothing; origin only has main)
HEAD:   add065c INITIAL COMMIT
dirty:  A2-starter-code/part_a/agent.py   (+~589 / heavily rewritten)
        A2-starter-code/part_b/agent.py   (+~448 / heavily rewritten)
untracked:
        handover.md          ← this file
        report.txt           ← PLACEHOLDER first line: "<NAME>, <ENTRY NUMBER>"
        group.txt            ← PLACEHOLDER: "<ENTRY NUMBER>"
        dev/                 ← all local harnesses, NEVER submit
        .devlibs/            ← local matplotlib/etc for rendering, NEVER submit
```

Nothing of the agent work is committed. Commit only when the user asks.

`.gitignore` already drops `outputs/`, `*.gif`, `submission.zip`, logs. It does **not** ignore `dev/` or `handover.md`.

---

## 3. What is already implemented

Both agents are **functionally complete** and already stronger than the TA baselines on the public tests / local B eval. Remaining work is verification, a few bugs, hyperparameter lock-in, placeholders, and packaging.

### Part A — `A2-starter-code/part_a/agent.py` (567 lines)

Exact tabular MDP + vectorised value iteration.

- Parses `layout.txt` / `prob.txt` itself (does **not** import `env.py`, so no cv2/turtle).
- Coordinates match `env.py` (file row/col, not the visual flip). Actions: UP=(+1,0), DOWN=(-1,0), LEFT=(0,-1), RIGHT=(0,+1).
- Pirates move first, then the ship. Capture vs **new** pirate positions. Precedence: pirate > fort > treasure. Matches `TreasureHunt.step`.
- State `(cell, i1, i2, mask)` with land dropped and pirates indexed inside their own 4-connected region.
- Factorised backup: `P = P_ship · P1 · P2`. `V` is shape `(n1, n2, nc)` per mask. Pirate marginalisation via `np.take` gathers; ship via `Q_a = Rs + q*sum W + (ps-q)*W_a`.
- Treasure masks solved as DAG `0, then 1/2, then 3`.
- Warm-start + fallback: mean-field VI treating pirates as stationary occupancy. Used if `|S| > 60e6` or before the first joint sweep.
- Anytime: tolerance ladder `1e-2 … 1e-12`, stall detector, wall-clock deadline with margin `min(max(0.75, 0.06T), 0.35T)`. Policy array overwritten after every sweep. `except BaseException` keeps last policy.
- Planning discount: `gamma = max(df, 0.999)` because Rs<0 (SSP) and reverse-discounting cares about reaching the fort. Report this honestly.
- float32 if `n1*n2*nc > 4e6`.
- `get_action` is O(1) table lookup; BFS greedy fallback never raises.

Public tests:

| Test | N | Character |
|---|---|---|
| 1 | 10 | PDF example. Two small pirate corridors. Easy. |
| 2 | 30 | Land mass in the middle, 1-cell pirate gates on a corridor, inner treasure at (15,16). Must wait for a safe pirate phase. TA ~4.8 @ 900s. |
| 3 | 5 | Sanity-check instance. Tiny. |

Env asserts **exactly 2 pirates, 2 treasures, 2 disjoint pirate regions**. Hidden tests should match that (same `env.py`).

### Part B — `A2-starter-code/part_b/agent.py` (429 lines)

Tabular Q-learning on `HighwayEnv`.

Current locked hyperparameters (in `__init__`):

```
coarse=True, mirror=True, use_lane=0
age_levels=4, age_mode=1, age_unit=1.0, nb_split=0
gamma=df (0.99), crash_scale=10.0, omega=0.8, q_init=0.0
eps 1.0 → 0.05 over first 60% of wall-clock
double=True
chunk=4096, replay_sweeps=3, replay_alpha=0.4
replay_batch=1<<19, replay_min=30000, buffer_cap=8e6
final_replay_frac=0.15
```

State: `(speed, d_own, d_left, d_right, age)` after dropping the lane index and reflecting lanes 2↔1 / 3↔0. Extra symbol for “no such neighbour”. `|S| = 4*5*6*6*4 = 2880`.

Important env facts the agent relies on (from `part_b/env.py`, not given to the agent at train time except via interaction):

- 4 lanes (0-indexed), speed 1..4 (obs is `round(speed)-1` so 0..3).
- Actions succeed with probability **0.8**.
- Reward: `-5` on collision else `0.1 * Δpos = 0.03 * speed` (`REWARD_TYPE='dist'`).
- Collision checked at the **start** of `step` with thresh 0.5, **before** the action.
- Discrete distance: `d=0` means no car in that lane; `d=1..4` is `round(gap*3/10 + 1)` clipped. **`d=2` covers true gaps ≈ [1.67, 5.0)** — this is why memory helps.
- Episode 1000 steps. Reset: lane=2, pos=0, speed=2.

The age feature is the largest measured gain (~6.2 with no memory → ~8.4 with 4 levels): distance travelled in the current own-lane bucket, clipped to 4 levels. Same code path in learn and act.

---

## 4. Measured scores (local, exact run.py metric)

Dev harnesses: `dev/eval_a.py`, `dev/run_b.py`, `dev/sweep_b.py`. Logs in `dev/tmp/`.

### Part B (best evidence)

| Config | T | Runs | Score | Crash | Speed | Note |
|---|---|---|---|---|---|---|
| current defaults | 60 | 250 | **8.39** | 0.12 | 3.04 | `mode.log` |
| current, 3 seeds | 60 | 200×3 | **8.43 ± 0.09** | 0.11 | 3.07 | `age2.log` age_levels=4 |
| current | 240 | 250 | **8.52** | 0.04 | 2.93 | `t240.log` |
| diag | 60 | — | 8.57 | 0.07 | 2.95 | `diag.log` |
| age_levels=1 (no memory) | 60 | — | 6.19 | 0.01 | 2.18 | `age.log` |
| use_lane=1 | 60 | 250 | 7.88 | 0.12 | 2.89 | worse; keep use_lane=0 |
| age_levels=8 | 60 | — | 6.6–7.4 | high | — | over-fragmented |
| heuristic (no learning) | — | — | ~6.7 | ~0.03 | ~2.3 | `heur_b.py` / eval_b |
| TA | ~240 | — | ~5.0 | — | — | |

`use_lane=0,age_levels=6` once scored **8.68** in a single 60s/250-run (`lane.log`) but the 3-seed repeat is **8.20** (`age2.log`). Do **not** lock 6 levels on a single lucky run. **Keep age_levels=4.**

`nb_split` sweep did **not** finish: `dev/tmp/nb.log` has only the default 3-seed line (8.36). `knobs.log` was never written (crash_scale/omega/replay_alpha/eps follow-up did not complete).

Sweep variance between training seeds is **larger than eval SEM**. Always 2–3 independent trains before changing a default.

### Part A

Agents claim (in `report.txt`, not re-verified in this session):

- Vectorised V agrees with brute-force VI to ~2e-10 (`dev/verify_a.py`).
- V*(start) matches empirical forward-discounted return within 1 SE on tests 1/2/3.
- All three public tests converge residual < 1e-11 in **well under 1 second**, so T-insensitivity is likely already won.
- γ=0.999 vs file 0.99 is “about +0.37 on test 2”.

**This session did not re-run Part A eval.** Next session should.

---

## 5. Known bugs / gaps (do these)

1. **Part B eval memory leak across episodes (real).** `get_action` has no episode-reset hook. `run.py` builds a **new** `HighwayEnv` per eval run but reuses the same agent. `_reset_memory()` is only called at the end of `learn_policy` and on `env.done` during training. Between eval episodes, `_last_od` / `_age` / `_acc` carry over. Detect a new episode in `get_action` (e.g. `|Δspeed|>1` or `|Δlane|>1` or 1000 steps since last reset) and call `_reset_memory()`. Hole: crash while already at the start pose (speed obs=1, lane=2) may not trigger Δ; also reset after 1000 steps.

2. **`report.txt` / `group.txt` are placeholders.** First line of report must be name + entry number. `group.txt` is entry numbers, one per line. Need the student’s real IDs.

3. **Part A N=30 stress not confirmed in this session.** `dev/stress_a.py` builds ring-shaped pirate regions. Run it. If `n1*n2*nc*4 > 60e6`, the exact solver is skipped and only the mean-field policy is used — make sure that policy still reaches the fort.

4. **Timeout safety not live-tested with SIGALRM.** `dev/check_submission.py` is the closest replica. Run it before zipping.

5. **Part B `part_b/run.py` is not a local runner** (`from ta_agents import Agent`). Use `dev/run_b.py` / `dev/check_submission.py`.

6. **Scope risk.** PDF: methods “beyond the scope of the class or with a fundamentally different mathematical underpinning will not be evaluated.” We are still in tabular VI / Q-learning. Double-Q, replay, state aggregation, and a 1-feature memory are all still tabular Q-learning / VI. Do **not** add neural nets, policy gradients, MCTS, sklearn. Keep the report framed as: value iteration; Q-learning with ε-greedy, Robbins–Monro α, state aggregation, and a discrete memory bit.

7. **Do not exploit the reverse-discounting** (stall until cap, “get reckless at step 900”). The existing design decision was to stay a legitimate MDP/Q-learning agent and only retune γ / crash_scale to match the measured objective.

---

## 6. What a new session should do (priority order)

1. Confirm branch `parth`, do not switch to main, do not commit unless asked.
2. Fill in name/entry number **once the user provides them**.
3. Fix Part B episode-boundary memory reset in `get_action`. Re-eval T=60 and T=240 over 3 seeds × ≥200 episodes. Target: stay ≥8.0 at T=60 and ≥8.3 at T=240.
4. Re-run Part A:
   ```
   python3 dev/verify_a.py
   python3 dev/eval_a.py 300 60 1 2 3
   python3 dev/eval_a.py 50 2 1 2 3          # anytime / efficiency
   python3 dev/stress_a.py
   ```
   Expect test1 ≫ 8, test2 ≳ 5, test3 easy; learn time ≪ T.
5. `python3 dev/check_submission.py` — static import scan + T=60 both parts.
6. Polish `report.txt` to ≤2 pages, 11pt Arial when printed, first line = names. Core ideas only (see current draft — it is already close).
7. `python3 dev/make_submission.py` and unzip to confirm layout:
   ```
   submission/part_a/agent.py
   submission/part_b/agent.py
   submission/report.txt
   submission/group.txt
   ```
8. Optional leftover sweep (low priority): `nb_split` and `crash_scale=14` vs 10, always with 3 seeds. Do not chase 0.1 score on one seed.

If implementing from a clean `agent.py` (the starter stubs), follow `dev/PLAN.md` plus this file. **Do not rewrite working agents from scratch.**

---

## 7. File map

| Path | Role | Submit? |
|---|---|---|
| `A2-Intro-to-AI-Release.pdf` | Spec | no |
| `A2-starter-code/part_a/agent.py` | Part A solution | **yes** |
| `A2-starter-code/part_b/agent.py` | Part B solution | **yes** |
| `A2-starter-code/part_a/env.py` | TreasureHunt sim | no (do not edit) |
| `A2-starter-code/part_b/env.py` | Highway sim | no (do not edit) |
| `A2-starter-code/part_*/run.py` | Autograder-style runner | no (do not edit) |
| `A2-starter-code/requirments.txt` | conda pkgs (typo in name) | no |
| `report.txt` | ≤2 pages, names on line 1 | **yes** |
| `group.txt` | entry numbers | **yes** |
| `dev/PLAN.md` | earlier implementation plan | no |
| `dev/eval_a.py` `eval_b.py` `run_b.py` | local scoring | no |
| `dev/verify_a.py` | brute-force V check | no |
| `dev/sweep_a.py` `sweep_b.py` | hyperparameter sweeps | no |
| `dev/stress_a.py` `profile_a.py` | N=30 / timing | no |
| `dev/heur_b.py` `diag_b.py` | B frontier / policy dump | no |
| `dev/check_submission.py` | sanity replica | no |
| `dev/make_submission.py` | builds `submission.zip` | no |
| `dev/tmp/*.log` | sweep results | no |
| `.devlibs/` | local pip libs | no |
| `handover.md` | this file | **no** |

Commands (from repo root, python 3.10, numpy available):

```bash
python3 dev/eval_a.py 200 60 1 2 3
python3 dev/run_b.py 60 200
python3 dev/sweep_b.py 60 200 3 -- "age_levels=4" "age_levels=6"
python3 dev/check_submission.py
python3 dev/make_submission.py
```

`dev/sweep_b.py` patches Agent attrs then calls `_setup_encoding()` / `_alloc_tables()` again, so it is valid for toggling `age_levels`, `use_lane`, `crash_scale`, etc.

---

## 8. Algorithm cheat-sheet (for report / if code is lost)

### Part A Bellman (one mask)

Pirates move independently; ship intended action with ps, else uniform other 3.

```
U ← γ V_m
U[treasure cells still in m] ← Rt + γ V_{m without that bit}
U[fort] ← Rf
U[ship on pirate] ← Rp
Y ← E_{pirate1}[U];  Z ← E_{pirate2}[Y]
W_k ← Z gathered through ship move k
Q_a = Rs + q Σ_k W_k + (ps − q) W_a ,   q = (1−ps)/3
V' = max_a Q_a ;  terminals ← 0
```

Match `env.transition`: pirates first, then ship; stay on invalid move.

### Part B update

```
term = (r < 0)          # true crash; 1000-step cutoff is NOT terminal
r̃ = crash_scale * r if term else r
Q(s,a) ← Q + α ( r̃ + (0 if term else γ max Q(s',·)) − Q )
α = 1 / N(s,a)^ω
```

Double-Q: pick table A or B at random to update; evaluate argmax with the other. Replay: vectorised `bincount` mean-TD on a ring buffer.

Observation remap: env `d==0` (empty) is safest → internally treat as `nd`. Mirror lanes so the agent always “faces” toward lane 0.

---

## 9. User / process notes

- User is Parth (path `PARTH-RATHI`). Entry number **not in repo**.
- Pair vs solo unknown; `group.txt` currently one placeholder line.
- User was explicit: **relative grading, follow I/O, do not modify extra files**.
- Plan-mode switch was **rejected** this session; stay in agent mode unless asked.
- Do not commit unless asked. Do not push unless asked.
- Do not add `docs/superpowers/` into the submission tree.

Previous chat that built the agents is the long implementation/sweep session; this chat only read the spec and started a plan, then wrote this handover.

When continuing, say: “continue from `handover.md` on branch `parth`” and start at §6.
