# COL333 A2 — Implementation Plan

Branch: `parth`. Dev-only files live in `dev/` and `.devlibs/` and are **never** submitted.

---

## 0. Hard constraints (from the PDF, §3)

| Rule | Consequence for us |
|---|---|
| Only `part_a/agent.py` and `part_b/agent.py` may be modified | All logic goes in those two files. `env.py` / `run.py` stay byte-identical. Dev harnesses are separate files in `dev/`. |
| Only packages in `requirments.txt` | `agent.py` imports **only** `numpy` + stdlib (`time`, `random`, `math`, `heapq`, `collections`). No sklearn/cv2/etc. |
| No multithreading / multiprocessing / subprocess | Single-threaded numpy only. |
| `run.py` sets `signal.alarm(T)` around `learn_policy(T)`; a `TimeoutException` makes `run()` return `None` | `learn_policy` **must** return before `T`. Self-timed loops + safety margin + an internal `except BaseException` net that keeps the last committed policy. |
| Submission = `submission.zip` → folder with `part_a/`, `part_b/`, `report.txt`, `group.txt` | `dev/make_submission.py` builds exactly that; nothing else inside. |
| Sanity check: Part A test 3 with T=60, Part B with T=60 | Both parts must produce a valid policy with a small budget, and must never crash on any legal state. |
| 80% relative to TA baselines, 20% on efficiency at smaller T | Algorithms must be **anytime**: a usable policy after the very first iteration, monotonically improving. |

TA baselines to beat: Part A test 1 ≈ **8** @60 s, test 2 ≈ **4.8** @900 s; Part B ≈ **5.0** @240 s.

---

## 1. The actual scoring rule (important)

Both `run.py` files accumulate as

```python
rewards = reward + df * rewards
```

which unrolls to **`score = Σ_{t=1..L} γ^(L−t) · r_t`** — the *last* reward carries weight 1 and
earlier rewards are attenuated. This is *not* `Σ γ^t r_t`. Consequences:

* **Part A** (episode cap `2N²` steps): the fort bonus `R_f` always carries weight 1 no matter how
  late we arrive, and the total step cost `Σ γ^(L−t) R_s = R_s(1−γ^L)/(1−γ)` is numerically the same
  as under forward discounting. So, relative to standard `γ`-discounting, the true metric
  **cares less about arriving early and more about arriving at all** (i.e. about survival).
* **Part B** (`L = 1000` unless a crash ends it): `(1−γ^L)/(1−γ) ≈ 100` saturates, so
  `score ≈ 3·(mean speed) − 5·P(crash)`, and a crash after ≈300 steps costs ≈ the full −5 while a
  crash at step 30 additionally truncates all the accumulation.

Design decision: keep the textbook objective (discounted MDP / Q-learning), but treat the
**training discount `γ_train` as a tunable hyper-parameter** and pick it by measuring the real
metric over many episodes. Both parts are then optimising something defensible that we can describe
honestly in `report.txt`. We deliberately do *not* implement degenerate harness exploits
(e.g. stalling until the step cap, or a step-index-dependent "get reckless at the end" policy).

---

## 2. Part A — exact MDP + vectorised value iteration

### 2.1 Model (must match `env.py` bit-for-bit)

Order inside `TreasureHunt.step(a)`:
1. **Pirates move first**: each pirate independently samples `k ~ p_i`, moves by
   `_action_delta[k]`; if the target cell is not in `locations['pirate_area']` it **stays**.
   (The two `!`-regions are separate 4-connected components, so this equals "stays inside its own
   region".)
2. **Then the ship moves**: with prob `p_s` the intended action, else uniformly one of the other 3
   (`(1−p_s)/3` each). Off-grid or land ⇒ ship stays.
3. Reward/termination, with this **precedence**: `ship ∈ pirates` ⇒ `R_s+R_p`, done;
   elif `ship == fort` ⇒ `R_s+R_f`, done; elif `ship ∈ treasures` ⇒ `R_s+R_t`, treasure removed.
   Capture is evaluated against the pirates' **new** positions; there is no "swap" collision.

Coordinates: `(i,j)` are raw file (row, col); `UP=(+1,0), DOWN=(−1,0), LEFT=(0,−1), RIGHT=(0,+1)`.
The visual flip in `Grid.get_real_coordinates` is irrelevant — we work in raw indices.

State `x = (cell, i, j, m)`: `cell` = live (non-land) cell index, `i`/`j` = index of pirate 1/2
inside its own region, `m` ∈ {0,1,2,3} = bitmask of **remaining** treasures.
`|X| = n_live · n₁ · n₂ · 4`. Measured sizes: test1 88·5·5·4 = 8.8 k, test2 404·4·4·4 = 25.9 k,
test3 23·2·2·4 = 368. Even a 30×30 map with 100-cell pirate regions (900·100·100·4 = 36 M) fits
in RAM in `float32`.

`agent.py` parses `layout.txt` / `prob.txt` itself (a ~30-line re-implementation of
`read_layout_file` / `read_prob_file` / `get_pirate_areas`) instead of importing `env.py`, so the
agent has zero dependency on cv2/PIL/turtle/tkinter.

### 2.2 Factorised, fully vectorised Bellman backup

The joint transition factorises: `P(c',i',j' | c,i,j,a) = P_ship(c'|c,a)·P₁(i'|i)·P₂(j'|j)`.
With `V` stored as a `(n₁, n₂, n_live)` `float64` array per mask, one backup is:

1. `U ← γ·V_m` (post-transition leaf values), then overwrite the special cells
   (2 slices for treasures using `V_{m∖t}`, 1 slice for the fort, `n₁+n₂` slices for capture).
2. Pirate marginalisation with **precomputed index gathers** (each pirate has ≤4 outcomes):
   `Y = Σ_k p₁[k]·U[idx1_k]`, then `Z = Σ_k p₂[k]·Y[:,idx2_k,:]` — 8 gathers, no matmul.
3. Ship marginalisation: `W_k = Z[:,:,nxt_k]` (4 gathers), `Tot = Σ_k W_k`,
   `Q_a = R_s + q·Tot + (p_s−q)·W_a` with `q=(1−p_s)/3` — 4 cheap axpys instead of 16 gathers.
4. `V' = max_a Q_a`, `π = argmax_a Q_a`, then zero the terminal entries.

Cost ≈ 20 linear passes over `n₁n₂n_live` per mask ⇒ microseconds–milliseconds for the given tests,
≲1 s/sweep even in the 36 M worst case.

### 2.3 Solving order and warm start (this is where the "efficiency at small T" points are)

* **Mask DAG decomposition** (the PDF's "clustering states into subgroups"): masks form a DAG
  `3 → {1,2} → 0`, so solve `m=0` to convergence first, then `m=1`, `m=2` (each only needs `V₀`),
  then `m=3`. Each level is an exact sub-MDP ⇒ far fewer total sweeps than iterating all 4 jointly.
* **Warm start** from a relaxed MDP: ignore the pirates (treat pirate cells as dangerous with their
  stationary occupancy probability) and solve the tiny `(n_live × 4)` MDP first (microseconds),
  broadcast its `V` over the pirate axes. This gives a sensible "head for fort/treasure" policy
  after ~0 s, so even T=2 s yields a good policy.
* Stop a level when `‖ΔV‖∞ < tol` (tol ≈ 1e-9 · scale) **or** the greedy policy has been unchanged
  for several sweeps, and always before the time guard.
* Anytime safety: `self.policy` (an `int8` array) is swapped atomically after each sweep; a
  `BaseException` handler inside `learn_policy` keeps the last committed policy.

### 2.4 `get_action(ship, pirates, treasures)`

Pure O(1): map cell→live index, pirate positions→region indices, treasure list→mask, index
`self.policy`. Defensive fallbacks (unknown cell / pirate position not in a region) return the
relaxed-MDP action so we can never raise.

### 2.5 Experiments to run (dev/eval_a.py, ≥300 episodes per config, common random seeds)

1. `γ_train = γ_file` (0.99) — the reference.
2. `γ_train ∈ {0.995, 0.999, 1.0}` (1.0 is a proper SSP here since `R_s < 0`).
3. Check behaviour on test 2: does the policy wait at `(14,9)` until pirate 1 is 2 cells away
   before entering the corridor? Does it take the inner treasure `(15,16)`? (Expected: no — the
   two extra crossings are not worth +3.)
4. Verify scores at T ∈ {2, 5, 10, 60, 900} to confirm the anytime property.
5. Stress: 30×30 synthetic layout with large pirate regions → time and memory per sweep.

---

## 3. Part B — tabular Q-learning

### 3.1 Encoding

`state = (speed∈0..3, lane∈0..3, d[0..3]∈0..4)` ⇒ `idx = (speed*4+lane)*625 + Σ d[i]·5^i`,
`|S| = 10 000`, `|A| = 5`. `Q` is a `(10000,5) float64` array, `N` a `(10000,5) int32` count array.

Measured throughput of the given simulator: **≈27 k steps/s** ⇒ ≈6.5 M transitions in 240 s,
≈1.6 M in 60 s. That is 130–1300 visits per `(s,a)` on average, so tabular Q-learning can converge.

Reference points already measured with the true metric: `no-op` −2.3, `always accelerate` −3.2,
a hand-written reactive heuristic **6.7** (mean speed 2.33, 3% crash). TA baseline is 5.0, and the
ceiling is ≈12 (mean speed 4 without crashing). Target: mean speed ≈3 with a low crash rate ⇒ ≈9.

### 3.2 Algorithm

Online Q-learning on the provided `HighwayEnv` (reset when `done`), with:

* **Learning rate** per state–action pair: `α(s,a) = 1/(1+N(s,a))^ω`, `ω≈0.7–0.85`
  (Robbins–Monro, far more stable than a constant α on a skewed state distribution).
* **Exploration**: ε-greedy with ε decayed on a *wall-clock* schedule (so it adapts to whatever T
  is), e.g. `ε: 1.0 → 0.02` over the first 70% of the budget, then greedy-ish for the rest;
  plus mildly optimistic initialisation `Q₀ = R_max/(1−γ)`-scaled to encourage first-visit coverage.
* **Correct terminal handling**: a crash (`r ≈ −5`, `done`) is a true terminal ⇒ target `= r`;
  the 1000-step cut-off is an *artificial* horizon ⇒ still bootstrap `r + γ·max Q(s')`. (Getting
  this wrong systematically biases the value of fast driving.)
* **Experience replay of the collected transitions** (a ring buffer of `(s,a,r,s',term)` in numpy),
  several extra Q-learning passes in randomised order once the budget is nearly used. Same update
  rule, purely better sample efficiency; it is still Q-learning.
* Final policy: greedy `argmax_a Q(s,a)` precomputed into a `(10000,) int8` table.
  For never-visited states, fall back to the action of the nearest visited state (same lane/speed,
  distances clipped) and ultimately to the hand heuristic, so `get_action` can never be arbitrary.
* Same time-guard/atomic-commit safety as Part A.

### 3.3 Experiments

1. `γ_train ∈ {df, 0.995, 0.999}` — the true metric penalises a late crash much more than
   `γ=0.99` forward-discounting does, so a larger `γ_train` may win.
2. `ω ∈ {0.6, 0.75, 0.9}`, ε schedules, `Q₀ ∈ {0, 1, 5}`.
3. Double Q-learning vs. plain (max-bias matters here because the −5 crash is rare per visit).
4. Replay: 0 / 2 / 5 extra passes.
5. Budget sweep T ∈ {30, 60, 120, 240} — need a decent score already at 60 s (sanity check).
6. Optional (only if it clearly wins): augment the state with one bit of memory
   (own-lane distance closing / not closing) to mitigate the partial observability of the
   `d∈{0,…,4}` discretisation. Requires per-episode memory reset detection in `get_action`.

---

## 4. Deliverables & dev tooling

```
dev/eval_a.py          # no-render Part A evaluator, exact run.py metric, many episodes, γ sweep
dev/eval_b.py          # ditto for Part B (done)
dev/gen_layout.py      # synthetic 30×30 stress layouts
dev/check_submission.py# AST scan of the two agent.py files for illegal imports; runs both parts
dev/make_submission.py # builds submission.zip = {part_a/agent.py, part_b/agent.py, report.txt, group.txt}
report.txt             # ≤2 pages, 1st line = name + entry number
group.txt              # entry numbers, one per line
```

## 5. Risk register

| Risk | Mitigation |
|---|---|
| `learn_policy` overruns `T` ⇒ score `None` | self-timing with a margin scaled to the measured per-sweep cost + internal `BaseException` net |
| Huge pirate regions blow up memory | `float32`, mask-by-mask allocation, and a mean-field (stationary pirate occupancy) fallback if `n₁n₂n_live` exceeds a threshold |
| Hidden Part A instance where the fort is unreachable without crossing pirates (test 2 is!) | exact VI already handles the "wait for a safe pirate phase" behaviour |
| Over-fitting `γ_train` to the 3 public tests | prefer a setting that wins on *all* tests and on synthetic stress layouts; otherwise keep the file's `γ` |
| Illegal import / renamed file | `dev/check_submission.py` in CI-style run before zipping |
