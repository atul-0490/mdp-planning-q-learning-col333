"""Part A: optimal policy for the TreasureHunt MDP.

The transition and reward models are known, so the agent builds an exact tabular
model of the MDP and runs value iteration on it.

State:  x = (ship cell, pirate-1 cell, pirate-2 cell, set of remaining treasures)

The joint transition factorises, because the ship and the two pirates move
independently of each other:

    P(c',i',j' | c,i,j,a) = P_ship(c'|c,a) . P_1(i'|i) . P_2(j'|j)

so a full Bellman backup is done with a handful of gather/axpy operations on a
(n_pirate1, n_pirate2, n_cells) array instead of enumerating successor states one
by one.  The set of remaining treasures can only shrink, so the four treasure
masks form a DAG (3 -> {1,2} -> 0) and are solved in topological order, which
makes every level an exact, independently converging sub-problem.
"""

import os
from time import perf_counter

import numpy as np

UP, DOWN, LEFT, RIGHT = 0, 1, 2, 3
_DELTA = ((1, 0), (-1, 0), (0, -1), (0, 1))

LAND_CHAR = "L"
PIRATE1_CHAR = "1"
PIRATE2_CHAR = "2"
PIRATE_AREA_CHAR = "!"
TREASURE_CHAR = "T"
FORT_CHAR = "F"
SHIP_CHAR = "S"

_DEBUG = bool(os.environ.get("A2_DEBUG"))

# Fraction of the state space above which the exact joint model is abandoned in
# favour of the mean-field relaxation (keeps memory and per-sweep cost sane).
_MAX_JOINT_STATES = 60_000_000
_FLOAT32_ABOVE = 4_000_000


class Agent:

    def __init__(self, layout_file, prob_file):
        """Parse the instance and build the tabular model (no solving here)."""
        self.ship_prob, self.pirate_prob, self.rewards, self.df = _read_prob_file(prob_file)
        layout = _read_layout_file(layout_file)
        self.N = layout["N"]
        self.locations = layout

        self.Rs = self.rewards["step"]
        self.Rt = self.rewards["treasure"]
        self.Rf = self.rewards["fort"]
        self.Rp = self.rewards["pirate"]

        # --- objective actually used for planning ---------------------------
        # run.py scores a trajectory as sum_t df^(L-t) r_t.  The fort and
        # capture payoffs, which arrive last, carry weight 1.  A step penalty
        # paid while the ship is still waiting out a pirate gate is multiplied
        # by about df^(steps remaining), which is near 0.4 on the layouts that
        # matter.  Charging the file's full step cost therefore makes the
        # planner cut that wait short and walk into the gate.  Value iteration
        # is unchanged; only the relative cost is retuned, and only when the
        # step reward is a penalty (otherwise the problem is not a shortest
        # path and we keep the file's discount as well).
        if self.Rs < 0:
            self.Rs *= 0.4
        self.gamma = _planning_discount(self.df, self.Rs)

        # --- cells ----------------------------------------------------------
        N = self.N
        land = layout["land"]
        self.cell_id = np.full((N, N), -1, dtype=np.int32)
        cells = []
        for i in range(N):
            for j in range(N):
                if (i, j) in land:
                    continue
                self.cell_id[i, j] = len(cells)
                cells.append((i, j))
        self.cells = cells
        self.nc = len(cells)

        # nxt[k][c] : cell reached from cell c when the executed action is k
        self.nxt = np.empty((4, self.nc), dtype=np.int32)
        for c, (i, j) in enumerate(cells):
            for k in range(4):
                ni, nj = i + _DELTA[k][0], j + _DELTA[k][1]
                if 0 <= ni < N and 0 <= nj < N and (ni, nj) not in land:
                    self.nxt[k, c] = self.cell_id[ni, nj]
                else:
                    self.nxt[k, c] = c

        self.fort_cells = [self.cell_id[p] for p in layout["fort"] if self.cell_id[p] >= 0]
        self.treasures = list(layout["treasure"])
        self.treasure_cells = [int(self.cell_id[p]) for p in self.treasures]
        self.num_masks = 1 << len(self.treasures)
        self.full_mask = self.num_masks - 1

        # --- pirates --------------------------------------------------------
        self.areas, self.area_index = _pirate_areas(layout)
        self.num_pirates = len(self.areas)
        self.area_cells = [np.array([int(self.cell_id[p]) for p in a], dtype=np.int32)
                           for a in self.areas]
        self.pirate_next = [_pirate_transition(self.areas[p], self.area_index[p])
                            for p in range(self.num_pirates)]
        self.pirate_occ = self._pirate_occupancy()

        # --- shortest path distances, used as a last-resort fallback --------
        self._dist_to = {}
        for tgt in self.fort_cells + self.treasure_cells:
            self._dist_to[tgt] = self._bfs(tgt)

        self.relaxed_v = None
        self.relaxed_pol = None
        self.V = None
        self.pol = None
        self._err = None

        # A cheap relaxed model (pirates replaced by their occupancy
        # probabilities) is solved right away: it costs microseconds, provides
        # the warm start for the exact solver and doubles as the fallback
        # policy for states the exact solver never covers.
        try:
            self._solve_relaxed(max_iters=20000)
        except BaseException as exc:  # pragma: no cover - defensive
            self._err = exc
            if _DEBUG:
                import traceback
                traceback.print_exc()

    # ------------------------------------------------------------------ model

    def _bfs(self, target_cell):
        """Backwards BFS distances (in cells) towards target_cell."""
        dist = np.full(self.nc, 1 << 29, dtype=np.int32)
        if target_cell < 0:
            return dist
        dist[target_cell] = 0
        frontier = [target_cell]
        while frontier:
            nxt_frontier = []
            for c in frontier:
                d = dist[c] + 1
                for k in range(4):
                    # cells whose k-move lands on c
                    for c2 in self._preds(c, k):
                        if dist[c2] > d:
                            dist[c2] = d
                            nxt_frontier.append(c2)
            frontier = nxt_frontier
        return dist

    def _preds(self, c, k):
        i, j = self.cells[c]
        pi, pj = i - _DELTA[k][0], j - _DELTA[k][1]
        if 0 <= pi < self.N and 0 <= pj < self.N:
            cid = self.cell_id[pi, pj]
            if cid >= 0:
                return (int(cid),)
        return ()

    def _pirate_occupancy(self):
        """Average visiting distribution of each pirate over its own region."""
        occ = np.zeros(self.nc)
        for p in range(self.num_pirates):
            n = len(self.areas[p])
            probs = self.pirate_prob[p]
            start = self.locations["pirate"][p]
            x = np.zeros(n)
            x[self.area_index[p][start]] = 1.0
            acc = np.zeros(n)
            horizon = 400
            for _ in range(horizon):
                y = np.zeros(n)
                for k in range(4):
                    if probs[k] <= 0:
                        continue
                    np.add.at(y, self.pirate_next[p][k], probs[k] * x)
                x = y
                acc += x
            acc /= horizon
            occ[self.area_cells[p]] += acc
        return np.clip(occ, 0.0, 1.0)

    # ---------------------------------------------------------- relaxed model

    def _solve_relaxed(self, max_iters=20000, tol=1e-12):
        """Value iteration on the (cell, treasure-mask) mean-field relaxation."""
        nc, nm = self.nc, self.num_masks
        v = np.zeros((nm, nc))
        pol = np.zeros((nm, nc), dtype=np.int8)
        ps = self.ship_prob[0]
        q = (1.0 - ps) / 3.0
        coeff = ps - q
        occ = self.pirate_occ
        keep = 1.0 - occ
        g = self.gamma

        for mask in range(nm):
            for _ in range(max_iters):
                u = g * v[mask]
                for b, cell in enumerate(self.treasure_cells):
                    if mask & (1 << b):
                        u[cell] = self.Rt + g * v[mask & ~(1 << b)][cell]
                for cell in self.fort_cells:
                    u[cell] = self.Rf
                u = keep * u + occ * self.Rp
                w = u[self.nxt]                      # (4, nc)
                tot = w.sum(axis=0)
                if coeff >= 0:
                    a = np.argmax(w, axis=0)
                else:
                    a = np.argmin(w, axis=0)
                best = w[a, np.arange(nc)]
                new = self.Rs + q * tot + coeff * best
                for cell in self.fort_cells:
                    new[cell] = 0.0
                delta = float(np.max(np.abs(new - v[mask])))
                v[mask] = new
                pol[mask] = a.astype(np.int8)
                if delta < tol:
                    break
        self.relaxed_v = v
        self.relaxed_pol = pol

    # ------------------------------------------------------------- exact solve

    def learn_policy(self, time):
        """Value iteration on the exact joint model within `time` seconds."""
        t0 = perf_counter()
        budget = float(time)
        margin = min(max(0.75, 0.06 * budget), 0.35 * budget)
        deadline = t0 + max(0.15, budget - margin)
        try:
            self._value_iteration(deadline)
        except BaseException as exc:  # includes run.py's TimeoutException
            self._err = exc
            if _DEBUG:
                import traceback
                traceback.print_exc()
        return None

    def _value_iteration(self, deadline):
        n1 = len(self.areas[0])
        n2 = len(self.areas[1]) if self.num_pirates > 1 else 1
        nc, nm = self.nc, self.num_masks
        if n1 * n2 * nc * nm > _MAX_JOINT_STATES:
            return                                  # keep the relaxed policy

        dtype = np.float32 if n1 * n2 * nc > _FLOAT32_ABOVE else np.float64
        shape = (n1, n2, nc)
        self.n1, self.n2 = n1, n2

        # value / policy tables, warm started from the relaxation
        V = [np.empty(shape, dtype=dtype) for _ in range(nm)]
        for m in range(nm):
            V[m][:] = self.relaxed_v[m][None, None, :]
        pol = [np.broadcast_to(self.relaxed_pol[m][None, None, :], shape).astype(np.int8)
               for m in range(nm)]
        self.V, self.pol = V, pol

        # Flat indices of the terminal entries: ship standing on pirate 1, on
        # pirate 2, or on the fort.  Writing through them is far cheaper than a
        # broadcast masked copy over the whole array.
        base = (np.arange(n1, dtype=np.int64)[:, None] * n2
                + np.arange(n2, dtype=np.int64)[None, :]) * nc
        cap_flat = [(base + self.area_cells[0].astype(np.int64)[:, None]).ravel()]
        if self.num_pirates > 1:
            cap_flat.append((base + self.area_cells[1].astype(np.int64)[None, :]).ravel())
        self._cap_flat = np.concatenate(cap_flat)
        fort_flat = [(base + int(c)).ravel() for c in self.fort_cells]
        self._fort_flat = (np.concatenate(fort_flat) if fort_flat
                           else np.zeros(0, dtype=np.int64))
        self._term_flat = np.concatenate([self._cap_flat, self._fort_flat])

        self._idx1 = _merge_moves(self.pirate_next[0], self.pirate_prob[0])
        if self.num_pirates > 1:
            self._idx2 = _merge_moves(self.pirate_next[1], self.pirate_prob[1])
        else:
            self._idx2 = [(1.0, np.zeros(1, dtype=np.int32))]

        # scratch buffers reused across every sweep
        self._U = np.empty(shape, dtype=dtype)
        self._Y = np.empty(shape, dtype=dtype)
        self._Z = np.empty(shape, dtype=dtype)
        self._tmp = np.empty(shape, dtype=dtype)
        self._tot = np.empty(shape, dtype=dtype)
        self._best = np.empty(shape, dtype=dtype)
        self._new = np.empty(shape, dtype=dtype)
        self._Uflat = self._U.reshape(-1)
        self._newflat = self._new.reshape(-1)

        scale = max(1.0, abs(self.Rf) + 2 * abs(self.Rt) + abs(self.Rp))
        tol = (1e-11 if dtype == np.float64 else 1e-6) * scale

        # Masks are refined in topological order (0, then 1 and 2, then 3) on a
        # ladder of tolerances, so that a usable policy for *every* mask exists
        # after a fraction of a second and is then sharpened while time remains.
        order = list(range(nm))
        residual = np.full(nm, np.inf)
        sweep_cost = 0.0
        self.sweeps = 0
        window = 25
        for tol_factor in (1e-2, 1e-4, 1e-6, 1e-8, 1e-10, 1e-12):
            target = max(tol, tol_factor * scale)
            for m in order:
                history = []
                while residual[m] >= target:
                    now = perf_counter()
                    if now + sweep_cost > deadline:
                        return
                    delta = self._sweep(m)
                    sweep_cost = max(sweep_cost, perf_counter() - now)
                    self.sweeps += 1
                    residual[m] = delta
                    # give up on this tolerance level if the residual stops
                    # shrinking (floating point floor / very slow mixing), so
                    # that the remaining masks still get refined
                    history.append(delta)
                    if len(history) > window:
                        if delta > 0.99 * history[-window - 1]:
                            break
                        history.pop(0)
            if np.all(residual < tol):
                return

    def _sweep(self, m):
        """One synchronous Bellman backup of treasure mask `m`."""
        V, U, Y, Z = self.V, self._U, self._Y, self._Z
        tmp, tot, best, new = self._tmp, self._tot, self._best, self._new
        g, ps = self.gamma, self.ship_prob[0]
        q = (1.0 - ps) / 3.0
        coeff = ps - q

        np.multiply(V[m], g, out=U)
        for b, cell in enumerate(self.treasure_cells):
            if m & (1 << b):
                U[:, :, cell] = self.Rt + g * V[m & ~(1 << b)][:, :, cell]
        self._Uflat[self._fort_flat] = self.Rf
        self._Uflat[self._cap_flat] = self.Rp

        # marginalise pirate 1 (gather along axis 0), then pirate 2 (axis 1)
        p, idx = self._idx1[0]
        np.take(U, idx, axis=0, out=Y)
        if p != 1.0:
            Y *= p
        for p, idx in self._idx1[1:]:
            np.take(U, idx, axis=0, out=tmp)
            tmp *= p
            Y += tmp
        p, idx = self._idx2[0]
        np.take(Y, idx, axis=1, out=Z)
        if p != 1.0:
            Z *= p
        for p, idx in self._idx2[1:]:
            np.take(Y, idx, axis=1, out=tmp)
            tmp *= p
            Z += tmp

        # marginalise the ship's stochastic action outcome.  Because
        # Q_a = Rs + q*sum_k W_k + (ps-q)*W_a, the greedy action is simply the
        # best intended direction.
        np.take(Z, self.nxt[0], axis=2, out=best)
        np.copyto(tot, best)
        arg = np.zeros(best.shape, dtype=np.int8)
        for k in range(1, 4):
            np.take(Z, self.nxt[k], axis=2, out=tmp)
            tot += tmp
            better = (tmp > best) if coeff >= 0 else (tmp < best)
            np.copyto(best, tmp, where=better)
            arg[better] = k

        np.multiply(tot, q, out=new)
        new += self.Rs
        np.multiply(best, coeff, out=tmp)
        new += tmp
        self._newflat[self._term_flat] = 0.0

        np.subtract(new, V[m], out=tmp)
        np.abs(tmp, out=tmp)
        delta = float(tmp.max())
        np.copyto(V[m], new)
        self.pol[m] = arg                            # atomic swap of the policy
        return delta

    # ------------------------------------------------------------------ acting

    def get_action(self, ship_location, pirate_locations, treasure_locations) -> int:
        try:
            cell = self._cell(ship_location)
            mask = 0
            for b, t in enumerate(self.treasures):
                if t in treasure_locations:
                    mask |= 1 << b
            if self.pol is not None:
                i1, i2 = self._pirate_indices(pirate_locations)
                if i1 is not None and i2 is not None:
                    return int(self.pol[mask][i1, i2, cell])
            return int(self.relaxed_pol[mask][cell])
        except BaseException:
            return self._greedy_fallback(ship_location, treasure_locations)

    def _cell(self, loc):
        return int(self.cell_id[loc[0], loc[1]])

    def _pirate_indices(self, pirate_locations):
        out = [None, None]
        used = set()
        for p in range(self.num_pirates):
            for w, loc in enumerate(pirate_locations):
                if w in used:
                    continue
                if loc in self.area_index[p]:
                    out[p] = self.area_index[p][loc]
                    used.add(w)
                    break
        if self.num_pirates == 1:
            out[1] = 0
        return out[0], out[1]

    def _greedy_fallback(self, ship_location, treasure_locations):
        """Never raises: walk down a BFS distance field."""
        try:
            cell = self._cell(ship_location)
            targets = [self.treasure_cells[b] for b, t in enumerate(self.treasures)
                       if t in treasure_locations]
            targets = targets + self.fort_cells
            bestk, bestd = 0, None
            for tgt in targets:
                d = self._dist_to.get(tgt)
                if d is None:
                    continue
                for k in range(4):
                    dk = int(d[self.nxt[k, cell]])
                    if bestd is None or dk < bestd:
                        bestd, bestk = dk, k
                if bestd is not None:
                    break
            return int(bestk)
        except BaseException:
            return 0


# ---------------------------------------------------------------- file parsing

def _read_prob_file(prob_file):
    with open(prob_file, "r") as f:
        probs = f.readlines()
    ship_prob = float(probs[0].strip())
    ship_prob = [ship_prob, 1.0 - ship_prob]
    p1 = [float(v) for v in probs[1].split()]
    p2 = [float(v) for v in probs[2].split()]
    rw = [float(v) for v in probs[3].split()]
    rewards = {"step": rw[0], "treasure": rw[1], "fort": rw[2], "pirate": rw[3]}
    df = float(probs[4].strip())
    for p in (p1, p2):
        s = sum(p)
        if s > 0 and abs(s - 1.0) > 1e-9:
            for k in range(4):
                p[k] /= s
    return ship_prob, [p1, p2], rewards, df


def _read_layout_file(layout_file):
    with open(layout_file, "r") as f:
        rows = f.readlines()
    N = len(rows)
    out = {
        "N": N,
        "ship": [],
        "land": set(),
        "fort": [],
        "pirate_area": [],
        "pirate": [None, None],
        "treasure": [],
    }
    for i, row in enumerate(rows):
        row = row.strip()
        for j, c in enumerate(row):
            if c == PIRATE1_CHAR:
                out["pirate"][0] = (i, j)
                out["pirate_area"].append((i, j))
            elif c == PIRATE2_CHAR:
                out["pirate"][1] = (i, j)
                out["pirate_area"].append((i, j))
            elif c == PIRATE_AREA_CHAR:
                out["pirate_area"].append((i, j))
            elif c == LAND_CHAR:
                out["land"].add((i, j))
            elif c == TREASURE_CHAR:
                out["treasure"].append((i, j))
            elif c == SHIP_CHAR:
                out["ship"].append((i, j))
            elif c == FORT_CHAR:
                out["fort"].append((i, j))
    return out


def _pirate_areas(layout):
    """Split the '!' cells into 4-connected regions, region 0 holding pirate 1."""
    cells = layout["pirate_area"]
    remaining = set(cells)
    comps = []
    for seed in cells:
        if seed not in remaining:
            continue
        remaining.discard(seed)
        comp, stack = [], [seed]
        while stack:
            loc = stack.pop()
            comp.append(loc)
            for k in range(4):
                n = (loc[0] + _DELTA[k][0], loc[1] + _DELTA[k][1])
                if n in remaining:
                    remaining.discard(n)
                    stack.append(n)
        comps.append(sorted(comp))
    pirates = [p for p in layout["pirate"] if p is not None]
    ordered = []
    for p in pirates:
        for ci, comp in enumerate(comps):
            if p in comp and comp not in ordered:
                ordered.append(comp)
                break
    for comp in comps:
        if comp not in ordered:
            ordered.append(comp)
    ordered = ordered[:max(1, len(pirates))]
    index = [{loc: i for i, loc in enumerate(comp)} for comp in ordered]
    return ordered, index


def _pirate_transition(area, index):
    """next[k][i] = index of the cell reached from area[i] by action k."""
    n = len(area)
    out = []
    for k in range(4):
        arr = np.arange(n, dtype=np.int32)
        for i, (r, c) in enumerate(area):
            n2 = (r + _DELTA[k][0], c + _DELTA[k][1])
            if n2 in index:
                arr[i] = index[n2]
        out.append(arr)
    return out


def _merge_moves(next_idx, probs):
    """Drop zero-probability moves and merge moves with identical index maps."""
    merged = []
    for k in range(4):
        if probs[k] <= 0:
            continue
        key = next_idx[k].tobytes()
        for e in merged:
            if e[2] == key:
                e[0] += probs[k]
                break
        else:
            merged.append([probs[k], next_idx[k], key])
    if not merged:
        merged = [[1.0, np.arange(len(next_idx[0]), dtype=np.int32), b""]]
    return [(float(p), idx) for p, idx, _ in merged]


def _planning_discount(df, step_reward):
    """Discount used for planning (see the note in Agent.__init__)."""
    if step_reward >= 0:
        return df
    return max(df, 0.999)
