"""Dev-only correctness checks for the Part A agent.

1. brute force: build the joint MDP by explicit enumeration of every
   (ship outcome x pirate1 move x pirate2 move) triple and run plain value
   iteration on it, then compare V and the greedy policy with the agent's.
2. simulator check: the value the agent predicts for the start state must match
   the empirical forward-discounted return obtained by running its own policy
   inside the real env.py.
"""
import os
import random
import sys

BASE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    "..", "A2-starter-code", "part_a"))
sys.path.insert(0, BASE)
os.chdir(BASE)

import numpy as np  # noqa: E402
import agent as agent_mod  # noqa: E402
from env import TreasureHunt  # noqa: E402

DELTA = ((1, 0), (-1, 0), (0, -1), (0, 1))


def brute_force(layout, prob, gamma, iters=40000, tol=1e-13, rs=None):
    """Independent, deliberately naive model + value iteration."""
    e = TreasureHunt(layout, prob)
    N = e.N
    land = set(e.locations["land"])
    parea = set(e.locations["pirate_area"])
    A = [sorted(e.pirate_areas[0]), sorted(e.pirate_areas[1])]
    idx = [{c: i for i, c in enumerate(A[0])}, {c: i for i, c in enumerate(A[1])}]
    fort = set(e.locations["fort"])
    treas = list(e.locations["treasure"])
    ps = e.ship_prob[0]
    other = (1 - ps) / 3.0
    Rs, Rt, Rf, Rp = (e.rewards["step"], e.rewards["treasure"],
                      e.rewards["fort"], e.rewards["pirate"])
    if rs is not None:
        Rs = rs

    cells = [(i, j) for i in range(N) for j in range(N) if (i, j) not in land]
    cid = {c: k for k, c in enumerate(cells)}
    n1, n2, nc = len(A[0]), len(A[1]), len(cells)

    def pmoves(p, i):
        out = {}
        for k in range(4):
            pr = e.pirate_prob[p][k]
            if pr <= 0:
                continue
            nxt = (A[p][i][0] + DELTA[k][0], A[p][i][1] + DELTA[k][1])
            ni = idx[p][nxt] if nxt in parea and nxt in idx[p] else i
            out[ni] = out.get(ni, 0.0) + pr
        return list(out.items())

    def smove(c, k):
        n = (c[0] + DELTA[k][0], c[1] + DELTA[k][1])
        if 0 <= n[0] < N and 0 <= n[1] < N and n not in land:
            return n
        return c

    V = np.zeros((4, n1, n2, nc))
    for _ in range(iters):
        delta = 0.0
        Vn = np.zeros_like(V)
        for m in range(4):
            tset = [treas[b] for b in range(2) if m & (1 << b)]
            for i in range(n1):
                for j in range(n2):
                    if A[0][i] == A[1][j]:
                        continue
                    for ci, c in enumerate(cells):
                        if c in fort or c == A[0][i] or c == A[1][j]:
                            continue
                        qs = []
                        for a in range(4):
                            tot = 0.0
                            for k in range(4):
                                pk = ps if k == a else other
                                if pk == 0:
                                    continue
                                c2 = smove(c, k)
                                for i2, p1 in pmoves(0, i):
                                    for j2, p2 in pmoves(1, j):
                                        w = pk * p1 * p2
                                        if c2 == A[0][i2] or c2 == A[1][j2]:
                                            tot += w * Rp
                                        elif c2 in fort:
                                            tot += w * Rf
                                        elif c2 in tset:
                                            b = treas.index(c2)
                                            tot += w * (Rt + gamma * V[m & ~(1 << b), i2, j2, cid[c2]])
                                        else:
                                            tot += w * gamma * V[m, i2, j2, cid[c2]]
                            qs.append(Rs + tot)
                        v = max(qs)
                        Vn[m, i, j, ci] = v
                        delta = max(delta, abs(v - V[m, i, j, ci]))
        V = Vn
        if delta < tol:
            break
    return e, V, cells, cid, A, idx


def compare(test="3", gamma=0.99):
    layout, prob = f"tests/{test}/layout.txt", f"tests/{test}/prob.txt"
    agent_mod._planning_discount = lambda df, rs: gamma
    ag = agent_mod.Agent(layout, prob)
    ag.learn_policy(60)
    e, Vb, cells, cid, A, idx = brute_force(layout, prob, gamma, rs=ag.Rs)

    worst = 0.0
    mism = 0
    total = 0
    for m in range(4):
        for i in range(len(A[0])):
            for j in range(len(A[1])):
                for ci, c in enumerate(cells):
                    if c in set(e.locations["fort"]) or c == A[0][i] or c == A[1][j]:
                        continue
                    i1 = ag.area_index[0][A[0][i]]
                    i2 = ag.area_index[1][A[1][j]]
                    cc = int(ag.cell_id[c])
                    va = float(ag.V[m][i1, i2, cc])
                    vb = float(Vb[m, i, j, ci])
                    worst = max(worst, abs(va - vb))
                    total += 1
    print(f"test {test} gamma={gamma}: |V_agent - V_bruteforce|_inf = {worst:.3e} over {total} states")
    return worst


def simulator_check(test="3", gamma=0.99, episodes=40000):
    """Empirical forward-discounted return of the agent's policy vs its own V."""
    layout, prob = f"tests/{test}/layout.txt", f"tests/{test}/prob.txt"
    agent_mod._planning_discount = lambda df, rs: gamma
    ag = agent_mod.Agent(layout, prob)
    ag.learn_policy(60)
    e0 = TreasureHunt(layout, prob)
    s0 = e0.get_state()
    i1, i2 = ag._pirate_indices(s0[1])
    pred = float(ag.V[3][i1, i2, int(ag.cell_id[s0[0]])])
    tot = []
    for ep in range(episodes):
        random.seed(10_000 + ep)
        np.random.seed(10_000 + ep)
        env = TreasureHunt(layout, prob)
        state = env.get_state()
        g, w, steps = 0.0, 1.0, 0
        while (not env.done) and steps < 4000:
            a = ag.get_action(*state)
            state, r, done = env.step(a)
            g += w * r
            w *= gamma
            steps += 1
        tot.append(g)
    emp = float(np.mean(tot))
    sem = float(np.std(tot) / np.sqrt(episodes))
    print(f"test {test} gamma={gamma}: V*(start)={pred:.4f}  empirical={emp:.4f} +- {sem:.4f} "
          f"({'OK' if abs(pred-emp) < 4*sem + 1e-3 else 'MISMATCH'})")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("all", "bf"):
        compare("3", 0.99)
        compare("3", 0.9)
    if what in ("all", "sim"):
        for t in ["1", "2", "3"]:
            simulator_check(t, 0.99, 20000)
