"""Dev-only: Part A budget sweep + large-instance stress test."""
import os
import sys
import time

BASE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    "..", "A2-starter-code", "part_a"))
sys.path.insert(0, BASE)
DEV = os.path.dirname(os.path.abspath(__file__))
os.chdir(BASE)

import numpy as np  # noqa: E402
import agent as agent_mod  # noqa: E402
sys.path.insert(0, DEV)
from eval_a import rollout  # noqa: E402

TMP = os.path.join(DEV, "tmp")
os.makedirs(TMP, exist_ok=True)


def make_big(name, N=30, ring=8):
    """30x30 map with two large ring-shaped pirate regions (worst case size)."""
    g = [["W"] * N for _ in range(N)]
    # pirate region 1: a ring of side `ring` in the upper left
    def ring_cells(r0, c0, s):
        out = []
        for k in range(s):
            out += [(r0, c0 + k), (r0 + s - 1, c0 + k), (r0 + k, c0), (r0 + k, c0 + s - 1)]
        return sorted(set(out))
    a1 = ring_cells(3, 3, ring)
    a2 = ring_cells(3, N - 3 - ring, ring)
    for (i, j) in a1:
        g[i][j] = "!"
    for (i, j) in a2:
        g[i][j] = "!"
    g[a1[0][0]][a1[0][1]] = "1"
    g[a2[0][0]][a2[0][1]] = "2"
    g[0][0] = "S"
    g[N - 1][N - 1] = "F"
    g[N - 1][0] = "T"
    g[0][N - 1] = "T"
    for i in range(18, 26):
        for j in range(5, 25):
            g[i][j] = "L"
    layout = os.path.join(TMP, f"{name}_layout.txt")
    prob = os.path.join(TMP, f"{name}_prob.txt")
    with open(layout, "w") as f:
        f.write("\n".join("".join(r) for r in g))
    with open(prob, "w") as f:
        f.write("0.9\n0.25 0.25 0.25 0.25\n0.25 0.25 0.25 0.25\n-0.05 3 5 -1\n0.99")
    return layout, prob, len(a1), len(a2)


def bench(layout, prob, T, num_runs=200, tag=""):
    t0 = time.time()
    ag = agent_mod.Agent(layout, prob)
    ti = time.time() - t0
    t0 = time.time()
    ag.learn_policy(T)
    tl = time.time() - t0
    info = rollout(ag, layout, prob, num_runs, paired_seed=999)
    print(f"{tag:22s} T={T:4d} init={ti:6.2f}s learn={tl:6.2f}s sweeps={getattr(ag,'sweeps',0):6d} "
          f"score={info['score']:7.3f} fort={info['fort']:.2f} pir={info['pirate']:.2f} "
          f"to={info['timeout']:.2f} tr={info['treasures']:.2f} len={info['len']:.1f}")
    return info


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "budget"
    if mode == "budget":
        for T in [1, 2, 5, 15, 60]:
            for t in ["1", "2", "3"]:
                bench(f"tests/{t}/layout.txt", f"tests/{t}/prob.txt", T, 400, tag=f"test{t}")
            print()
    else:
        rings = [int(v) for v in sys.argv[2:]] or [6, 10, 12]
        for ring in rings:
            layout, prob, n1, n2 = make_big(f"big{ring}", 30, ring)
            print(f"-- ring {ring}: |A1|={n1} |A2|={n2} joint={n1*n2}")
            for T in [60]:
                bench(layout, prob, T, 60, tag=f"big{ring}")
