"""Dev-only: N=30 Part A stress with two solid square pirate regions.

usage: python3 dev/stress_block_a.py T side [side ...] [--cap=N] [--runs=N]
"""
import os
import sys
import time

BASE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    "..", "A2-starter-code", "part_a"))
DEV = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
sys.path.insert(0, DEV)
os.chdir(BASE)

import agent as agent_mod  # noqa: E402
from eval_a import rollout  # noqa: E402

TMP = os.path.join(DEV, "tmp")
os.makedirs(TMP, exist_ok=True)


def make_block(side, N=30):
    g = [["W"] * N for _ in range(N)]
    r0 = 8
    for i in range(r0, r0 + side):
        for j in range(1, 1 + side):
            g[i][j] = "!"
        for j in range(N - 1 - side, N - 1):
            g[i][j] = "!"
    g[r0][1] = "1"
    g[r0][N - 1 - side] = "2"
    g[0][0] = "S"
    g[N - 1][N - 1] = "F"
    g[r0 + side // 2][N // 2] = "T"
    g[N - 1][0] = "T"
    name = f"block{side}"
    layout = os.path.join(TMP, f"{name}_layout.txt")
    prob = os.path.join(TMP, f"{name}_prob.txt")
    with open(layout, "w") as f:
        f.write("\n".join("".join(r) for r in g))
    with open(prob, "w") as f:
        f.write("0.9\n0.25 0.25 0.25 0.25\n0.25 0.25 0.25 0.25\n-0.05 3 5 -1\n0.99")
    return layout, prob


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    opts = dict(a[2:].split("=") for a in sys.argv[1:] if a.startswith("--"))
    if "cap" in opts:
        agent_mod._MAX_JOINT_STATES = int(float(opts["cap"]))
    runs = int(opts.get("runs", 100))
    T = int(args[0])
    for side in map(int, args[1:]):
        layout, prob = make_block(side)
        t0 = time.time()
        ag = agent_mod.Agent(layout, prob)
        ti = time.time() - t0
        t0 = time.time()
        ag.learn_policy(T)
        tl = time.time() - t0
        n = side * side
        exact = ag.V is not None
        info = rollout(ag, layout, prob, runs, paired_seed=999)
        print(f"side={side:2d} |A|={n:3d} joint={n*n*ag.nc*4/1e6:7.1f}M exact={exact} "
              f"init={ti:5.2f}s learn={tl:6.2f}s sweeps={getattr(ag, 'sweeps', 0):5d} "
              f"score={info['score']:6.3f}+-{info['sem']:.3f} fort={info['fort']:.2f} "
              f"pir={info['pirate']:.2f} tr={info['treasures']:.2f}", flush=True)
