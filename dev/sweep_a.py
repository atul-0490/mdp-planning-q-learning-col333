"""Dev-only: paired sweep of the planning discount used by the Part A agent."""
import os
import sys
import time

BASE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    "..", "A2-starter-code", "part_a"))
sys.path.insert(0, BASE)
os.chdir(BASE)

import numpy as np  # noqa: E402
import agent as agent_mod  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_a import rollout  # noqa: E402

SEED = 777


def run(gamma, tests, num_runs, T):
    agent_mod._planning_discount = lambda df, rs: (df if gamma is None else gamma)
    out = {}
    for t in tests:
        layout, prob = f"tests/{t}/layout.txt", f"tests/{t}/prob.txt"
        t0 = time.time()
        ag = agent_mod.Agent(layout, prob)
        ag.learn_policy(T)
        tl = time.time() - t0
        info = rollout(ag, layout, prob, num_runs, paired_seed=SEED)
        info["time"] = tl
        info["sweeps"] = getattr(ag, "sweeps", 0)
        out[t] = info
    return out


if __name__ == "__main__":
    num_runs = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    T = int(sys.argv[2]) if len(sys.argv) > 2 else 60
    tests = sys.argv[3:] or ["1", "2", "3"]
    gammas = [None, 0.995, 0.999, 1.0]
    allres = {}
    for gamma in gammas:
        allres[gamma] = run(gamma, tests, num_runs, T)
    base = allres[None]
    for gamma in gammas:
        res = allres[gamma]
        label = "file-df" if gamma is None else f"{gamma}"
        parts = []
        for t in tests:
            i = res[t]
            d = np.array(i["scores"]) - np.array(base[t]["scores"])
            dm = d.mean()
            ds = d.std() / np.sqrt(len(d)) if d.std() > 0 else 0.0
            parts.append(f"t{t}: {i['score']:6.3f} (d={dm:+.3f}+-{ds:.3f} len {i['len']:5.1f} "
                         f"fort {i['fort']:.2f} tr {i['treasures']:.2f})")
        print(f"gamma={label:8s} " + "  ".join(parts))
