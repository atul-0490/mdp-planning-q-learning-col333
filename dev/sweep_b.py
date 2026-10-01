"""Dev-only: sweep Part B hyper-parameters.

usage: python3 dev/sweep_b.py T runs [reps] -- "k=v,k=v" "k=v,k=v" ...

`reps` independent training runs are averaged, because the spread between two
training runs of the same configuration is larger than the evaluation noise.
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
from run_b import train, evaluate  # noqa: E402


def parse(spec):
    out = {}
    if not spec:
        return out
    for part in spec.split(","):
        k, v = part.split("=")
        out[k] = float(v) if "." in v else int(v)
    return out


if __name__ == "__main__":
    T = int(sys.argv[1])
    runs = int(sys.argv[2])
    args = sys.argv[3:]
    reps = 1
    if args and args[0].isdigit():
        reps, args = int(args[0]), args[1:]
    if args and args[0] == "--":
        args = args[1:]
    for spec in args:
        over = parse(spec)
        t0 = time.time()
        per_rep, allsc, cr, sp = [], [], [], []
        for k in range(reps):
            np.random.seed(20250 + 977 * k)
            ag, dt = train(T, **over)
            info = evaluate(ag, runs, paired_seed=4242)
            per_rep.append(info["score"])
            allsc += info["scores"]
            cr.append(info["crash"])
            sp.append(info["speed"])
        sem = float(np.std(allsc) / np.sqrt(len(allsc)))
        print(f"{spec:60s} score={np.mean(per_rep):7.3f}+-{sem:.3f} "
              f"reps=[" + " ".join(f"{v:5.2f}" for v in per_rep) + "] "
              f"crash={np.mean(cr):.2f} speed={np.mean(sp):.2f} "
              f"vis={int((ag.cnt.sum(axis=1) > 0).sum())}/{ag.nS} "
              f"({time.time() - t0:.0f}s)")
        sys.stdout.flush()
