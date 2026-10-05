"""Paired-seed Part A comparison of agent files on the public tests.

usage: python dev/ab_public_a.py RUNS T AGENT_FILE [AGENT_FILE ...]
"""
import importlib.util
import os
import random
import sys
import time

BASE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    "..", "A2-starter-code", "part_a"))
sys.path.insert(0, BASE)
os.chdir(BASE)

import numpy as np  # noqa: E402
from env import TreasureHunt  # noqa: E402


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    runs, T = int(sys.argv[1]), float(sys.argv[2])
    mods = [load(os.path.abspath(os.path.join("..", "..", p)) if not os.path.isabs(p) else p, f"ag{i}")
            for i, p in enumerate(sys.argv[3:])]
    for test in (1, 2, 3):
        layout, prob = f"tests/{test}/layout.txt", f"tests/{test}/prob.txt"
        line = [f"test{test}"]
        for mod in mods:
            ag = mod.Agent(layout, prob)
            t0 = time.time()
            ag.learn_policy(T)
            tl = time.time() - t0
            scores = []
            for r in range(runs):
                random.seed(1000 + r)
                np.random.seed(1000 + r)
                env = TreasureHunt(layout, prob)
                state, total, steps = env.get_state(), 0.0, 0
                while not env.done and steps < 2 * env.N ** 2:
                    state, reward, _ = env.step(ag.get_action(*state))
                    total = reward + env.df * total
                    steps += 1
                scores.append(total)
            s = np.array(scores)
            line.append(f"{s.mean():.3f}+-{s.std() / np.sqrt(len(s)):.3f} (learn {tl:.2f}s)")
        print("  ".join(line), flush=True)


if __name__ == "__main__":
    main()
