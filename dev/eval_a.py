"""Dev-only evaluation harness for Part A.

Reproduces run.py's scoring (`rewards = reward + df*rewards`, episode capped at
2*N^2 steps) without rendering, over many episodes.  Never submitted.

usage: python3 dev/eval_a.py [num_runs] [T] [tests...]
"""
import os
import sys
import time

BASE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    "..", "A2-starter-code", "part_a"))
sys.path.insert(0, BASE)
os.chdir(BASE)

import numpy as np  # noqa: E402
from env import TreasureHunt  # noqa: E402
import agent as agent_mod  # noqa: E402


def build(test, T):
    layout = f"tests/{test}/layout.txt"
    prob = f"tests/{test}/prob.txt"
    t0 = time.time()
    ag = agent_mod.Agent(layout, prob)
    t_init = time.time() - t0
    t0 = time.time()
    ag.learn_policy(T)
    t_learn = time.time() - t0
    return ag, layout, prob, t_init, t_learn


def rollout(ag, layout, prob, num_runs=200, trace=False, paired_seed=None):
    import random as _random
    scores, lens, outcomes, treas = [], [], [], []
    for r in range(num_runs):
        if paired_seed is not None:
            _random.seed(paired_seed + r)
            np.random.seed(paired_seed + r)
        env = TreasureHunt(layout, prob)
        state = env.get_state()
        total, steps = 0.0, 0
        got = 0
        cap = 2 * (env.N ** 2)
        path = []
        while (not env.done) and steps < cap:
            a = ag.get_action(*state)
            if trace:
                path.append((state[0], tuple(state[1]), len(state[2]), a))
            before = len(env.locations["treasure"])
            state, reward, done = env.step(a)
            got += before - len(env.locations["treasure"])
            total = reward + env.df * total
            steps += 1
        scores.append(total)
        lens.append(steps)
        treas.append(got)
        if env.locations["ship"][0] in env.locations["fort"]:
            outcomes.append("fort")
        elif env.done:
            outcomes.append("pirate")
        else:
            outcomes.append("timeout")
        if trace and r == 0:
            for p in path:
                print("   ", p)
    n = num_runs
    return {
        "scores": scores,
        "score": sum(scores) / n,
        "sem": float(np.std(scores) / np.sqrt(n)),
        "len": sum(lens) / n,
        "fort": outcomes.count("fort") / n,
        "pirate": outcomes.count("pirate") / n,
        "timeout": outcomes.count("timeout") / n,
        "treasures": sum(treas) / n,
    }


if __name__ == "__main__":
    num_runs = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    T = int(sys.argv[2]) if len(sys.argv) > 2 else 60
    tests = sys.argv[3:] or ["1", "2", "3"]
    np.random.seed(0)
    for t in tests:
        ag, layout, prob, ti, tl = build(t, T)
        info = rollout(ag, layout, prob, num_runs)
        print(f"test {t}: score={info['score']:7.3f} +-{info['sem']:.3f} "
              f"len={info['len']:6.1f} fort={info['fort']:.2f} pirate={info['pirate']:.2f} "
              f"timeout={info['timeout']:.2f} treasures={info['treasures']:.2f} "
              f"| init={ti:.2f}s learn={tl:.2f}s sweeps={getattr(ag, 'sweeps', 0)} "
              f"gamma={ag.gamma}")
