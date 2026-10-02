"""Dev-only: compare Part A planner settings under both scoring conventions.

run.py metric : G = r + df*G           (last reward has weight 1)
PDF metric    : sum_t df^t r_t          (textbook forward discount)

usage: python3 dev/compare_a.py [num_runs] [tests...]
"""
import os
import random
import sys

BASE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    "..", "A2-starter-code", "part_a"))
sys.path.insert(0, BASE)
os.chdir(BASE)

import numpy as np  # noqa: E402
from env import TreasureHunt  # noqa: E402
import agent as agent_mod  # noqa: E402

SEED = 12345


def make_agent(layout, prob, step_scale, gamma):
    orig = agent_mod._planning_discount
    agent_mod._planning_discount = (lambda df, rs: orig(df, rs)) if gamma is None \
        else (lambda df, rs: gamma)
    ag = agent_mod.Agent(layout, prob)
    agent_mod._planning_discount = orig
    # undo the built-in 0.4 scaling, then apply the requested one
    raw_rs = ag.rewards["step"]
    ag.Rs = raw_rs * step_scale if raw_rs < 0 else raw_rs
    ag._solve_relaxed(max_iters=20000)
    ag.learn_policy(60)
    return ag


def rollout(ag, layout, prob, n):
    rev, fwd, forts = [], [], 0
    for r in range(n):
        random.seed(SEED + r)
        np.random.seed(SEED + r)
        env = TreasureHunt(layout, prob)
        s = env.get_state()
        g, f, steps, cap = 0.0, 0.0, 0, 2 * env.N ** 2
        while not env.done and steps < cap:
            s, rew, _ = env.step(ag.get_action(*s))
            g = rew + env.df * g
            f += (env.df ** steps) * rew
            steps += 1
        rev.append(g)
        fwd.append(f)
        forts += env.locations["ship"][0] in env.locations["fort"]
    return np.array(rev), np.array(fwd), forts / n


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    tests = sys.argv[2:] or ["1", "2", "3"]
    configs = [
        ("spec (df, Rs)", 1.0, 0.0),        # gamma=0 -> replaced below by df
        ("current (0.999, 0.4Rs)", 0.4, None),
        ("0.999, Rs", 1.0, 0.999),
        ("0.999, 0.2Rs", 0.2, 0.999),
        ("0.9999, 0.4Rs", 0.4, 0.9999),
    ]
    for t in tests:
        layout, prob = f"tests/{t}/layout.txt", f"tests/{t}/prob.txt"
        df = agent_mod._read_prob_file(prob)[3]
        base = None
        print(f"--- test {t}")
        for name, sc, gm in configs:
            gamma = df if gm == 0.0 else gm
            ag = make_agent(layout, prob, sc, gamma)
            rev, fwd, fort = rollout(ag, layout, prob, n)
            if base is None:
                base = (rev, fwd)
            dr = rev - base[0]
            df_ = fwd - base[1]
            print(f"{name:24s} run.py={rev.mean():6.3f} (d {dr.mean():+.3f}+-{dr.std()/np.sqrt(n):.3f})"
                  f"  fwd={fwd.mean():6.3f} (d {df_.mean():+.3f}+-{df_.std()/np.sqrt(n):.3f})"
                  f"  fort={fort:.3f}")
