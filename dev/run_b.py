"""Dev-only: train the Part B agent and score it with run.py's exact metric.

usage: python3 dev/run_b.py [T] [num_runs] [key=value ...]
"""
import os
import sys
import time

BASE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    "..", "A2-starter-code", "part_b"))
sys.path.insert(0, BASE)
os.chdir(BASE)

import numpy as np  # noqa: E402
from env import HighwayEnv  # noqa: E402
if os.environ.get("A2_AGENT"):
    import importlib.util
    _spec = importlib.util.spec_from_file_location("agent", os.environ["A2_AGENT"])
    agent_mod = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(agent_mod)
else:
    import agent as agent_mod  # noqa: E402


def evaluate(ag, num_runs=30, df=0.99, paired_seed=None):
    scores, lens, crashes, speeds = [], [], [], []
    for i in range(num_runs):
        env = HighwayEnv()
        if paired_seed is not None:
            env.reset(seed=paired_seed + i)
        state = env.get_state()
        total, steps, spd = 0.0, 0, 0.0
        crashed = False
        while not env.done:
            a = ag.get_action(*state)
            state, r, done = env.step(a)
            total = r + df * total
            spd += state[0] + 1
            steps += 1
            if done and r < 0:
                crashed = True
        scores.append(total)
        lens.append(steps)
        crashes.append(crashed)
        speeds.append(spd / max(steps, 1))
    n = len(scores)
    return {
        "scores": scores,
        "score": float(np.mean(scores)),
        "sem": float(np.std(scores) / np.sqrt(n)),
        "len": float(np.mean(lens)),
        "crash": float(np.mean(crashes)),
        "speed": float(np.mean(speeds)),
    }


def train(T, df=0.99, **over):
    env = HighwayEnv()
    ag = agent_mod.Agent(env, discount_factor=df)
    for k, v in over.items():
        if not hasattr(ag, k):
            raise SystemExit(f"unknown hyper-parameter {k}")
        setattr(ag, k, type(getattr(ag, k))(v) if not isinstance(v, str) else v)
    ag._setup_encoding()          # overrides may change the state space / tables
    ag._alloc_tables()
    t0 = time.time()
    ag.learn_policy(T)
    dt = time.time() - t0
    return ag, dt


if __name__ == "__main__":
    T = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    runs = int(sys.argv[2]) if len(sys.argv) > 2 else 30
    over = {}
    for arg in sys.argv[3:]:
        k, v = arg.split("=")
        over[k] = float(v) if "." in v else int(v)
    ag, dt = train(T, **over)
    info = evaluate(ag, runs, paired_seed=4242)
    visited = int((ag.cnt.sum(axis=1) > 0).sum())
    print(f"T={T} learn={dt:.1f}s steps={ag.steps_done} eps={ag.episodes} "
          f"visited={visited}/{ag.nS} gamma={ag.gamma}")
    print(f"  score={info['score']:7.3f} +-{info['sem']:.3f} len={info['len']:7.1f} "
          f"crash={info['crash']:.2f} speed={info['speed']:.2f}")
