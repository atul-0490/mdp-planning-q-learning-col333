"""Dev-only: inspect what the Part B agent learned and how it crashes."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
from run_b import train, evaluate  # noqa: E402
from env import HighwayEnv  # noqa: E402

ANAMES = ["inc_spd", "dec_spd", "inc_lane", "dec_lane", "no_op"]


def qsum(ag):
    return ag.Q + ag.QB if ag.double else ag.Q


def show_policy(ag):
    Q = qsum(ag)
    print("\npolicy / Q for lane 1, other lanes clear (d=4), by memory level:")
    for speed in range(ag.num_speeds):
        for down in range(ag.num_dist):
            for age in range(ag._nage):
                ag._age = [age] * ag.num_lanes
                d = [4, down, 4, 4]
                idx, mir = ag._encode(speed, 1, d)
                q = Q[idx]
                a = int(ag.policy[idx])
                print(f"  speed={speed+1} d_own={down} age={age} "
                      f"n={ag.cnt[idx].sum():6d} -> "
                      f"{ANAMES[ag._mirror_act[a] if mir else a]:9s} Q=[" +
                      " ".join(f"{v:7.2f}" for v in q) + "]")
    print("\npolicy for lane 1, own lane blocked (d=1), neighbours varied (age=0):")
    ag._age = [0] * ag.num_lanes
    for dl in range(5):
        for dr in range(5):
            d = [dl, 1, dr, 4]
            idx, mir = ag._encode(2, 1, d)
            q = Q[idx]
            a = int(ag.policy[idx])
            print(f"  d_left={dl} d_right={dr} n={ag.cnt[idx].sum():6d} -> "
                  f"{ANAMES[ag._mirror_act[a] if mir else a]:9s} Q=[" +
                  " ".join(f"{v:7.2f}" for v in q) + "]")


def crash_trace(ag, n_eps=4, tail=14):
    Q = qsum(ag)
    for e in range(n_eps):
        env = HighwayEnv()
        env.reset(seed=1000 + e)
        ag._reset_memory()
        state = env.get_state()
        hist = []
        while not env.done:
            a = ag.get_action(*state)
            idx, _ = ag._encode(*state)
            hist.append((state[0] + 1, state[1], list(state[2]), ANAMES[a],
                         list(ag._age), ag.cnt[idx].sum(), Q[idx].copy()))
            state, r, done = env.step(a)
        print(f"\nepisode {e}: steps={env.steps} last reward={r}")
        for h in hist[-tail:]:
            print(f"   spd={h[0]} lane={h[1]} d={h[2]} age={h[4]} -> {h[3]:9s} "
                  f"n={h[5]:5d} Q=[" + " ".join(f"{v:6.2f}" for v in h[6]) + "]")


if __name__ == "__main__":
    T = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    over = {}
    for arg in sys.argv[2:]:
        k, v = arg.split("=")
        over[k] = float(v) if "." in v else int(v)
    ag, dt = train(T, **over)
    info = evaluate(ag, 40, paired_seed=4242)
    print(f"score={info['score']:.3f} crash={info['crash']:.2f} speed={info['speed']:.2f} "
          f"len={info['len']:.0f} steps={ag.steps_done}")
    show_policy(ag)
    crash_trace(ag)
