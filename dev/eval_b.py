"""Dev-only evaluation harness for Part B.

Reproduces exactly the scoring used by A2-starter-code/part_b/run.py
(`rewards = reward + df * rewards`, i.e. score = sum_t df^(L-t) * r_t)
but without rendering, and over many episodes.

Never part of the submission.
"""
import os
import sys
import time

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "A2-starter-code", "part_b")
sys.path.insert(0, os.path.abspath(BASE))

from env import HighwayEnv  # noqa: E402


def evaluate(policy, num_runs=50, df=0.99, seed_base=None, verbose=False):
    scores, lengths, crashes, speeds = [], [], [], []
    for i in range(num_runs):
        env = HighwayEnv()
        state = env.get_state()
        total = 0.0
        steps = 0
        spd_sum = 0.0
        crashed = False
        while not env.done:
            a = policy(*state)
            state, r, done = env.step(a)
            total = r + df * total
            spd_sum += state[0] + 1
            steps += 1
            if done and r < -1:
                crashed = True
        scores.append(total)
        lengths.append(steps)
        crashes.append(crashed)
        speeds.append(spd_sum / max(steps, 1))
    n = len(scores)
    out = {
        "score": sum(scores) / n,
        "len": sum(lengths) / n,
        "crash_rate": sum(crashes) / n,
        "avg_speed": sum(speeds) / n,
        "min": min(scores),
        "max": max(scores),
    }
    if verbose:
        print(out)
    return out


# ---------------- hand written reference policies ----------------
INC_SPEED, DEC_SPEED, INC_LANE, DEC_LANE, NO_OP = 0, 1, 2, 3, 4


def p_always_fast(speed, lane, d):
    return INC_SPEED


def p_noop(speed, lane, d):
    return NO_OP


def heuristic(speed, lane, d):
    """Greedy: prefer an empty/far lane, otherwise moderate the speed."""
    own = d[lane]
    # lane score: 0 means empty (best), else bigger distance is better
    def val(i):
        return 9 if d[i] == 0 else d[i]

    if own == 1:  # danger in own lane
        cands = []
        if lane + 1 <= 3:
            cands.append((val(lane + 1), INC_LANE))
        if lane - 1 >= 0:
            cands.append((val(lane - 1), DEC_LANE))
        if cands:
            best = max(cands)
            if best[0] >= 3:
                return best[1]
        return DEC_SPEED
    if own == 2:
        cands = []
        if lane + 1 <= 3:
            cands.append((val(lane + 1), INC_LANE))
        if lane - 1 >= 0:
            cands.append((val(lane - 1), DEC_LANE))
        best = max(cands) if cands else (0, NO_OP)
        if best[0] >= 4:
            return best[1]
        return DEC_SPEED if speed >= 2 else NO_OP
    return INC_SPEED


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    for name, pol in [("noop", p_noop), ("always_fast", p_always_fast), ("heuristic", heuristic)]:
        t0 = time.time()
        r = evaluate(pol, num_runs=n)
        print(f"{name:14s} score={r['score']:7.3f} len={r['len']:7.1f} crash={r['crash_rate']:.2f} "
              f"avg_speed={r['avg_speed']:.2f} min={r['min']:7.2f} max={r['max']:7.2f}  ({time.time()-t0:.1f}s)")
