"""Print a checker case and one traced episode per agent.

usage: python dev/trace_a.py CASE_ID SEED AGENT_FILE [AGENT_FILE ...]
"""
import importlib.util
import json
import random
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "checker"))
import benchmark as bm  # noqa: E402


def main():
    cid, seed = sys.argv[1], int(sys.argv[2])
    case = None
    for s in bm.SUITES:
        d = json.loads((ROOT / "checker/model_scores/part_a" / f"{s}.json").read_text())
        for c in d["cases"]:
            if c["id"] == cid:
                case = c
    print("\n".join(case["layout"]))
    print(json.dumps(case["prob"]))
    with tempfile.TemporaryDirectory() as tmp:
        lp, pp = bm._write_part_a_files(case, Path(tmp))
        for i, path in enumerate(sys.argv[3:]):
            spec = importlib.util.spec_from_file_location(f"ag{i}", str(Path(path).resolve()))
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            ag = mod.Agent(str(lp), str(pp))
            ag.learn_policy(0.2)
            random.seed(seed)
            np.random.seed(seed)
            env = bm._TreasureHunt(str(lp), str(pp))
            st, rews, steps = env.get_state(), [], 0
            path_s = []
            while not env.done and steps < 2 * env.N ** 2:
                a = ag.get_action(*st)
                path_s.append(f"{st[0]}{'UDLR'[a]}")
                st, r, _ = env.step(a)
                rews.append(r)
                steps += 1
            tot = 0.0
            for r in reversed(rews):
                tot = tot * env.df + r
            print(f"agent{i}: score={tot:.3f} L={steps} end={st[0]} treasures_left={len(st[2])}")
            print("  " + " ".join(path_s[:80]))


if __name__ == "__main__":
    main()
