"""Re-score chosen checker Part A cases with many eval runs, paired across agents.

usage: python dev/deep_a.py RUNS CASE_ID[,CASE_ID...] AGENT_FILE [AGENT_FILE ...]
"""
import importlib.util
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "checker"))
import benchmark as bm  # noqa: E402


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    runs = int(sys.argv[1])
    ids = sys.argv[2].split(",")
    mods = [load(str(Path(p).resolve()), f"ag{i}") for i, p in enumerate(sys.argv[3:])]
    cases = {}
    for s in bm.SUITES:
        d = json.loads((ROOT / "checker/model_scores/part_a" / f"{s}.json").read_text())
        for c in d["cases"]:
            cases[c["id"]] = c
    with tempfile.TemporaryDirectory() as tmp:
        for cid in ids:
            case = cases[cid]
            out = []
            for mod in mods:
                s = []
                for chunk in range(0, runs, 50):
                    c2 = dict(case)
                    c2["seed"] = case["seed"] + 7919 * (chunk + 1)
                    s.append(bm._part_a_score(mod, c2, 0.2, 50, Path(tmp)))
                out.append(np.mean(s))
            print(cid, " ".join(f"{v:.3f}" for v in out), flush=True)


if __name__ == "__main__":
    main()
