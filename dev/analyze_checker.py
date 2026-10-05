"""Join checker `evaluate` logs with case attributes and summarise.

usage:
  python dev/analyze_checker.py a LOG                # one run, grouped stats
  python dev/analyze_checker.py a BASE_LOG NEW_LOG   # paired per-case comparison
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LINE = re.compile(r"^(suite_\d+-\d+) (\S+(?: \S+)?) score=(\S+) reference=(\S+)")


def load_cases(part):
    cases = {}
    for s in ("suite_001", "suite_002", "suite_003"):
        p = ROOT / "checker" / "model_scores" / f"part_{part}" / f"{s}.json"
        d = json.loads(p.read_text())
        for c, ref in zip(d["cases"], d["scores"]):
            c["ref"] = ref
            cases[c["id"]] = c
    return cases


def load_log(path):
    out = {}
    for line in Path(path).read_text().splitlines():
        m = LINE.match(line)
        if m:
            sc = m.group(3)
            out[m.group(1)] = None if sc == "None" else float(sc)
    return out


def attrs(part, c):
    if part == "b":
        return {"df": c["discount_factor"]}
    p = c["prob"]
    rs, rt, rf, rp = p["rewards"]
    lay = c["layout"]
    return {
        "suite": c["suite"],
        "df": p["discount"],
        "ps": p["ship_success"],
        "Rs": rs, "Rt": rt, "Rf": rf, "Rp": rp,
        "N": len(lay),
        "pattern": int(c["id"].split("-")[1]) % 6,
        "corner": int(c["id"].split("-")[1]) % 4 == 0,
    }


def group(rows, key, val):
    g = defaultdict(list)
    for r in rows:
        g[r[key]].append(val(r))
    return {k: (len(v), sum(v) / len(v), sum(v)) for k, v in sorted(g.items(), key=lambda kv: str(kv[0]))}


def main():
    part = sys.argv[1]
    cases = load_cases(part)
    logs = [load_log(p) for p in sys.argv[2:]]
    ids = [i for i in cases if all(i in L for L in logs)]
    print(f"cases present: {len(ids)}")
    rows = []
    for i in ids:
        r = attrs(part, cases[i])
        r["id"] = i
        r["s"] = [L[i] for L in logs]
        rows.append(r)
    errs = [r["id"] for r in rows if any(x is None for x in r["s"])]
    print("errors:", len(errs), errs[:20])
    rows = [r for r in rows if not any(x is None for x in r["s"])]
    for k, L in enumerate(logs):
        print(f"log{k}: total={sum(r['s'][k] for r in rows):.4f}")
    if len(logs) == 1:
        return
    keys = ["df", "ps", "Rs", "Rt", "Rf", "Rp", "suite", "N", "pattern"] if part == "a" else ["df"]
    d = lambda r: r["s"][1] - r["s"][0]
    better = sum(1 for r in rows if d(r) > 1e-5 * max(1, abs(r["s"][0])))
    worse = sum(1 for r in rows if d(r) < -1e-5 * max(1, abs(r["s"][0])))
    print(f"new better={better} worse={worse} same={len(rows) - better - worse} sum_delta={sum(d(r) for r in rows):.4f}")
    for k in keys:
        print(f"--- by {k}: (n, mean delta, sum delta)")
        for v, (n, m, s) in group(rows, k, d).items():
            print(f"  {k}={v}: n={n} mean={m:+.4f} sum={s:+.3f}")
    rows.sort(key=d)
    print("--- worst 15")
    for r in rows[:15]:
        print(f"  {r['id']} base={r['s'][0]:.4f} new={r['s'][1]:.4f} {({k: r[k] for k in keys})}")
    print("--- best 15")
    for r in rows[-15:]:
        print(f"  {r['id']} base={r['s'][0]:.4f} new={r['s'][1]:.4f} {({k: r[k] for k in keys})}")


if __name__ == "__main__":
    main()
