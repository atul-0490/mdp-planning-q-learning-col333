"""Dev-only: build submission.zip exactly as the assignment specifies.

Unzipping submission.zip creates a folder `submission/` containing
`part_a/agent.py`, `part_b/agent.py`, `report.txt` and `group.txt`, and nothing
else.

usage: python3 dev/make_submission.py
"""
import os
import zipfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
SRC = os.path.join(ROOT, "A2-starter-code")
OUT = os.path.join(ROOT, "submission.zip")

FILES = [
    (os.path.join(SRC, "part_a", "agent.py"), "submission/part_a/agent.py"),
    (os.path.join(SRC, "part_b", "agent.py"), "submission/part_b/agent.py"),
    (os.path.join(ROOT, "report.txt"), "submission/report.txt"),
    (os.path.join(ROOT, "group.txt"), "submission/group.txt"),
]


def main():
    missing = [src for src, _ in FILES if not os.path.isfile(src)]
    if missing:
        raise SystemExit("missing: " + ", ".join(missing))
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as zf:
        for src, arc in FILES:
            zf.write(src, arc)
    with zipfile.ZipFile(OUT) as zf:
        names = zf.namelist()
    print(f"wrote {OUT} ({os.path.getsize(OUT)} bytes)")
    for n in names:
        print("   ", n)


if __name__ == "__main__":
    main()
