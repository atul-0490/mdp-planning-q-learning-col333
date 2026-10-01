"""Dev-only: replicate the Gradescope sanity check as closely as possible.

* static scan of both agent.py files for illegal imports and for
  threading/multiprocessing/subprocess usage;
* Part A on tests/3 with T = 60 and Part B with T = 60, both without rendering,
  checking that learn_policy returns inside the alarm and that get_action
  answers for every legal observation.

usage: python3 dev/check_submission.py
"""
import ast
import os
import signal
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
SRC = os.path.join(ROOT, "A2-starter-code")

# everything in requirments.txt plus the standard library
ALLOWED_THIRD_PARTY = {
    "numpy", "PIL", "Pillow", "matplotlib", "cv2", "sklearn", "imageio",
}
BANNED = {"threading", "multiprocessing", "subprocess", "concurrent", "asyncio",
          "socket", "ctypes", "_thread", "torch", "tensorflow", "scipy", "pandas"}


def scan(path):
    problems = []
    with open(path) as fh:
        src = fh.read()
    tree = ast.parse(src, path)
    mods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                mods.add(a.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0 and node.module:
                mods.add(node.module.split(".")[0])
        elif isinstance(node, ast.Call):
            f = node.func
            name = getattr(f, "attr", None) or getattr(f, "id", None)
            if name in ("system", "popen", "fork", "exec", "eval", "compile"):
                problems.append(f"suspicious call {name}()")
    for m in sorted(mods):
        if m in BANNED:
            problems.append(f"banned import {m}")
    std = set(getattr(sys, "stdlib_module_names", ()))
    unknown = {m for m in mods
               if m not in ALLOWED_THIRD_PARTY and m not in std
               and m not in ("env", "agent")}
    for m in sorted(unknown):
        problems.append(f"unknown import {m}")
    print(f"{os.path.relpath(path, ROOT)}: imports={sorted(mods)}")
    return problems


class Timeout(Exception):
    pass


def _handler(signum, frame):
    raise Timeout


def run_part_a(T=60, num_runs=10, test="3"):
    d = os.path.join(SRC, "part_a")
    sys.path.insert(0, d)
    cwd = os.getcwd()
    os.chdir(d)
    try:
        import importlib
        env_mod = importlib.import_module("env")
        agent_mod = importlib.import_module("agent")
        layout = os.path.join("tests", test, "layout.txt")
        prob = os.path.join("tests", test, "prob.txt")
        env = env_mod.TreasureHunt(layout, prob)
        ag = agent_mod.Agent(layout, prob)
        signal.signal(signal.SIGALRM, _handler)
        signal.alarm(T)
        t0 = time.time()
        try:
            ag.learn_policy(T)
        finally:
            signal.alarm(0)
        dt = time.time() - t0
        assert dt < T, f"learn_policy used {dt:.1f}s of {T}s"
        total = 0.0
        for _ in range(num_runs):
            env = env_mod.TreasureHunt(layout, prob)
            cap = 2 * env.N ** 2
            s = env.get_state()
            rew, steps = 0.0, 0
            while not env.done and steps < cap:
                a = ag.get_action(*s)
                assert a in (0, 1, 2, 3), f"illegal action {a!r}"
                s, r, _ = env.step(a)
                rew = r + env.df * rew
                steps += 1
            total += rew
        print(f"part_a test {test}: learn={dt:.2f}s score={total / num_runs:.3f}")
    finally:
        os.chdir(cwd)
        sys.path.remove(d)
        for m in ("env", "agent", "run"):
            sys.modules.pop(m, None)


def run_part_b(T=60, num_runs=10, df=0.99):
    d = os.path.join(SRC, "part_b")
    sys.path.insert(0, d)
    cwd = os.getcwd()
    os.chdir(d)
    try:
        import importlib
        env_mod = importlib.import_module("env")
        agent_mod = importlib.import_module("agent")
        env = env_mod.HighwayEnv()
        ag = agent_mod.Agent(env, discount_factor=df)
        signal.signal(signal.SIGALRM, _handler)
        signal.alarm(T)
        t0 = time.time()
        try:
            ag.learn_policy(T)
        finally:
            signal.alarm(0)
        dt = time.time() - t0
        assert dt < T, f"learn_policy used {dt:.1f}s of {T}s"
        # every legal observation must get a legal action
        for s in range(env.num_speed_states):
            for ln in range(env.num_lanes):
                for k in range(env.num_dist_states ** env.num_lanes):
                    dd = [(k // env.num_dist_states ** i) % env.num_dist_states
                          for i in range(env.num_lanes)]
                    a = ag.get_action(s, ln, dd)
                    assert a in range(env.num_actions), f"illegal action {a!r}"
        total = 0.0
        for _ in range(num_runs):
            e = env_mod.HighwayEnv()
            st = e.get_state()
            rew = 0.0
            while not e.done:
                st, r, _ = e.step(ag.get_action(*st))
                rew = r + df * rew
            total += rew
        print(f"part_b: learn={dt:.2f}s score={total / num_runs:.3f}")
    finally:
        os.chdir(cwd)
        sys.path.remove(d)
        for m in ("env", "agent", "run"):
            sys.modules.pop(m, None)


if __name__ == "__main__":
    problems = []
    for p in ("part_a/agent.py", "part_b/agent.py"):
        problems += scan(os.path.join(SRC, p))
    if problems:
        print("STATIC PROBLEMS:")
        for p in problems:
            print("  -", p)
        raise SystemExit(1)
    print("static scan: clean")
    run_part_a()
    run_part_b()
    print("sanity check: OK")
