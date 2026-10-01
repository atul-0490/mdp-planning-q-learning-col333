"""Dev-only: micro-profile one Bellman sweep of the Part A agent."""
import cProfile
import io
import os
import pstats
import sys
import time

BASE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    "..", "A2-starter-code", "part_a"))
sys.path.insert(0, BASE)
DEV = os.path.dirname(os.path.abspath(__file__))
os.chdir(BASE)
sys.path.insert(0, DEV)

import numpy as np  # noqa: E402
import agent as agent_mod  # noqa: E402
from stress_a import make_big  # noqa: E402

layout, prob, n1, n2 = make_big("prof", 30, 10)
ag = agent_mod.Agent(layout, prob)
print("nc", ag.nc, "n1", n1, "n2", n2, "elements", n1 * n2 * ag.nc)

t0 = time.time()
ag.learn_policy(8)
print(f"learn 8s -> {time.time()-t0:.2f}s, sweeps={ag.sweeps}")

pr = cProfile.Profile()
pr.enable()
ag.learn_policy(6)
pr.disable()
s = io.StringIO()
pstats.Stats(pr, stream=s).sort_stats("tottime").print_stats(18)
print(s.getvalue())
