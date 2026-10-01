"""Dev-only: how good can a reactive rule get?  Establishes the reference
frontier that the learned policy should reach (upper bound on achievable
score under the same observation)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
from run_b import evaluate  # noqa: E402

INC_SPEED, DEC_SPEED, INC_LANE, DEC_LANE, NO_OP = 0, 1, 2, 3, 4
NL = 4


def make(switch_at, slow_at, min_room, target_speed=4):
    def pol(speed, lane, d):
        room = [5 if x == 0 else x for x in d]
        own = room[lane]
        best_room, best_a = own, None
        for dl, a in ((-1, DEC_LANE), (1, INC_LANE)):
            l2 = lane + dl
            if 0 <= l2 < NL and room[l2] > best_room:
                best_room, best_a = room[l2], a
        if own <= switch_at and best_a is not None and best_room >= min_room:
            return best_a
        if own <= slow_at:
            return DEC_SPEED
        if speed + 1 < target_speed:
            return INC_SPEED
        if speed + 1 > target_speed:
            return DEC_SPEED
        return INC_SPEED if speed + 1 < target_speed else NO_OP
    return pol


class Wrap:
    def __init__(self, f):
        self.f = f

    def get_action(self, speed, lane, d):
        return self.f(speed, lane, d)


if __name__ == "__main__":
    runs = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    results = []
    for switch_at in (2, 3, 4):
        for slow_at in (1, 2, 3):
            for min_room in (2, 3, 4, 5):
                for tgt in (3, 4):
                    if slow_at > switch_at:
                        continue
                    pol = make(switch_at, slow_at, min_room, tgt)
                    info = evaluate(Wrap(pol), runs, paired_seed=4242)
                    results.append((info["score"], switch_at, slow_at, min_room, tgt, info))
    results.sort(reverse=True)
    for sc, sw, sl, mr, tg, info in results[:15]:
        print(f"switch<={sw} slow<={sl} min_room>={mr} target={tg}: score={sc:7.3f}"
              f"+-{info['sem']:.3f} crash={info['crash']:.2f} speed={info['speed']:.2f} "
              f"len={info['len']:6.1f}")
    print("...")
    for sc, sw, sl, mr, tg, info in results[-3:]:
        print(f"switch<={sw} slow<={sl} min_room>={mr} target={tg}: score={sc:7.3f} "
              f"crash={info['crash']:.2f} speed={info['speed']:.2f}")
