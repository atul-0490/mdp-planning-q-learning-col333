"""Part B: tabular Q-learning agent for the Highway environment.

Learning is model free: the agent drives the simulator and applies the usual
Q-learning update

    Q(s,a) <- Q(s,a) + alpha(s,a) * (r + gamma * max_b Q(s',b) - Q(s,a))

with an epsilon-greedy behaviour policy and a Robbins-Monro step size
alpha(s,a) = 1/(1+N(s,a))^omega.  Three design choices matter a lot here and
are described in the report:

* State abstraction.  The raw observation (speed, lane, d_1..d_4) has
  4*4*5^4 = 10000 states.  Only the current lane and its two neighbours can be
  reached in one step, so states are aggregated to
  (speed, lane, d_own, d_left, d_right).  That is 3.5x fewer states, hence 3.5x
  more samples per state-action pair, which is what limits the accuracy of the
  collision probabilities that the policy depends on.
* Collision penalty scaling.  A trajectory is scored over ~1000 steps while a
  discount of 0.99 only looks ~100 steps ahead, so an undiscounted-style
  collision cost has to be scaled up to remain visible to the planner.
* Replay.  The simulator produces only ~2.5e4 transitions per second, while a
  vectorised batch of Q-learning updates over stored transitions costs orders
  of magnitude less, so stored experience is replayed continuously.
"""

import os
from time import perf_counter

import numpy as np

ACTION_INCREASE_SPEED = 0
ACTION_DECREASE_SPEED = 1
ACTION_INCREASE_LANE = 2
ACTION_DECREASE_LANE = 3
ACTION_NO_OP = 4

_DEBUG = bool(os.environ.get("A2_DEBUG"))

# The evaluator calls get_action on one agent across many fresh episodes and
# never signals the boundary.  An episode ends at this many steps, or when the
# car dies.  A death is always observed as distance bucket 1 in the occupied
# lane; a fresh spawn (middle lane, observed speed 1) never uses that bucket.
_EPISODE_STEPS = 1000
_START_SPEED_OBS = 1


class Agent:

    def __init__(self, env, discount_factor=0.99):
        self.env = env
        self.df = float(discount_factor)

        self.num_lanes = int(getattr(env, "num_lanes", 4))
        self.num_speeds = int(getattr(env, "num_speed_states", 4))
        self.num_dist = int(getattr(env, "num_dist_states", 5))
        self.nA = int(getattr(env, "num_actions", 5))

        # ---- hyper parameters ---------------------------------------------
        self.coarse = True            # aggregate to (speed, lane, own, left, right)
        self.mirror = True            # exploit the lane-reflection symmetry
        self.use_lane = 0             # keep the lane index in the coarse state
        self.age_levels = 4           # memory feature, 1 disables it
        self.age_mode = 1             # 0: count steps, 1: accumulate own travel
        self.age_unit = 1.0           # travel per memory level (age_mode == 1)
        self.nb_split = 0             # split a neighbour's d==2 by freshness
        self.gamma = self.df
        self.crash_scale = 10.0       # multiplies the (negative) collision reward
        self.omega = 0.8              # Robbins-Monro exponent
        self.q_init = 0.0             # optimistic initialisation
        self.eps_start = 1.0
        self.eps_end = 0.05
        self.eps_frac = 0.6
        self.double = True            # double Q-learning (removes max bias)
        self.chunk = 4096             # env steps between replay bursts
        self.replay_sweeps = 3
        self.replay_alpha = 0.4
        self.replay_batch = 1 << 19
        self.replay_min = 30000
        self.buffer_cap = 8_000_000
        self.final_replay_frac = 0.15
        # Below this budget (seconds) the 4-level memory leaves too few samples
        # per state, and a 2-level memory learns a safer policy.
        self.small_budget = 20.0
        self.small_age_levels = 2

        self._setup_encoding()
        self._alloc_tables()

        self._buf_s = None
        self._n = 0
        self._filled = 0
        self.steps_done = 0
        self.episodes = 0
        self._err = None
        # env.reset(seed) reseeds the global numpy stream, so exploration and
        # replay sampling draw from a generator of their own
        self._rng = (np.random.RandomState() if os.environ.get("A2_B_RNG", "1") == "1"
                     else np.random)

    # ------------------------------------------------------------- encoding

    def _setup_encoding(self):
        nd, nl = self.num_dist, self.num_lanes
        self._nage = max(1, int(self.age_levels))
        self._mirror_act = [ACTION_INCREASE_SPEED, ACTION_DECREASE_SPEED,
                            ACTION_DECREASE_LANE, ACTION_INCREASE_LANE,
                            ACTION_NO_OP][:self.nA]
        self._reset_memory()
        if self.coarse:
            # nd symbols from the simulator, one for "this lane does not exist",
            # and optionally one more that splits the widest bucket by freshness
            self._nd2 = nd + 1 + (1 if self.nb_split else 0)
            # the lane index itself carries no information once the state says
            # which neighbours exist, so by default it is dropped
            self._nlc = ((nl + 1) // 2 if self.mirror else nl) if self.use_lane else 1
            self.nS = (self.num_speeds * self._nlc * nd
                       * self._nd2 * self._nd2 * self._nage)
        else:
            self._block = nd ** nl
            self._pw = [nd ** i for i in range(nl)]
            self._nlc = nl
            self.nS = self.num_speeds * nl * self._block * self._nage

    def _alloc_tables(self):
        self.Q = np.full((self.nS, self.nA), self.q_init, dtype=np.float64)
        self.Qf = self.Q.reshape(-1)
        if self.double:
            self.QB = np.full((self.nS, self.nA), self.q_init, dtype=np.float64)
            self.QBf = self.QB.reshape(-1)
        else:
            self.QB = self.Q
            self.QBf = self.Qf
        self.cnt = np.zeros((self.nS, self.nA), dtype=np.int32)
        self.policy = np.full(self.nS, ACTION_NO_OP, dtype=np.int8)

    def _ordered(self, min_dist):
        """Distances remapped so that larger always means "more room".

        The simulator reports 0 for "no car in this lane at all", which is the
        safest value, and 1..4 for increasing distances.
        """
        nd = self.num_dist
        return [nd if self._clip_d(d) == 0 else self._clip_d(d) for d in min_dist]

    def _reset_memory(self):
        self._last_od = None
        self._acc = [0.0] * self.num_lanes
        self._age = [0] * self.num_lanes
        self._prev_speed = None
        self._prev_lane = None
        self._prev_own = None
        self._ep_steps = 0

    def _new_episode(self, speed, lane, min_dist):
        """True when this observation is the first step of a new eval episode."""
        if self._prev_speed is None:
            return False
        s = self._clip_s(speed)
        ln = int(lane)
        ln = 0 if ln < 0 else (self.num_lanes - 1 if ln >= self.num_lanes else ln)
        if self._ep_steps >= _EPISODE_STEPS:
            return True
        if abs(s - self._prev_speed) > 1 or abs(ln - self._prev_lane) > 1:
            return True
        # Death leaves bucket 1 behind.  The next call is a spawn, and a spawn
        # has no lane in bucket 1.  That pair is a boundary even when the speed
        # and lane only moved by one, which is a legal in-episode step.
        if (self._ep_steps > 0 and s == _START_SPEED_OBS
                and ln == self.num_lanes // 2 and self._prev_own == 1):
            for v in min_dist:
                if self._clip_d(v) == 1:
                    return False
            return True
        return False

    def _observe(self, speed, lane, min_dist):
        """Fold the observation into the agent's memory and encode it.

        Called exactly once per simulator step, both while learning and while
        acting, so that the extra feature means the same thing in both phases.

        The memory measures how long the bucketed gap in each lane has held its
        current value.  A bucket such as d = 2 covers true gaps in [1.67, 5.0),
        which is the difference between "safe at full speed" and "brake now";
        the time spent in the bucket (or, better, the distance travelled since
        entering it) localises the true gap inside it.
        """
        if self._nage > 1:
            od = self._ordered(min_dist)
            last = self._last_od
            step = 0.3 * (self._clip_s(speed) + 1) / self.age_unit
            top = self._nage - 1
            acc, age = self._acc, self._age
            for i in range(self.num_lanes):
                if last is None or od[i] != last[i]:
                    acc[i] = 0.0
                    age[i] = 0
                elif self.age_mode:
                    acc[i] += step
                    v = int(acc[i])
                    age[i] = top if v > top else v
                else:
                    age[i] = age[i] + 1 if age[i] < top else top
            self._last_od = od
        return self._encode(speed, lane, min_dist)

    def _clip_s(self, speed):
        s = int(speed)
        return 0 if s < 0 else (self.num_speeds - 1 if s >= self.num_speeds else s)

    def _encode(self, speed, lane, min_dist):
        """Canonical state index, plus whether the lanes were mirrored."""
        nd, nl = self.num_dist, self.num_lanes
        s = self._clip_s(speed)
        ln = int(lane)
        ln = 0 if ln < 0 else (nl - 1 if ln >= nl else ln)
        d = [self._clip_d(v) for v in min_dist]

        # how long the gap in the current lane has been in its present bucket:
        # localises the true distance inside a wide discretisation bucket
        age = self._age[ln] if self._nage > 1 else 0

        mirrored = False
        if self.mirror and 2 * ln > nl - 1:
            mirrored = True
            ln = nl - 1 - ln
            d = d[::-1]
            if self.nb_split:
                ages = self._age[::-1]
            else:
                ages = self._age
        else:
            ages = self._age

        if self.coarse:
            nd2 = self._nd2
            own = d[ln]
            left = d[ln - 1] if ln - 1 >= 0 else nd
            right = d[ln + 1] if ln + 1 < nl else nd
            if self.nb_split:
                # the widest bucket spans "safe" to "about to be blocked"; for a
                # candidate lane change that distinction is what matters
                thr = self.nb_split
                if left == 2 and ages[ln - 1] >= thr:
                    left = nd + 1
                if right == 2 and ln + 1 < nl and ages[ln + 1] >= thr:
                    right = nd + 1
            base = s * self._nlc + (ln if self.use_lane else 0)
            idx = ((base * nd + own) * nd2 + left) * nd2 + right
        else:
            idx = (s * self._nlc + ln) * self._block
            for i in range(nl):
                idx += d[i] * self._pw[i]
        return idx * self._nage + age, mirrored

    def _clip_d(self, d):
        d = int(d)
        if d < 0:
            return 0
        if d >= self.num_dist:
            return self.num_dist - 1
        return d

    def _decode(self, idx):
        """Inverse of _encode (coarse mode): (speed, lane, own, left, right)."""
        nd, nd2 = self.num_dist, self._nd2
        idx //= self._nage
        right = idx % nd2
        idx //= nd2
        left = idx % nd2
        idx //= nd2
        own = idx % nd
        idx //= nd
        lane = idx % self._nlc
        speed = idx // self._nlc
        return speed, lane, own, left, right

    # ------------------------------------------------------------- learning

    def learn_policy(self, time):
        t0 = perf_counter()
        budget = float(time)
        margin = min(max(0.6, 0.04 * budget), 0.3 * budget)
        deadline = t0 + max(0.1, budget - margin)
        try:
            if (self.steps_done == 0 and budget < self.small_budget
                    and self.age_levels > self.small_age_levels):
                self.age_levels = self.small_age_levels
                self._setup_encoding()
                self._alloc_tables()
            self._train(t0, deadline)
        except BaseException as exc:      # includes run.py's TimeoutException
            self._err = exc
            if _DEBUG:
                import traceback
                traceback.print_exc()
        try:
            self._extract_policy()
            self._reset_memory()
            self._buf_s = self._buf_a = self._buf_r = self._buf_s2 = self._buf_t = None
        except BaseException:
            pass
        return None

    def _alloc_buffer(self):
        cap = self.buffer_cap
        self._buf_s = np.zeros(cap, dtype=np.int32)
        self._buf_a = np.zeros(cap, dtype=np.int8)
        self._buf_r = np.zeros(cap, dtype=np.float32)
        self._buf_s2 = np.zeros(cap, dtype=np.int32)
        self._buf_t = np.zeros(cap, dtype=bool)

    def _train(self, t0, deadline):
        env = self.env
        gamma, omega, nA = self.gamma, self.omega, self.nA
        QA, QB, cnt = self.Q, self.QB, self.cnt
        dbl = self.double
        if self._buf_s is None:
            self._alloc_buffer()
        cap = self.buffer_cap
        collect_end = deadline - self.final_replay_frac * (deadline - t0)
        total = max(1e-9, deadline - t0)
        rng = self._rng

        obs = env.reset()
        self._reset_memory()
        s, mir = self._observe(*obs)
        while True:
            now = perf_counter()
            if now >= collect_end:
                break
            frac = min(1.0, ((now - t0) / total) / self.eps_frac)
            eps = self.eps_start + (self.eps_end - self.eps_start) * frac

            for _ in range(self.chunk):
                if rng.random() < eps:
                    a = int(rng.randint(nA))
                elif dbl:
                    a = int(np.argmax(QA[s] + QB[s]))
                else:
                    a = int(np.argmax(QA[s]))
                obs, r, done = env.step(self._mirror_act[a] if mir else a)
                s2, mir2 = self._observe(*obs)
                # a negative reward can only come from a collision, which is a
                # true terminal; `done` with r >= 0 is the artificial 1000 step
                # cut-off and must still be bootstrapped
                term = r < 0.0
                rl = r * self.crash_scale if term else r

                if dbl and rng.random() < 0.5:
                    Qu, Qe = QB, QA
                else:
                    Qu, Qe = QA, QB
                if term:
                    target = rl
                else:
                    target = rl + gamma * Qe[s2, int(np.argmax(Qu[s2]))]
                n = cnt[s, a] + 1
                cnt[s, a] = n
                Qu[s, a] += (target - Qu[s, a]) / (n ** omega)

                i = self._n
                self._buf_s[i] = s
                self._buf_a[i] = a
                self._buf_r[i] = rl
                self._buf_s2[i] = s2
                self._buf_t[i] = term
                self._n = i + 1 if i + 1 < cap else 0
                if self._filled < cap:
                    self._filled += 1
                self.steps_done += 1

                if done:
                    self.episodes += 1
                    obs = env.reset()
                    self._reset_memory()
                    s, mir = self._observe(*obs)
                else:
                    s, mir = s2, mir2

            if self._filled >= self.replay_min:
                for _ in range(self.replay_sweeps):
                    if perf_counter() >= collect_end:
                        break
                    self._replay()

        while perf_counter() < deadline and self._filled >= 1000:
            self._replay()

    def _replay(self):
        """A vectorised batch of Q-learning updates over stored transitions.

        Samples that share a state-action pair are averaged, so the update is
        the usual Q-learning increment applied to the mean temporal difference
        error of that pair inside the batch.
        """
        n = self._filled
        if n < 100:
            return
        size = min(n, self.replay_batch)
        ids = self._rng.randint(0, n, size=size)
        sb = self._buf_s[ids].astype(np.int64)
        ab = self._buf_a[ids].astype(np.int64)
        rb = self._buf_r[ids].astype(np.float64)
        s2b = self._buf_s2[ids]
        tb = self._buf_t[ids]

        if self.double and self._rng.random() < 0.5:
            Qu, Qe, Quf = self.QB, self.Q, self.QBf
        else:
            Qu, Qe, Quf = self.Q, self.QB, self.Qf
        greedy = np.argmax(Qu[s2b], axis=1)
        boot = Qe[s2b, greedy]
        target = rb + self.gamma * np.where(tb, 0.0, boot)
        flat = sb * self.nA + ab
        delta = target - Quf[flat]
        m = self.nS * self.nA
        num = np.bincount(flat, weights=delta, minlength=m)
        den = np.bincount(flat, minlength=m)
        np.maximum(den, 1, out=den)
        Quf += self.replay_alpha * (num / den)

    # -------------------------------------------------------------- policy

    def _extract_policy(self):
        q = self.Q + self.QB if self.double else self.Q.copy()
        # never recommend an action that was never tried: with an optimistic
        # initialisation its value is pure fiction
        q[self.cnt == 0] = -np.inf
        pol = np.argmax(q, axis=1).astype(np.int8)
        dead = ~np.isfinite(q.max(axis=1))
        minv = int(os.environ.get("A2_B_MINV", "0"))
        if minv:
            dead |= self.cnt.sum(axis=1) < minv
        if os.environ.get("A2_B_HEUR"):
            dead[:] = True
        k = int(os.environ.get("A2_B_K", "0"))
        if k:
            heur = np.array([self._default_action(i) for i in range(self.nS)], dtype=np.int64)
            rows = np.arange(self.nS)
            qh = q[rows, heur]
            ok = ((self.cnt[rows, pol] >= k) & (self.cnt[rows, heur] >= k)
                  & (q[rows, pol] > qh))
            self.policy = np.where(ok, pol, heur).astype(np.int8)
            return
        if dead.any():
            idx = np.nonzero(dead)[0]
            pol[idx] = [self._default_action(int(i)) for i in idx]
        self.policy = pol

    def _default_action(self, state_idx):
        """Reactive default, used only for states with no experience at all."""
        if self.coarse:
            speed, lane, own, left, right = self._decode(state_idx)
        else:
            nd, nl = self.num_dist, self.num_lanes
            base = state_idx // self._nage
            lane = (base // self._block) % nl
            d = [(base // self._pw[i]) % nd for i in range(nl)]
            own = d[lane]
            left = d[lane - 1] if lane - 1 >= 0 else nd
            right = d[lane + 1] if lane + 1 < nl else nd

        def room(v):
            if v == self.num_dist:          # lane does not exist
                return -1
            if v > self.num_dist:           # stale wide bucket (see nb_split)
                return 1
            return self.num_dist + 1 if v == 0 else v

        if room(own) >= 3:
            return ACTION_INCREASE_SPEED
        best, act = room(own), ACTION_DECREASE_SPEED
        if room(right) > best:
            best, act = room(right), ACTION_INCREASE_LANE
        if room(left) > best:
            best, act = room(left), ACTION_DECREASE_LANE
        return act

    # -------------------------------------------------------------- acting

    def get_action(self, speed, lane, min_dist):
        try:
            if self._new_episode(speed, lane, min_dist):
                self._reset_memory()
            idx, mirrored = self._observe(speed, lane, min_dist)
            ln = int(lane)
            ln = 0 if ln < 0 else (self.num_lanes - 1 if ln >= self.num_lanes else ln)
            own = min_dist[ln] if 0 <= ln < len(min_dist) else 0
            self._prev_speed = self._clip_s(speed)
            self._prev_lane = ln
            self._prev_own = self._clip_d(own)
            self._ep_steps += 1
            a = int(self.policy[idx])
            return self._mirror_act[a] if mirrored else a
        except BaseException:
            return ACTION_NO_OP
