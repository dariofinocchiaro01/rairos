"""Walking gaits: static (always statically stable) and dynamic (CPG-driven).

STATIC gaits keep the centre of mass inside the support polygon at every
instant, so the robot can freeze mid-stride without falling. They are slow
but forgiving: ideal for cheap servos, rough ground and first experiments.

    crawl  (quadruped)  one leg at a time + body sway: before each leg lifts,
                        the body shifts over the triangle of the other three.
    wave   (hexapod)    one leg at a time, 5 feet always down.
    tetrapod (hexapod)  two legs at a time, 4 feet always down.

DYNAMIC gaits accept moments where the CoM is outside the support polygon
(e.g. only two diagonal feet are down) and rely on rhythm and speed to stay
up. Their timing comes from a Central Pattern Generator: one Hopf oscillator
per leg, coupled so they lock into the gait's phase pattern. Changing the
pattern makes the oscillators re-synchronise smoothly, which gives
seamless gait transitions (trot -> pace -> bound) without stopping.

    trot   (quadruped)  diagonal pairs
    pace   (quadruped)  same-side pairs
    bound  (quadruped)  front pair / rear pair
    tripod (hexapod)    alternating tripods (CPG-timed; with 3 feet down it is
                        also statically stable at walking speeds)

Every gait has an optional IMU balance reflex: stance legs are lengthened
or shortened to cancel measured roll/pitch (``set_attitude``).

All positions are body-frame feet positions (see kinematics.py).
"""
from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .kinematics import Body, stability_margin

Feet = Dict[str, np.ndarray]


def _smoothstep(s: float) -> float:
    s = min(1.0, max(0.0, s))
    return s * s * (3 - 2 * s)


def swing_profile(s: float) -> Tuple[float, float]:
    """Cycloid swing: (horizontal progress 0..1, height factor 0..1).

    Both have zero velocity at lift-off and touch-down, so feet don't scuff
    or slam into the ground.
    """
    s = min(1.0, max(0.0, s))
    horiz = s - math.sin(2 * math.pi * s) / (2 * math.pi)
    lift = 0.5 * (1 - math.cos(2 * math.pi * s))
    return horiz, lift


class Gait:
    name = "gait"
    statically_stable = False

    def __init__(self, body: Body, period: float = 1.0, step_height: float = 0.03,
                 max_stride: Optional[float] = None, balance_gain: float = 0.0,
                 balance_damping: float = 0.0, max_balance: float = 0.02):
        self.body = body
        self.period = period
        self.step_height = step_height
        self.max_stride = max_stride if max_stride is not None else 0.8 * body.stance_radius
        self.balance_gain, self.balance_damping, self.max_balance = balance_gain, balance_damping, max_balance
        self.cmd = (0.0, 0.0, 0.0)
        self.pos: Feet = {n: body.neutral[n].astype(float).copy() for n in body.names}
        self.swinging = {n: False for n in body.names}
        self._liftoff: Feet = {}
        self.b = np.zeros(2)               # body sway offset (xy)
        self.attitude = (0.0, 0.0, 0.0, 0.0)  # roll, pitch, roll_rate, pitch_rate
        self.idle = True
        self._halting = False
        self._done: set = set()
        self.phase = 0.0

    # -- commands -------------------------------------------------------------
    def set_command(self, vx: float = 0.0, vy: float = 0.0, wz: float = 0.0) -> None:
        """Body velocity: vx forward m/s, vy left m/s, wz yaw rad/s (CCW)."""
        self.cmd = (float(vx), float(vy), float(wz))
        if any(abs(c) > 1e-9 for c in self.cmd):
            if self.idle:
                self._resume()
            self.idle, self._halting = False, False
            self._done.clear()
        else:
            self.halt()

    def halt(self) -> None:
        """Finish the current steps, plant every foot at neutral, then go idle."""
        self.cmd = (0.0, 0.0, 0.0)
        if not self.idle:
            self._halting = True

    def set_attitude(self, roll: float, pitch: float, roll_rate: float = 0.0, pitch_rate: float = 0.0):
        self.attitude = (roll, pitch, roll_rate, pitch_rate)

    # -- per-leg helpers ------------------------------------------------------
    def stance_time(self) -> float:
        raise NotImplementedError

    def leg_motion(self, name: str) -> Tuple[np.ndarray, np.ndarray]:
        """(ground velocity of the foot in body frame, full stride vector)."""
        vx, vy, wz = self.cmd
        x, y = self.body.neutral[name][:2]
        v = np.array([vx - wz * y, vy + wz * x])
        stride = v * self.stance_time()
        n = float(np.linalg.norm(stride))
        if n > self.max_stride:
            scale = self.max_stride / n
            v, stride = v * scale, stride * scale
        return v, stride

    def _balance_dz(self, name: str) -> float:
        if not self.balance_gain and not self.balance_damping:
            return 0.0
        roll, pitch, rr, pr = self.attitude
        x, y = self.body.neutral[name][:2]
        dz = self.balance_gain * (roll * y - pitch * x) + self.balance_damping * (rr * y - pr * x)
        return max(-self.max_balance, min(self.max_balance, dz))

    # -- subclass hooks -------------------------------------------------------
    def _advance(self, dt: float) -> Dict[str, Tuple[bool, float]]:
        """Advance timing; return {leg: (in_swing, swing_progress)}."""
        raise NotImplementedError

    def _resume(self) -> None:
        pass

    # -- main update ----------------------------------------------------------
    def update(self, dt: float) -> Feet:
        if self.idle:
            self._settle(dt)
            return self.feet()
        states = self._advance(dt)
        for name, (sw, s) in states.items():
            if self._halting and name in self._done and not self.swinging[name]:
                sw = False  # this leg already stepped home: keep it planted
            z0 = self.body.neutral[name][2]
            v, stride = self.leg_motion(name)
            target = self.body.neutral[name][:2] + stride / 2
            if sw and not self.swinging[name]:
                self._liftoff[name] = self.pos[name].copy()
                self.swinging[name] = True
            elif not sw and self.swinging[name]:
                self.pos[name][:2] = target
                self.swinging[name] = False
                if self._halting:
                    self._done.add(name)
            if sw:
                horiz, lift = swing_profile(s)
                start = self._liftoff[name][:2]
                self.pos[name][:2] = start + (target - start) * horiz
                self.pos[name][2] = z0 + self.step_height * lift
            else:
                self.pos[name][:2] -= v * dt
                self.pos[name][2] = z0
        if self._halting and len(self._done) == len(self.pos):
            self.idle, self._halting = True, False
        return self.feet()

    def _settle(self, dt: float) -> None:
        """While idle: ease body sway back to centre, keep feet on the ground."""
        step = 0.05 * dt
        n = float(np.linalg.norm(self.b))
        self.b = np.zeros(2) if n <= step else self.b * (1 - step / n)
        for name in self.pos:
            self.pos[name][2] = self.body.neutral[name][2]

    def feet(self) -> Feet:
        out: Feet = {}
        for name, p in self.pos.items():
            q = p.copy()
            q[:2] -= self.b
            q[2] += self._balance_dz(name)
            out[name] = q
        return out

    def stance_legs(self) -> List[str]:
        return [n for n, sw in self.swinging.items() if not sw]

    def margin(self) -> float:
        """Static stability margin right now (metres; <= 0 means not statically stable)."""
        feet = self.feet()
        return stability_margin([feet[n][:2] for n in self.stance_legs()], self.body.com)


# ----------------------------------------------------------------------------
# Static gaits
# ----------------------------------------------------------------------------
class StaticGait(Gait):
    """Legs (or groups of legs) swing one group at a time, in ``sequence``.

    With ``sway=True`` each group's slot starts with a shift window in which
    all feet are down and the body slides over the centroid of the feet that
    will support it during the coming swing.
    """

    statically_stable = True

    def __init__(self, body: Body, sequence: Sequence[Iterable[str]], period: float = 2.0,
                 shift_frac: float = 0.3, sway: bool = True, sway_gain: float = 1.0, **kw):
        self.sequence = [list(g) for g in sequence]
        missing = set(body.names) - {n for g in self.sequence for n in g}
        if missing:
            raise ValueError(f"legs missing from gait sequence: {missing}")
        self.sway = sway
        self.shift_frac = shift_frac if sway else 0.0
        self.sway_gain = sway_gain
        super().__init__(body, period=period, **kw)
        self._k = -1
        self._b_start = np.zeros(2)

    def stance_time(self) -> float:
        n = len(self.sequence)
        return self.period * (1 - (1 - self.shift_frac) / n)

    def sway_target(self, k: int) -> np.ndarray:
        """Where the body should be while group k swings (centroid of the others)."""
        if not self.sway:
            return np.zeros(2)
        n = len(self.sequence)
        mid = (k + (1 + self.shift_frac) / 2) / n
        pts = []
        for g, group in enumerate(self.sequence):
            if g == k:
                continue
            touchdown = (g + 1) / n
            elapsed = ((mid - touchdown) % 1.0) * self.period
            for name in group:
                v, stride = self.leg_motion(name)
                pts.append(self.body.neutral[name][:2] + stride / 2 - v * elapsed)
        centroid = np.mean(pts, axis=0)
        return self.sway_gain * (centroid - np.asarray(self.body.com))

    def _resume(self):
        n = len(self.sequence)
        self.phase = math.floor(self.phase * n) / n
        self._k = -1

    def _advance(self, dt):
        n = len(self.sequence)
        self.phase = (self.phase + dt / self.period) % 1.0
        q = self.phase * n
        k, s = int(q) % n, q - int(q)
        if k != self._k:
            self._k, self._b_start = k, self.b.copy()
        target = self.sway_target(k)
        if self.shift_frac > 0 and s < self.shift_frac:
            self.b = self._b_start + (target - self._b_start) * _smoothstep(s / self.shift_frac)
            swinging_now = False
        else:
            self.b = target
            swinging_now = True
        prog = (s - self.shift_frac) / (1 - self.shift_frac) if swinging_now else 0.0
        return {name: (swinging_now and name in self.sequence[k], prog) for name in self.body.names}


# ----------------------------------------------------------------------------
# Dynamic gaits (CPG)
# ----------------------------------------------------------------------------
class HopfCPG:
    """Coupled Hopf oscillators (Righetti & Ijspeert style).

    Each oscillator converges to a unit limit cycle; the coupling term
    rotates neighbours' states by the desired phase difference, so the
    network locks onto the requested phase pattern from any start state.
    """

    def __init__(self, offsets: Sequence[float], freq: float = 1.0, alpha: float = 10.0,
                 coupling: float = 1.0):
        self.alpha, self.coupling = alpha, coupling
        self.freq = freq
        self.state = np.array([[math.cos(2 * math.pi * o), math.sin(2 * math.pi * o)] for o in offsets])
        self.set_offsets(offsets)

    def set_offsets(self, offsets: Sequence[float]) -> None:
        o = 2 * math.pi * np.asarray(offsets, float)
        theta = o[:, None] - o[None, :]               # desired phase of i minus j
        self._cos, self._sin = np.cos(theta), np.sin(theta)
        np.fill_diagonal(self._cos, 0.0)
        np.fill_diagonal(self._sin, 0.0)

    def nudge(self, amount: float = 0.05, seed: Optional[int] = None) -> None:
        """Rotate each oscillator by a small random angle.

        A switch whose required shift is exactly half a cycle (trot -> pace)
        starts on an unstable equilibrium of the coupling; real hardware noise
        breaks it, and this does the same deterministically.
        """
        rng = np.random.default_rng(seed)
        a = rng.uniform(-amount, amount, len(self.state)) * 2 * math.pi
        c, s = np.cos(a), np.sin(a)
        x, y = self.state[:, 0].copy(), self.state[:, 1].copy()
        self.state[:, 0], self.state[:, 1] = c * x - s * y, s * x + c * y

    def step(self, dt: float, max_sub: float = 0.002) -> np.ndarray:
        n = max(1, int(math.ceil(dt / max_sub)))
        h = dt / n
        w = 2 * math.pi * self.freq
        for _ in range(n):
            x, y = self.state[:, 0], self.state[:, 1]
            r2 = x * x + y * y
            dx = self.alpha * (1 - r2) * x - w * y + self.coupling * (self._cos @ x - self._sin @ y)
            dy = self.alpha * (1 - r2) * y + w * x + self.coupling * (self._sin @ x + self._cos @ y)
            self.state = self.state + h * np.stack([dx, dy], axis=1)
        return self.phases()

    def phases(self) -> np.ndarray:
        return (np.arctan2(self.state[:, 1], self.state[:, 0]) / (2 * math.pi)) % 1.0


class DynamicGait(Gait):
    """Phase pattern + duty factor, timed by a CPG. Leg phase < duty = stance."""

    def __init__(self, body: Body, offsets: Dict[str, float], duty: float = 0.5, period: float = 0.5,
                 step_height: float = 0.025, coupling: float = 1.0, **kw):
        kw.setdefault("balance_gain", 0.6)
        kw.setdefault("balance_damping", 0.02)
        super().__init__(body, period=period, step_height=step_height, **kw)
        self.duty = duty
        self.offsets = dict(offsets)
        self.cpg = HopfCPG([self.offsets[n] for n in body.names], 1.0 / period, coupling=coupling)

    def stance_time(self) -> float:
        return self.duty * self.period

    def transition_to(self, offsets: Dict[str, float], duty: Optional[float] = None, name: Optional[str] = None):
        """Morph into another phase pattern while walking."""
        self.offsets = dict(offsets)
        self.cpg.set_offsets([self.offsets[n] for n in self.body.names])
        self.cpg.nudge(seed=0)
        if duty is not None:
            self.duty = duty
        if name:
            self.name = name

    def leg_phases(self) -> Dict[str, float]:
        return dict(zip(self.body.names, self.cpg.phases()))

    def _advance(self, dt):
        self.cpg.freq = 1.0 / self.period
        phases = self.cpg.step(dt)
        self.phase = float(phases[0])
        out = {}
        for name, ph in zip(self.body.names, phases):
            sw = ph >= self.duty
            out[name] = (sw, (ph - self.duty) / (1 - self.duty) if sw else 0.0)
        return out


# ----------------------------------------------------------------------------
# Gait library
# ----------------------------------------------------------------------------
QUAD_PATTERNS = {
    "trot": {"FL": 0.0, "RR": 0.0, "FR": 0.5, "RL": 0.5},
    "pace": {"FL": 0.0, "RL": 0.0, "FR": 0.5, "RR": 0.5},
    "bound": {"FL": 0.0, "FR": 0.0, "RL": 0.5, "RR": 0.5},
}
HEX_PATTERNS = {
    "tripod": {"L1": 0.0, "L3": 0.0, "R2": 0.0, "R1": 0.5, "R3": 0.5, "L2": 0.5},
}

STATIC_GAITS = {
    # quadruped lateral-sequence crawl: each swing is preceded by a body shift
    "crawl": dict(sequence=[["RL"], ["FL"], ["RR"], ["FR"]], period=3.0, sway=True,
                  shift_frac=0.4, sway_gain=0.6),  # ~28 mm margin, gentle on servos
    # hexapod: back-to-front waves, one leg at a time per side
    "wave": dict(sequence=[["L3"], ["L2"], ["L1"], ["R3"], ["R2"], ["R1"]], period=3.0, sway=False),
    "tetrapod": dict(sequence=[["L1", "R3"], ["L2", "R2"], ["L3", "R1"]], period=1.8, sway=False),
}
DYNAMIC_GAITS = {
    "trot": dict(offsets=QUAD_PATTERNS["trot"], duty=0.5, period=0.5),
    "pace": dict(offsets=QUAD_PATTERNS["pace"], duty=0.5, period=0.5),
    "bound": dict(offsets=QUAD_PATTERNS["bound"], duty=0.45, period=0.4),
    "tripod": dict(offsets=HEX_PATTERNS["tripod"], duty=0.5, period=0.8),
}


def available_gaits(body: Body) -> List[str]:
    names = set(body.names)
    out = [g for g, p in STATIC_GAITS.items() if {n for grp in p["sequence"] for n in grp} == names]
    out += [g for g, p in DYNAMIC_GAITS.items() if set(p["offsets"]) == names]
    return out


def make_gait(name: str, body: Body, **overrides) -> Gait:
    if name not in STATIC_GAITS and name not in DYNAMIC_GAITS:
        raise KeyError(f"unknown gait '{name}'. Available: {sorted(STATIC_GAITS) + sorted(DYNAMIC_GAITS)}")
    if name not in available_gaits(body):
        raise ValueError(f"gait '{name}' does not fit this body (legs {body.names}); "
                         f"try one of {available_gaits(body)}")
    if name in STATIC_GAITS:
        g: Gait = StaticGait(body, **{**STATIC_GAITS[name], **overrides})
    else:
        g = DynamicGait(body, **{**DYNAMIC_GAITS[name], **overrides})
    g.name = name
    return g
