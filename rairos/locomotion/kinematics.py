"""Leg and body kinematics for multi-legged robots.

Frames (right-handed, metres, radians):
    body frame:  origin at body centre, x forward, y left, z up
    leg frame:   origin at the coxa (hip yaw) joint, x pointing outward along
                 the leg's mounting direction

Each leg is the classic 3-DOF chain used by most hobby quadrupeds/hexapods:

    coxa  - yaw about z        (0 = pointing straight out along mount angle)
    femur - pitch, 0 = horizontal, positive = up
    tibia - pitch relative to femur, 0 = straight, negative = knee bent
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

import numpy as np

Vec3 = Tuple[float, float, float]


class UnreachableError(ValueError):
    pass


@dataclass
class Leg:
    name: str
    mount: Tuple[float, float]       # (x, y) of the coxa joint on the body
    mount_angle: float               # direction the leg points (rad, 0 = forward)
    coxa: float = 0.03
    femur: float = 0.06
    tibia: float = 0.08

    @property
    def reach(self) -> float:
        return self.coxa + self.femur + self.tibia

    # -- frame changes ------------------------------------------------------
    def to_leg_frame(self, p_body: Sequence[float]) -> np.ndarray:
        c, s = math.cos(self.mount_angle), math.sin(self.mount_angle)
        dx, dy = p_body[0] - self.mount[0], p_body[1] - self.mount[1]
        return np.array([c * dx + s * dy, -s * dx + c * dy, p_body[2]])

    def to_body_frame(self, p_leg: Sequence[float]) -> np.ndarray:
        c, s = math.cos(self.mount_angle), math.sin(self.mount_angle)
        return np.array([self.mount[0] + c * p_leg[0] - s * p_leg[1],
                         self.mount[1] + s * p_leg[0] + c * p_leg[1], p_leg[2]])

    # -- kinematics ---------------------------------------------------------
    def ik(self, foot_body: Sequence[float], clamp: bool = True) -> Tuple[float, float, float]:
        """Foot position (body frame) -> (coxa, femur, tibia) joint angles."""
        x, y, z = self.to_leg_frame(foot_body)
        coxa = math.atan2(y, x)
        r = math.hypot(x, y) - self.coxa
        d = math.hypot(r, z)
        f, t = self.femur, self.tibia
        d_max, d_min = f + t - 1e-6, abs(f - t) + 1e-6
        if not (d_min <= d <= d_max):
            if not clamp:
                raise UnreachableError(f"{self.name}: foot {tuple(foot_body)} out of reach (d={d:.3f})")
            d = min(max(d, d_min), d_max)
        # interior knee angle (law of cosines)
        cos_knee = (f * f + t * t - d * d) / (2 * f * t)
        knee = math.acos(max(-1.0, min(1.0, cos_knee)))
        cos_a = (f * f + d * d - t * t) / (2 * f * d)
        alpha = math.acos(max(-1.0, min(1.0, cos_a)))
        femur = math.atan2(z, r) + alpha       # knee-up configuration
        tibia = knee - math.pi                 # 0 = straight, negative = bent
        return coxa, femur, tibia

    def fk(self, coxa: float, femur: float, tibia: float) -> np.ndarray:
        """Joint angles -> foot position in the body frame."""
        r = self.coxa + self.femur * math.cos(femur) + self.tibia * math.cos(femur + tibia)
        z = self.femur * math.sin(femur) + self.tibia * math.sin(femur + tibia)
        return self.to_body_frame((r * math.cos(coxa), r * math.sin(coxa), z))


@dataclass
class Body:
    """A legged body: its legs and a neutral standing pose."""

    legs: List[Leg]
    height: float = 0.08                       # standing height (body above ground)
    stance_radius: float = 0.10                # horizontal hip->foot distance when standing
    com: Tuple[float, float] = (0.0, 0.0)      # centre of mass (body frame, xy)
    neutral: Dict[str, np.ndarray] = field(default_factory=dict)

    def __post_init__(self):
        if not self.neutral:
            for leg in self.legs:
                self.neutral[leg.name] = leg.to_body_frame((self.stance_radius, 0.0, -self.height))

    @property
    def names(self) -> List[str]:
        return [l.name for l in self.legs]

    def leg(self, name: str) -> Leg:
        for l in self.legs:
            if l.name == name:
                return l
        raise KeyError(name)

    def ik(self, feet: Dict[str, Sequence[float]]) -> Dict[str, float]:
        """Feet (body frame) -> flat joint dict ``{"FL.coxa": rad, ...}``."""
        out: Dict[str, float] = {}
        for leg in self.legs:
            c, f, t = leg.ik(feet[leg.name])
            out[f"{leg.name}.coxa"], out[f"{leg.name}.femur"], out[f"{leg.name}.tibia"] = c, f, t
        return out

    # -- presets --------------------------------------------------------------
    @classmethod
    def quadruped(cls, length: float = 0.20, width: float = 0.10, coxa=0.03, femur=0.06, tibia=0.08,
                  height: float = 0.08, stance_radius: float = 0.07) -> "Body":
        """Spider-style quadruped (legs splayed at 45 deg), e.g. a 12-servo kit."""
        hx, hy = length / 2, width / 2
        spec = [("FL", hx, hy, 45), ("FR", hx, -hy, -45), ("RL", -hx, hy, 135), ("RR", -hx, -hy, -135)]
        legs = [Leg(n, (x, y), math.radians(a), coxa, femur, tibia) for n, x, y, a in spec]
        return cls(legs, height, stance_radius)

    @classmethod
    def hexapod(cls, length: float = 0.20, width: float = 0.12, coxa=0.03, femur=0.06, tibia=0.08,
                height: float = 0.07, stance_radius: float = 0.08) -> "Body":
        """Rectangular hexapod (18 servos)."""
        hx, hy = length / 2, width / 2
        spec = [("L1", hx, hy, 45), ("L2", 0, hy, 90), ("L3", -hx, hy, 135),
                ("R1", hx, -hy, -45), ("R2", 0, -hy, -90), ("R3", -hx, -hy, -135)]
        legs = [Leg(n, (x, y), math.radians(a), coxa, femur, tibia) for n, x, y, a in spec]
        return cls(legs, height, stance_radius)


# ----------------------------------------------------------------------------
# Support polygon / static stability
# ----------------------------------------------------------------------------
def convex_hull(points: Sequence[Sequence[float]]) -> List[Tuple[float, float]]:
    pts = sorted({(float(p[0]), float(p[1])) for p in points})
    if len(pts) <= 2:
        return pts

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]  # counter-clockwise


def stability_margin(support_xy: Sequence[Sequence[float]], com_xy: Sequence[float] = (0.0, 0.0)) -> float:
    """Signed distance from the CoM to the edge of the support polygon.

    > 0: statically stable (CoM inside), value = distance to the nearest edge.
    <= 0: the robot would tip over if it stopped moving (dynamic balance needed).
    """
    hull = convex_hull(support_xy)
    if len(hull) < 3:  # 0-2 feet down: a point or a line can't hold the CoM statically
        if not hull:
            return -math.inf
        if len(hull) == 1:
            return -math.dist(com_xy, hull[0]) - 1e-9
        (x1, y1), (x2, y2) = hull
        ex, ey = x2 - x1, y2 - y1
        t = max(0.0, min(1.0, ((com_xy[0] - x1) * ex + (com_xy[1] - y1) * ey) / (ex * ex + ey * ey)))
        return -math.dist(com_xy, (x1 + t * ex, y1 + t * ey)) - 1e-9
    margin = math.inf
    px, py = com_xy
    for i in range(len(hull)):
        (x1, y1), (x2, y2) = hull[i], hull[(i + 1) % len(hull)]
        ex, ey = x2 - x1, y2 - y1
        # CCW hull: interior is on the left -> positive cross product
        d = (ex * (py - y1) - ey * (px - x1)) / math.hypot(ex, ey)
        margin = min(margin, d)
    return margin
