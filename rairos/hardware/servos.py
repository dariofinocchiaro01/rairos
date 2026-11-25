"""Servo drivers.

``PCA9685Servos`` uses Adafruit's ServoKit (the usual 16-channel I2C board on
a Pi). ``SimServos`` just records angles, for testing or for visualisation.
"""
from __future__ import annotations

import logging
from typing import Dict, Mapping, Optional

log = logging.getLogger("rairos.servos")


class ServoChannel:
    """Maps a joint angle (radians, 0 = neutral) to a servo angle (degrees)."""

    def __init__(self, channel: int, offset_deg: float = 90.0, direction: int = 1,
                 min_deg: float = 0.0, max_deg: float = 180.0):
        self.channel = channel
        self.offset_deg = offset_deg
        self.direction = 1 if direction >= 0 else -1
        self.min_deg = min_deg
        self.max_deg = max_deg

    def to_servo_deg(self, joint_rad: float) -> float:
        import math

        deg = self.offset_deg + self.direction * math.degrees(joint_rad)
        return max(self.min_deg, min(self.max_deg, deg))


class ServoDriver:
    def __init__(self, mapping: Optional[Mapping[str, ServoChannel]] = None):
        self.mapping: Dict[str, ServoChannel] = dict(mapping or {})

    def set_joints(self, joints: Mapping[str, float]) -> None:
        """Set joints by name: ``{"FL.coxa": 0.1, ...}`` (radians)."""
        for name, rad in joints.items():
            ch = self.mapping.get(name)
            if ch is None:
                continue
            self.write(ch.channel, ch.to_servo_deg(rad))

    def write(self, channel: int, angle_deg: float) -> None:
        raise NotImplementedError

    def relax(self) -> None:
        """Cut PWM so the servos go limp (safe shutdown)."""

    def close(self) -> None:
        self.relax()


class SimServos(ServoDriver):
    def __init__(self, mapping=None):
        super().__init__(mapping)
        self.angles: Dict[int, float] = {}

    def write(self, channel: int, angle_deg: float) -> None:
        self.angles[channel] = angle_deg


class PCA9685Servos(ServoDriver):
    """One or more PCA9685 boards. Channel N lives on board N // 16
    (a hexapod's 18 servos need two boards, e.g. addresses 0x40 and 0x41)."""

    def __init__(self, mapping=None, addresses=(0x40,), pulse_range=(500, 2500), frequency: int = 50):
        super().__init__(mapping)
        from adafruit_servokit import ServoKit  # pip install rairos[pi]

        self.kits = [ServoKit(channels=16, address=a, frequency=frequency) for a in addresses]
        for kit in self.kits:
            for i in range(16):
                kit.servo[i].set_pulse_width_range(*pulse_range)

    def write(self, channel: int, angle_deg: float) -> None:
        self.kits[channel // 16].servo[channel % 16].angle = angle_deg

    def relax(self) -> None:
        for kit in self.kits:
            for i in range(16):
                kit.servo[i].angle = None


def make_servos(kind: str = "auto", mapping=None, **kw) -> ServoDriver:
    if kind in ("sim", "none"):
        return SimServos(mapping)
    if kind in ("pca9685", "auto"):
        try:
            return PCA9685Servos(mapping, **kw)
        except Exception as exc:  # noqa: BLE001
            if kind == "pca9685":
                raise
            log.warning("PCA9685 unavailable (%s) - using simulated servos", exc)
            return SimServos(mapping)
    raise ValueError(f"unknown servo driver '{kind}'")
