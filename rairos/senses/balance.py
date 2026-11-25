"""Balance (vestibular sense): IMU attitude estimation.

Not one of the classic five senses, but a walking robot needs it - the dynamic
gait uses it for its balance reflex.

Backends:
    mpu6050 - the ubiquitous I2C accel+gyro (address 0x68) via smbus2
    sim     - a level robot (or whatever tilt you set with ``set_tilt``)

Convention (right-handed, x forward, y left, z up):
    roll  > 0  -> left side up / right side down
    pitch > 0  -> nose down

Published topics:
    balance.attitude  {"roll", "pitch", "roll_rate", "pitch_rate"} (radians, rad/s)
    balance.fall      {"roll", "pitch"} when tilt exceeds ``fall_deg``
"""
from __future__ import annotations

import logging
import math
from typing import Optional, Tuple

from ..core.module import Module

log = logging.getLogger("rairos.balance")

Vec3 = Tuple[float, float, float]


class IMU:
    def open(self): ...
    def read(self) -> Tuple[Vec3, Vec3]:
        """Return (accel m/s^2, gyro rad/s), both in the robot body frame."""
        raise NotImplementedError
    def close(self): ...


class MPU6050(IMU):
    def __init__(self, bus: int = 1, address: int = 0x68):
        self.bus_id, self.address = bus, address

    def open(self):
        from smbus2 import SMBus  # pip install rairos[pi]

        self.bus = SMBus(self.bus_id)
        self.bus.write_byte_data(self.address, 0x6B, 0x00)  # wake up
        self.bus.write_byte_data(self.address, 0x1A, 0x03)  # DLPF ~44 Hz
        self.bus.write_byte_data(self.address, 0x1B, 0x00)  # gyro  +-250 deg/s
        self.bus.write_byte_data(self.address, 0x1C, 0x00)  # accel +-2 g

    def _word(self, data, i):
        v = (data[i] << 8) | data[i + 1]
        return v - 65536 if v > 32767 else v

    def read(self):
        d = self.bus.read_i2c_block_data(self.address, 0x3B, 14)
        g = 9.80665
        acc = tuple(self._word(d, i) / 16384.0 * g for i in (0, 2, 4))
        gyr = tuple(math.radians(self._word(d, i) / 131.0) for i in (8, 10, 12))
        return acc, gyr  # type: ignore[return-value]

    def close(self):
        self.bus.close()


class SimIMU(IMU):
    def __init__(self):
        self.roll = self.pitch = 0.0
        self.roll_rate = self.pitch_rate = 0.0

    def set_tilt(self, roll: float = 0.0, pitch: float = 0.0):
        self.roll, self.pitch = roll, pitch

    def read(self):
        g = 9.80665
        # gravity seen by an accelerometer on a body rotated by roll/pitch
        ax = -g * math.sin(self.pitch)  # nose-down tips x toward the ground
        ay = g * math.sin(self.roll) * math.cos(self.pitch)
        az = g * math.cos(self.roll) * math.cos(self.pitch)
        return (ax, ay, az), (self.roll_rate, self.pitch_rate, 0.0)


class ComplementaryFilter:
    """Fuses gyro (smooth, drifts) and accelerometer (noisy, absolute)."""

    def __init__(self, alpha: float = 0.98):
        self.alpha = alpha
        self.roll = self.pitch = 0.0
        self._init = False

    def update(self, acc: Vec3, gyr: Vec3, dt: float) -> Tuple[float, float]:
        ax, ay, az = acc
        acc_roll = math.atan2(ay, az)
        acc_pitch = math.atan2(-ax, math.hypot(ay, az))
        if not self._init or dt <= 0:
            self.roll, self.pitch, self._init = acc_roll, acc_pitch, True
            return self.roll, self.pitch
        # right-handed: rotation about +x = roll, about +y = nose-down pitch
        self.roll = self.alpha * (self.roll + gyr[0] * dt) + (1 - self.alpha) * acc_roll
        self.pitch = self.alpha * (self.pitch + gyr[1] * dt) + (1 - self.alpha) * acc_pitch
        return self.roll, self.pitch


def make_imu(kind: str = "auto", **kw) -> IMU:
    if kind == "sim":
        return SimIMU()
    try:
        imu = MPU6050(**kw)
        imu.open()
        return imu
    except Exception as exc:  # noqa: BLE001
        if kind != "auto":
            raise
        log.warning("IMU unavailable (%s) - using simulated IMU", exc)
        return SimIMU()


class Balance(Module):
    """Config: backend (auto|mpu6050|sim), i2c_bus, address, alpha, fall_deg, rate_hz."""

    name = "balance"
    rate_hz = 100.0

    def __init__(self, bus=None, config=None, imu: Optional[IMU] = None, **kw):
        super().__init__(bus, config, **kw)
        self.imu = imu
        self.filter = ComplementaryFilter(self.config.get("alpha", 0.98))
        self.fall_rad = math.radians(self.config.get("fall_deg", 45.0))
        self._fallen = False
        self.roll = self.pitch = 0.0

    def setup(self):
        if self.imu is None:
            kind = self.config.get("backend", "auto")
            kw = {} if kind == "sim" else {"bus": self.config.get("i2c_bus", 1),
                                            "address": self.config.get("address", 0x68)}
            self.imu = make_imu(kind, **kw)
        else:
            self.imu.open()

    def step(self, dt):
        acc, gyr = self.imu.read()
        self.roll, self.pitch = self.filter.update(acc, gyr, dt)
        self.publish("balance.attitude", {"roll": self.roll, "pitch": self.pitch,
                                          "roll_rate": gyr[0], "pitch_rate": gyr[1]})
        fallen = max(abs(self.roll), abs(self.pitch)) > self.fall_rad
        if fallen and not self._fallen:
            self.publish("balance.fall", {"roll": self.roll, "pitch": self.pitch})
        self._fallen = fallen

    def teardown(self):
        if self.imu:
            self.imu.close()
