"""Walker: ties a Body, a Gait and a servo driver into a running module.

Bus interface:
    subscribes  walker.cmd       {"vx": m/s, "vy": m/s, "wz": rad/s}
                walker.gait      "crawl" | "trot" | ...
                walker.halt      None
                walker.height    metres
                balance.attitude (from the Balance sense) -> balance reflex
                balance.fall     -> emergency halt
    publishes   walker.state     {"gait", "static", "phase", "cmd", "idle", "margin"}  (5 Hz)
"""
from __future__ import annotations

from typing import Any, Dict, Optional

from ..core.module import Module
from ..hardware.servos import ServoChannel, ServoDriver, make_servos
from .gait import Gait, make_gait
from .kinematics import Body


def make_body(cfg: Dict[str, Any]) -> Body:
    kind = cfg.get("body", "quadruped")
    dims = {k: cfg[k] for k in ("length", "width", "coxa", "femur", "tibia", "height", "stance_radius")
            if k in cfg}
    if kind == "quadruped":
        return Body.quadruped(**dims)
    if kind == "hexapod":
        return Body.hexapod(**dims)
    raise ValueError(f"unknown body '{kind}' (quadruped|hexapod)")


def default_servo_map(body: Body, cfg: Dict[str, Any]) -> Dict[str, ServoChannel]:
    """Channels assigned in leg order: coxa, femur, tibia. Override per joint with
    ``servo_map: {"FL.femur": {channel: 1, offset: 90, direction: -1}}``."""
    custom = cfg.get("servo_map", {}) or {}
    out: Dict[str, ServoChannel] = {}
    ch = 0
    for leg in body.legs:
        for joint in ("coxa", "femur", "tibia"):
            key = f"{leg.name}.{joint}"
            c = custom.get(key, {})
            out[key] = ServoChannel(c.get("channel", ch), c.get("offset", 90.0), c.get("direction", 1),
                                    c.get("min", 0.0), c.get("max", 180.0))
            ch += 1
    return out


class Walker(Module):
    """Config: body (quadruped|hexapod) + dimensions, gait, servos (auto|pca9685|sim),
    servo_addresses (list, one per 16-channel board), servo_map, rate_hz, gait_params."""

    name = "walker"
    rate_hz = 50.0

    def __init__(self, bus=None, config=None, body: Optional[Body] = None,
                 servos: Optional[ServoDriver] = None, **kw):
        super().__init__(bus, config, **kw)
        self.body = body or make_body(self.config)
        default_gait = "crawl" if len(self.body.legs) == 4 else "wave"
        self.gait: Gait = make_gait(self.config.get("gait", default_gait), self.body,
                                    **self.config.get("gait_params", {}))
        self.servos = servos
        self.joints: Dict[str, float] = {}
        self.feet = self.gait.feet()
        self._pending: Optional[str] = None
        self._resume_cmd = (0.0, 0.0, 0.0)
        self._target_h = self.body.height
        self._t_state = 0.0

    # -- public API -----------------------------------------------------------
    def walk(self, vx: float = 0.0, vy: float = 0.0, wz: float = 0.0) -> None:
        if self._pending:
            self._resume_cmd = (vx, vy, wz)
            return
        self.gait.set_command(vx, vy, wz)

    def halt(self) -> None:
        self._resume_cmd = (0.0, 0.0, 0.0)
        self.gait.halt()

    def set_gait(self, name: str, **params) -> None:
        """Switch gait. Dynamic->dynamic morphs live; otherwise we stop, swap, resume."""
        new = make_gait(name, self.body, **{**self.config.get("gait_params", {}), **params})
        from .gait import DynamicGait

        if isinstance(self.gait, DynamicGait) and isinstance(new, DynamicGait) and not self.gait.idle:
            self.gait.transition_to(new.offsets, new.duty, name)
            self.gait.period = new.period
            return
        if self.gait.idle:
            self._swap(new)
        else:
            self._pending, self._pending_gait = name, new
            self._resume_cmd = self.gait.cmd
            self.gait.halt()

    def set_height(self, h: float) -> None:
        self._target_h = float(h)

    def stand(self) -> None:
        self.set_height(self.config.get("height", 0.08 if len(self.body.legs) == 4 else 0.07))

    def sit(self) -> None:
        self.halt()
        self.set_height(0.03)

    # -- module ---------------------------------------------------------------
    def setup(self):
        if self.servos is None:
            kind = self.config.get("servos", "auto")
            addrs = self.config.get("servo_addresses", [0x40] if len(self.body.legs) <= 5 else [0x40, 0x41])
            self.servos = make_servos(kind, default_servo_map(self.body, self.config), addresses=addrs) \
                if kind != "sim" else make_servos("sim", default_servo_map(self.body, self.config))
        self.bus.subscribe("walker.cmd", lambda ev: self.walk(**(ev.data or {})))
        self.bus.subscribe("walker.gait", lambda ev: self.set_gait(ev.data))
        self.bus.subscribe("walker.halt", lambda ev: self.halt())
        self.bus.subscribe("walker.height", lambda ev: self.set_height(ev.data))
        self.bus.subscribe("balance.attitude", self._on_attitude)
        self.bus.subscribe("balance.fall", lambda ev: self.halt())

    def step(self, dt):
        self._update_height(dt)
        self.feet = self.gait.update(dt)
        if self._pending and self.gait.idle:
            self._swap(self._pending_gait)
            self._pending = None
            if any(self._resume_cmd):
                self.gait.set_command(*self._resume_cmd)
        self.joints = self.body.ik(self.feet)
        self.servos.set_joints(self.joints)
        self._t_state += dt
        if self._t_state >= 0.2:
            self._t_state = 0.0
            self.publish("walker.state", self.state())

    def teardown(self):
        if self.servos:
            self.servos.close()

    def state(self) -> Dict[str, Any]:
        return {"gait": self.gait.name, "static": self.gait.statically_stable, "phase": self.gait.phase,
                "cmd": self.gait.cmd, "idle": self.gait.idle, "margin": self.gait.margin(),
                "height": self.body.height}

    # -- internals ------------------------------------------------------------
    def _swap(self, new: Gait) -> None:
        new.attitude = self.gait.attitude
        self.gait = new
        self.log.info("gait -> %s", new.name)

    def _on_attitude(self, ev):
        d = ev.data
        self.gait.set_attitude(d["roll"], d["pitch"], d.get("roll_rate", 0.0), d.get("pitch_rate", 0.0))

    def _update_height(self, dt):
        h = self.body.height
        if abs(h - self._target_h) < 1e-6:
            return
        step = 0.05 * dt
        h = self._target_h if abs(self._target_h - h) <= step else h + step * (1 if self._target_h > h else -1)
        self.body.height = h
        for name in self.body.neutral:
            self.body.neutral[name][2] = -h
