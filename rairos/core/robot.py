"""Robot: owns the bus and orchestrates all modules."""
from __future__ import annotations

import logging
import signal
import threading
from typing import Any, Dict, List, Optional

from .bus import EventBus
from .config import load_config
from .module import Module

log = logging.getLogger("rairos.robot")


class Robot:
    def __init__(self, name: str = "rairos", bus: Optional[EventBus] = None):
        self.name = name
        self.bus = bus or EventBus()
        self.modules: Dict[str, Module] = {}
        self._halt = threading.Event()

    def add(self, module: Module) -> Module:
        if module.name in self.modules:
            raise ValueError(f"module '{module.name}' already registered")
        module.bus = self.bus
        self.modules[module.name] = module
        return module

    def __getitem__(self, name: str) -> Module:
        return self.modules[name]

    def start(self) -> None:
        self.bus.start()
        for m in self.modules.values():
            m.start()
        self.bus.publish("robot.started", list(self.modules), source=self.name)

    def stop(self) -> None:
        # stop in reverse order: actuators before senses
        for m in reversed(list(self.modules.values())):
            try:
                m.stop()
            except Exception:  # noqa: BLE001
                log.exception("failed stopping %s", m.name)
        self.bus.publish("robot.stopped", None, source=self.name)
        self.bus.stop()

    def run_forever(self) -> None:
        """Start everything and block until Ctrl-C / SIGTERM."""
        def _sig(*_):
            self._halt.set()

        signal.signal(signal.SIGINT, _sig)
        signal.signal(signal.SIGTERM, _sig)
        self.start()
        try:
            self._halt.wait()
        finally:
            self.stop()

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *exc):
        self.stop()

    # -- build from config --------------------------------------------------
    @classmethod
    def from_config(cls, source: Any) -> "Robot":
        """Build a robot from a YAML file path or dict.

        Example YAML::

            name: spot
            modules:
              sight:   {camera: auto, detectors: [motion, face]}
              hearing: {backend: auto}
              voice:   {stt: vosk, tts: auto, wake_word: robot}
              walker:  {body: quadruped, gait: crawl}
        """
        cfg = load_config(source)
        robot = cls(cfg.get("name", "rairos"))
        from . import registry

        for mod_name, mod_cfg in (cfg.get("modules") or {}).items():
            factory = registry.get(mod_cfg.get("type", mod_name) if mod_cfg else mod_name)
            robot.add(factory(bus=robot.bus, config=mod_cfg or {}))
        return robot

    def describe(self) -> List[str]:
        return [f"{n}: {type(m).__name__} @ {m.rate_hz:g} Hz" for n, m in self.modules.items()]
