"""Base class for every rAIros module (senses, voice, locomotion...)."""
from __future__ import annotations

import logging
import threading
import time
from typing import Any, Dict, Optional

from .bus import EventBus


class Module:
    """A component that runs its own loop at a fixed rate.

    Subclasses override ``setup()``, ``step(dt)`` and ``teardown()``.
    ``rate_hz = 0`` means "no loop" (purely event-driven module).
    """

    name: str = "module"
    rate_hz: float = 10.0

    def __init__(self, bus: Optional[EventBus] = None, config: Optional[Dict[str, Any]] = None, **kwargs):
        self.bus = bus or EventBus()
        self.config: Dict[str, Any] = dict(config or {})
        self.config.update(kwargs)
        self.name = self.config.get("name", self.name)
        self.rate_hz = float(self.config.get("rate_hz", self.rate_hz))
        self.log = logging.getLogger(f"rairos.{self.name}")
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self.running = False

    # -- hooks ------------------------------------------------------------
    def setup(self) -> None:
        """Open hardware, load models."""

    def step(self, dt: float) -> None:
        """One iteration of the module loop."""

    def teardown(self) -> None:
        """Release hardware."""

    # -- helpers ----------------------------------------------------------
    def publish(self, topic: str, data: Any = None) -> None:
        self.bus.publish(topic, data, source=self.name)

    # -- lifecycle --------------------------------------------------------
    def start(self) -> None:
        if self.running:
            return
        self.setup()
        self.running = True
        self._stop.clear()
        if self.rate_hz > 0:
            self._thread = threading.Thread(target=self._loop, name=f"rairos-{self.name}", daemon=True)
            self._thread.start()
        self.log.info("started")

    def stop(self) -> None:
        if not self.running:
            return
        self._stop.set()
        if self._thread and self._thread is not threading.current_thread():
            self._thread.join(timeout=3.0)
        self.running = False
        try:
            self.teardown()
        finally:
            self.log.info("stopped")

    def _loop(self) -> None:
        period = 1.0 / self.rate_hz
        last = time.monotonic()
        next_tick = last
        while not self._stop.is_set():
            now = time.monotonic()
            dt, last = now - last, now
            try:
                self.step(dt)
            except Exception:  # noqa: BLE001
                self.log.exception("step failed")
            next_tick += period
            delay = next_tick - time.monotonic()
            if delay < 0:  # overran: resync instead of spiralling
                next_tick = time.monotonic()
                delay = 0
            self._stop.wait(delay)

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *exc):
        self.stop()
