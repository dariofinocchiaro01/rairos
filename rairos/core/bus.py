"""Thread-safe publish/subscribe event bus.

Every module in rAIros talks through the bus, so senses never need to know
who consumes their data. Topics are dot-separated strings, and subscribers
may use a trailing wildcard:  ``"sight.*"`` matches ``"sight.face"``.
"""
from __future__ import annotations

import logging
import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List

log = logging.getLogger("rairos.bus")

Handler = Callable[["Event"], None]


@dataclass(frozen=True)
class Event:
    topic: str
    data: Any = None
    source: str = ""
    stamp: float = field(default_factory=time.monotonic)


def _matches(pattern: str, topic: str) -> bool:
    if pattern == "*" or pattern == topic:
        return True
    if pattern.endswith(".*"):
        prefix = pattern[:-1]  # keep the trailing dot
        return topic.startswith(prefix)
    return False


class EventBus:
    """Dispatches events on a dedicated worker thread.

    Publishing never blocks the caller (a sensor loop), and a slow or failing
    handler cannot crash the publisher.
    """

    def __init__(self, maxsize: int = 1000):
        self._subs: Dict[str, List[Handler]] = {}
        self._lock = threading.RLock()
        self._queue: "queue.Queue[Event | None]" = queue.Queue(maxsize=maxsize)
        self._latest: Dict[str, Event] = {}
        self._thread: threading.Thread | None = None
        self._running = False
        self.dropped = 0

    # -- subscription -----------------------------------------------------
    def subscribe(self, pattern: str, handler: Handler) -> Callable[[], None]:
        with self._lock:
            self._subs.setdefault(pattern, []).append(handler)

        def unsubscribe() -> None:
            with self._lock:
                handlers = self._subs.get(pattern, [])
                if handler in handlers:
                    handlers.remove(handler)

        return unsubscribe

    def on(self, pattern: str) -> Callable[[Handler], Handler]:
        """Decorator form:  ``@bus.on("voice.command")``."""

        def deco(fn: Handler) -> Handler:
            self.subscribe(pattern, fn)
            return fn

        return deco

    # -- publishing -------------------------------------------------------
    def publish(self, topic: str, data: Any = None, source: str = "") -> None:
        ev = Event(topic, data, source)
        with self._lock:
            self._latest[topic] = ev
        if not self._running:
            self._dispatch(ev)  # synchronous mode (tests / scripts)
            return
        try:
            self._queue.put_nowait(ev)
        except queue.Full:
            self.dropped += 1
            log.warning("bus queue full, dropped %s", topic)

    def latest(self, topic: str) -> Event | None:
        """Most recent event on a topic (handy for polling-style code)."""
        with self._lock:
            return self._latest.get(topic)

    # -- lifecycle --------------------------------------------------------
    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._run, name="rairos-bus", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 2.0) -> None:
        if not self._running:
            return
        self._running = False
        self._queue.put(None)
        if self._thread:
            self._thread.join(timeout)

    def _run(self) -> None:
        while True:
            ev = self._queue.get()
            if ev is None:
                break
            self._dispatch(ev)

    def _dispatch(self, ev: Event) -> None:
        with self._lock:
            handlers = [h for p, hs in self._subs.items() if _matches(p, ev.topic) for h in hs]
        for h in handlers:
            try:
                h(ev)
            except Exception:  # noqa: BLE001 - a bad handler must not kill the bus
                log.exception("handler %r failed on %s", h, ev.topic)
