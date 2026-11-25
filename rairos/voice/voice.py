"""Voice: speak, listen, wake word and spoken commands.

Usage::

    voice = Voice(config={"wake_word": "robot", "stt_model": "models/vosk-small-en"})

    @voice.command("walk forward")
    def _():
        walker.walk(vx=0.05)

    @voice.command("turn {direction}")
    def _(direction):
        walker.walk(wz=0.5 if direction == "left" else -0.5)

    voice.say("Hello, I am online")

Audio comes from the Hearing module ("hearing.audio"), so the mic is shared.
Set ``standalone_mic: true`` to let Voice open its own microphone instead.

Published topics:
    voice.speaking   True/False         (Hearing mutes itself while True)
    voice.partial    "walk for..."      live transcription
    voice.heard      "walk forward"     every final transcript
    voice.wake       None               wake word detected
    voice.command    {"pattern", "text", "slots", "score"}
    voice.unknown    "text"             heard after wake word but no command matched
"""
from __future__ import annotations

import queue
import threading
import time
from typing import Callable, Optional

import numpy as np

from ..core.module import Module
from .commands import CommandSet, normalise
from .stt import STT, TextSTT, make_stt
from .tts import TTS, make_tts


class Voice(Module):
    """Config:
        tts: auto|piper|espeak|pyttsx3|print     tts_model: piper .onnx path
        stt: auto|vosk|text                      stt_model: vosk model dir
        wake_word: "robot" (None = always listening)
        wake_timeout: seconds to wait for a command after the bare wake word
        use_grammar: restrict Vosk to registered command phrases (default False)
        standalone_mic: open own microphone instead of using Hearing
    """

    name = "voice"
    rate_hz = 50.0

    def __init__(self, bus=None, config=None, tts: Optional[TTS] = None, stt: Optional[STT] = None, **kw):
        super().__init__(bus, config, **kw)
        self.tts = tts
        self.stt = stt
        self.commands = CommandSet(self.config.get("fuzzy_cutoff", 0.75))
        ww = self.config.get("wake_word")
        self.wake_word = normalise(ww) if ww else None
        self.wake_timeout = float(self.config.get("wake_timeout", 5.0))
        self._awake_until = 0.0
        self._audio: "queue.Queue[np.ndarray]" = queue.Queue(maxsize=500)
        self._say_q: "queue.Queue[Optional[str]]" = queue.Queue()
        self._speaker: Optional[threading.Thread] = None
        self.speaking = False
        self._mic = None
        self._unsub = None

    # -- public API -----------------------------------------------------------
    def command(self, *patterns: str) -> Callable:
        """Decorator registering a handler for one or more phrases."""

        def deco(fn):
            for p in patterns:
                self.commands.add(p, fn)
            return fn

        return deco

    def say(self, text: str, wait: bool = False) -> None:
        """Queue speech (non-blocking by default)."""
        if self.running:
            self._say_q.put(text)
            if wait:
                self._say_q.join()
        else:  # not started: speak inline
            self._speak(text)

    def hear_text(self, text: str) -> None:
        """Inject a transcript as if it had been heard (testing, keyboard control)."""
        self._handle_final(text)

    # -- lifecycle ------------------------------------------------------------
    def setup(self):
        if self.tts is None:
            self.tts = make_tts(self.config.get("tts", "auto"), model=self.config.get("tts_model"))
        if self.stt is None:
            grammar = self.commands.phrases() if self.config.get("use_grammar") else None
            if grammar and self.wake_word:
                grammar = [self.wake_word] + [f"{self.wake_word} {g}" for g in grammar] + grammar
            self.stt = make_stt(self.config.get("stt", "auto"), self.config.get("stt_model"), grammar)
        self.log.info("tts=%s stt=%s wake_word=%s", self.tts.name, self.stt.name, self.wake_word)

        if self.config.get("standalone_mic"):
            from ..senses.hearing import make_microphone

            self._mic = make_microphone(self.config.get("mic", "auto"))
            threading.Thread(target=self._mic_loop, daemon=True, name="rairos-voice-mic").start()
        else:
            self._unsub = self.bus.subscribe("hearing.audio", self._on_audio)

        self._speaker = threading.Thread(target=self._speaker_loop, daemon=True, name="rairos-voice-tts")
        self._speaker.start()

    def step(self, dt):
        if not isinstance(self.stt, TextSTT):
            while True:
                try:
                    chunk = self._audio.get_nowait()
                except queue.Empty:
                    break
                if self.speaking:
                    continue
                self._handle_result(self.stt.accept(chunk))
        self._handle_result(self.stt.poll())

    def teardown(self):
        self._say_q.put(None)
        if self._unsub:
            self._unsub()
        if self._mic:
            self._mic.close()

    # -- internals ------------------------------------------------------------
    def _on_audio(self, ev):
        try:
            self._audio.put_nowait(ev.data)
        except queue.Full:
            pass

    def _mic_loop(self):
        while not self._stop.is_set():
            chunk = self._mic.read()
            if chunk is not None:
                try:
                    self._audio.put_nowait(chunk)
                except queue.Full:
                    pass

    def _speaker_loop(self):
        while True:
            text = self._say_q.get()
            try:
                if text is None:
                    return
                self._speak(text)
            finally:
                self._say_q.task_done()

    def _speak(self, text: str):
        self.speaking = True
        self.publish("voice.speaking", True)
        try:
            self.tts.say(text)
        except Exception:  # noqa: BLE001
            self.log.exception("tts failed")
        finally:
            time.sleep(0.15)  # let room echo die before listening again
            self.speaking = False
            self.publish("voice.speaking", False)
            if self.stt:
                self.stt.reset()

    def _handle_result(self, result):
        if not result:
            return
        kind, text = result
        if kind == "partial":
            self.publish("voice.partial", text)
        else:
            self._handle_final(text)

    def _handle_final(self, text: str):
        text = normalise(text)
        if not text:
            return
        self.publish("voice.heard", text)
        now = time.monotonic()
        if self.wake_word:
            if text.startswith(self.wake_word):
                text = text[len(self.wake_word):].strip()
                self.publish("voice.wake")
                if not text:  # bare wake word -> wait for the command
                    self._awake_until = now + self.wake_timeout
                    return
            elif now <= self._awake_until:
                pass  # follow-up utterance after a bare wake word
            else:
                return  # not addressed to us
            self._awake_until = 0.0
        self.dispatch(text)

    def dispatch(self, text: str) -> bool:
        m = self.commands.match(text)
        if m is None:
            self.publish("voice.unknown", text)
            return False
        self.publish("voice.command", {"pattern": m.command.pattern, "text": text,
                                       "slots": m.slots, "score": m.score})
        try:
            m.command.handler(**m.slots)
        except Exception:  # noqa: BLE001
            self.log.exception("command handler for '%s' failed", m.command.pattern)
        return True
