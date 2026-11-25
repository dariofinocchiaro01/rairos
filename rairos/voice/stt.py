"""Speech-to-text backends.

    vosk   - offline, streaming, runs well on a Pi (pip install vosk + a model
             from https://alphacephei.com/vosk/models, e.g. vosk-model-small-en-us-0.15).
             Pass ``grammar=[...phrases...]`` to restrict the vocabulary: much more
             accurate for a fixed set of robot commands.
    text   - no audio; you push text with ``feed_text`` (simulation / keyboard).

A recogniser receives int16 16 kHz chunks via ``accept(chunk)`` and returns
``("partial"|"final", text)`` or ``None``.
"""
from __future__ import annotations

import json
import logging
import queue
from typing import Iterable, Optional, Tuple

import numpy as np

log = logging.getLogger("rairos.stt")

Result = Optional[Tuple[str, str]]


class STT:
    name = "base"

    def accept(self, chunk: np.ndarray) -> Result:
        raise NotImplementedError

    def poll(self) -> Result:
        """Non-audio results (e.g. typed text). Default: none."""
        return None

    def reset(self) -> None: ...


class TextSTT(STT):
    name = "text"

    def __init__(self):
        self._q: "queue.Queue[str]" = queue.Queue()

    def feed_text(self, text: str) -> None:
        self._q.put(text)

    def accept(self, chunk):
        return None

    def poll(self):
        try:
            return ("final", self._q.get_nowait())
        except queue.Empty:
            return None


class VoskSTT(STT):
    name = "vosk"

    def __init__(self, model_path: str, sample_rate: int = 16000, grammar: Optional[Iterable[str]] = None):
        import vosk  # pip install vosk

        vosk.SetLogLevel(-1)
        self.model = vosk.Model(model_path)
        self.sample_rate = sample_rate
        self.grammar = list(grammar) if grammar else None
        self.reset()

    def reset(self):
        import vosk

        if self.grammar:
            g = json.dumps(self.grammar + ["[unk]"])
            self.rec = vosk.KaldiRecognizer(self.model, self.sample_rate, g)
        else:
            self.rec = vosk.KaldiRecognizer(self.model, self.sample_rate)
        self._last_partial = ""

    def accept(self, chunk):
        if self.rec.AcceptWaveform(np.asarray(chunk, np.int16).tobytes()):
            text = json.loads(self.rec.Result()).get("text", "").replace("[unk]", "").strip()
            self._last_partial = ""
            return ("final", text) if text else None
        partial = json.loads(self.rec.PartialResult()).get("partial", "")
        if partial and partial != self._last_partial:
            self._last_partial = partial
            return ("partial", partial)
        return None


def make_stt(kind: str = "auto", model_path: Optional[str] = None, grammar=None) -> STT:
    import os

    model_path = os.path.expanduser(model_path) if model_path else None
    if kind in ("vosk", "auto") and model_path:
        try:
            return VoskSTT(model_path, grammar=grammar)
        except Exception as exc:  # noqa: BLE001
            if kind == "vosk":
                raise
            log.warning("vosk unavailable (%s) - falling back to text input", exc)
    elif kind == "vosk":
        raise RuntimeError("vosk needs voice.stt_model: /path/to/vosk-model-small-en-us-0.15")
    return TextSTT()
