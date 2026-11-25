"""Text-to-speech backends.

    piper     - neural, natural-sounding, fully offline, fast on a Pi 4/5.
                Needs the `piper` binary (pip install piper-tts) and a voice
                model .onnx (https://huggingface.co/rhasspy/piper-voices).
    espeak    - espeak-ng (apt install espeak-ng): robotic but tiny & instant.
    pyttsx3   - if installed.
    print     - writes to the log (simulation / no audio).
"""
from __future__ import annotations

import logging
import shutil
import subprocess
from typing import Optional

log = logging.getLogger("rairos.tts")


class TTS:
    name = "base"

    def say(self, text: str) -> None:
        """Speak and block until finished."""
        raise NotImplementedError


class PrintTTS(TTS):
    name = "print"

    def __init__(self):
        self.spoken: list[str] = []

    def say(self, text):
        self.spoken.append(text)
        log.info("[say] %s", text)
        print(f"🤖 {text}")


class EspeakTTS(TTS):
    name = "espeak"

    def __init__(self, voice: str = "en", speed: int = 160, pitch: int = 40):
        self.exe = shutil.which("espeak-ng") or shutil.which("espeak")
        if not self.exe:
            raise RuntimeError("espeak-ng not found (sudo apt install espeak-ng)")
        self.voice, self.speed, self.pitch = voice, speed, pitch

    def say(self, text):
        subprocess.run([self.exe, "-v", self.voice, "-s", str(self.speed), "-p", str(self.pitch), text],
                       check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


class PiperTTS(TTS):
    name = "piper"

    def __init__(self, model: str, sample_rate: int = 22050, player: Optional[str] = None):
        self.exe = shutil.which("piper")
        if not self.exe:
            raise RuntimeError("piper not found (pip install piper-tts)")
        if not model:
            raise RuntimeError("piper needs a voice model: voice.tts_model: /path/en_US-lessac-medium.onnx")
        self.model, self.sample_rate = model, sample_rate
        self.player = player or shutil.which("aplay")
        if not self.player:
            raise RuntimeError("aplay not found (sudo apt install alsa-utils)")

    def say(self, text):
        piper = subprocess.Popen([self.exe, "--model", self.model, "--output-raw"],
                                 stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        play = subprocess.Popen([self.player, "-q", "-r", str(self.sample_rate), "-f", "S16_LE",
                                 "-t", "raw", "-c", "1", "-"], stdin=piper.stdout)
        piper.stdout.close()  # let piper get SIGPIPE if aplay dies
        piper.communicate(text.encode("utf-8"))
        play.wait()


class Pyttsx3TTS(TTS):
    name = "pyttsx3"

    def __init__(self, rate: int = 170):
        import pyttsx3

        self.engine = pyttsx3.init()
        self.engine.setProperty("rate", rate)

    def say(self, text):
        self.engine.say(text)
        self.engine.runAndWait()


def make_tts(kind: str = "auto", model: Optional[str] = None, **kw) -> TTS:
    import os

    model = os.path.expanduser(model) if model else None
    order = ["piper", "espeak", "pyttsx3", "print"] if kind == "auto" else [kind]
    for k in order:
        try:
            if k == "piper":
                return PiperTTS(model or "", **kw)
            if k == "espeak":
                return EspeakTTS(**kw)
            if k == "pyttsx3":
                return Pyttsx3TTS()
            if k == "print":
                return PrintTTS()
        except Exception as exc:  # noqa: BLE001
            if kind != "auto":
                raise
            log.debug("tts %s unavailable: %s", k, exc)
    return PrintTTS()
