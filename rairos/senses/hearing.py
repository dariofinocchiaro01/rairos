"""Hearing: microphone capture + audio features.

Hearing owns the microphone and re-publishes raw audio on ``"hearing.audio"``
so other modules (Voice's speech recogniser) can share a single ALSA device.

Audio format everywhere: 16 kHz, mono, int16 - what Vosk and WebRTC-VAD expect.

Published topics:
    hearing.audio         np.int16 chunk (every chunk)
    hearing.level         {"rms": float, "db": float, "pitch_hz": float}  (``level_every`` chunks)
    hearing.loud          {"db": float}            sudden loud sound (clap, bang)
    hearing.speech_start  None                     voice activity began
    hearing.speech_end    {"duration": seconds}
"""
from __future__ import annotations

import logging
import queue
import time
from typing import Optional

import numpy as np

from ..core.module import Module

log = logging.getLogger("rairos.hearing")

SAMPLE_RATE = 16000


# ----------------------------------------------------------------------------
# Microphones
# ----------------------------------------------------------------------------
class Microphone:
    def __init__(self, sample_rate: int = SAMPLE_RATE, chunk: int = 480):
        self.sample_rate, self.chunk = sample_rate, chunk

    def open(self): ...
    def read(self) -> Optional[np.ndarray]:
        """Block until one chunk (np.int16, shape (chunk,)) is available."""
        raise NotImplementedError
    def close(self): ...


class SoundDeviceMic(Microphone):
    """Any ALSA/PortAudio input (USB mic, ReSpeaker HAT, I2S mic...)."""

    def __init__(self, sample_rate=SAMPLE_RATE, chunk=480, device=None):
        super().__init__(sample_rate, chunk)
        self.device = device
        self._q: "queue.Queue[np.ndarray]" = queue.Queue(maxsize=200)

    def open(self):
        import sounddevice as sd  # pip install rairos[hearing]; apt install libportaudio2

        def cb(indata, frames, t, status):
            if status:
                log.debug("mic status: %s", status)
            try:
                self._q.put_nowait(indata[:, 0].copy())
            except queue.Full:
                pass

        self.stream = sd.InputStream(samplerate=self.sample_rate, channels=1, dtype="int16",
                                     blocksize=self.chunk, device=self.device, callback=cb)
        self.stream.start()

    def read(self):
        try:
            return self._q.get(timeout=1.0)
        except queue.Empty:
            return None

    def close(self):
        self.stream.stop()
        self.stream.close()


class SimMicrophone(Microphone):
    """Background noise plus a short 'clap' every few seconds. Real-time paced."""

    def __init__(self, sample_rate=SAMPLE_RATE, chunk=480, clap_every: float = 4.0, noise: float = 60.0):
        super().__init__(sample_rate, chunk)
        self.clap_every, self.noise = clap_every, noise
        self._rng = np.random.default_rng(0)
        self._n = 0
        self._next = time.monotonic()
        self._injected: "queue.Queue[np.ndarray]" = queue.Queue()

    def inject(self, samples: np.ndarray) -> None:
        """Queue arbitrary audio (e.g. a loaded WAV) to be 'heard'."""
        samples = np.asarray(samples, np.int16)
        for i in range(0, len(samples), self.chunk):
            c = samples[i: i + self.chunk]
            self._injected.put(np.pad(c, (0, self.chunk - len(c))))

    def read(self):
        self._next += self.chunk / self.sample_rate
        delay = self._next - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        if not self._injected.empty():
            return self._injected.get()
        chunk = self._rng.normal(0, self.noise, self.chunk)
        t = self._n * self.chunk / self.sample_rate
        self._n += 1
        if self.clap_every and (t % self.clap_every) < self.chunk / self.sample_rate:
            chunk += self._rng.normal(0, 12000, self.chunk)
        return np.clip(chunk, -32768, 32767).astype(np.int16)


def make_microphone(kind: str = "auto", **kw) -> Microphone:
    if kind == "sim":
        return SimMicrophone(**kw)
    try:
        mic = SoundDeviceMic(**kw)
        mic.open()
        return mic
    except Exception as exc:  # noqa: BLE001
        if kind != "auto":
            raise
        log.warning("microphone unavailable (%s) - using simulated microphone", exc)
        mic = SimMicrophone(**kw)
        mic.open()
        return mic


# ----------------------------------------------------------------------------
# Audio features
# ----------------------------------------------------------------------------
def rms_db(chunk: np.ndarray) -> tuple[float, float]:
    x = chunk.astype(np.float32) / 32768.0
    rms = float(np.sqrt(np.mean(x * x)) + 1e-12)
    return rms, 20.0 * np.log10(rms)


def dominant_pitch(chunk: np.ndarray, sample_rate: int = SAMPLE_RATE, fmin=60.0, fmax=4000.0) -> float:
    x = chunk.astype(np.float32) * np.hanning(len(chunk))
    spec = np.abs(np.fft.rfft(x))
    freqs = np.fft.rfftfreq(len(chunk), 1.0 / sample_rate)
    band = (freqs >= fmin) & (freqs <= fmax)
    if not band.any() or spec[band].max() <= 0:
        return 0.0
    return float(freqs[band][np.argmax(spec[band])])


class VoiceActivity:
    """WebRTC VAD when installed, otherwise an adaptive energy gate."""

    def __init__(self, sample_rate=SAMPLE_RATE, aggressiveness: int = 2, margin_db: float = 12.0):
        self.sample_rate = sample_rate
        self.margin_db = margin_db
        self.noise_floor = -60.0
        try:
            import webrtcvad

            self._vad = webrtcvad.Vad(aggressiveness)
        except Exception:  # noqa: BLE001
            self._vad = None

    def is_speech(self, chunk: np.ndarray, db: float) -> bool:
        # track the noise floor slowly (only downwards fast)
        a = 0.02 if db > self.noise_floor else 0.3
        self.noise_floor += a * (db - self.noise_floor)
        n = len(chunk)
        if self._vad is not None and n * 1000 // self.sample_rate in (10, 20, 30):
            return self._vad.is_speech(chunk.tobytes(), self.sample_rate)
        return db > self.noise_floor + self.margin_db


# ----------------------------------------------------------------------------
# The Hearing module
# ----------------------------------------------------------------------------
class Hearing(Module):
    """Config: backend (auto|sounddevice|sim), device, chunk (samples, default 480 = 30 ms),
    loud_db (default -12 dBFS), level_every (chunks), hangover (s of silence that ends speech)."""

    name = "hearing"

    def __init__(self, bus=None, config=None, microphone: Optional[Microphone] = None, **kw):
        super().__init__(bus, config, **kw)
        self.chunk = int(self.config.get("chunk", 480))
        self.rate_hz = SAMPLE_RATE / self.chunk  # loop paced by the blocking read anyway
        self.mic = microphone
        self.vad = VoiceActivity(margin_db=self.config.get("vad_margin_db", 12.0))
        self.loud_db = float(self.config.get("loud_db", -12.0))
        self.level_every = int(self.config.get("level_every", 10))
        self.hangover = float(self.config.get("hangover", 0.6))
        self.muted = False
        self._i = 0
        self._speaking = False
        self._speech_t0 = 0.0
        self._last_voice = 0.0
        self._last_loud = 0.0
        self.db = -120.0

    def setup(self):
        if self.mic is None:
            kind = self.config.get("backend", "auto")
            kw = {"chunk": self.chunk}
            if kind != "sim" and self.config.get("device") is not None:
                kw["device"] = self.config["device"]
            self.mic = make_microphone(kind, **kw)
        else:
            self.mic.open()
        # mute while our own voice is playing so we don't hear ourselves
        self.bus.subscribe("voice.speaking", lambda ev: setattr(self, "muted", bool(ev.data)))

    def step(self, dt):
        chunk = self.mic.read()
        if chunk is None:
            return
        self.process(chunk)

    def process(self, chunk: np.ndarray, now: Optional[float] = None) -> None:
        """Analyse one chunk (public so you can feed audio files in tests)."""
        now = time.monotonic() if now is None else now
        if self.muted:
            return
        self.publish("hearing.audio", chunk)
        rms, db = rms_db(chunk)
        self.db = db
        self._i += 1
        if self._i % self.level_every == 0:
            self.publish("hearing.level", {"rms": rms, "db": db, "pitch_hz": dominant_pitch(chunk)})
        if db >= self.loud_db and now - self._last_loud > 0.3:
            self._last_loud = now
            self.publish("hearing.loud", {"db": db})
        if self.vad.is_speech(chunk, db):
            self._last_voice = now
            if not self._speaking:
                self._speaking, self._speech_t0 = True, now
                self.publish("hearing.speech_start")
        elif self._speaking and now - self._last_voice > self.hangover:
            self._speaking = False
            self.publish("hearing.speech_end", {"duration": self._last_voice - self._speech_t0})

    def teardown(self):
        if self.mic:
            self.mic.close()
