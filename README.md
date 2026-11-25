# rAIros

A Python framework for Raspberry Pi robots that is **organised by the senses**.
Every capability is a module that talks over one event bus:

| Package              | What it does                                                    | Hardware it uses (falls back to a simulator)          |
|----------------------|-----------------------------------------------------------------|---------------------------------------------------|
| `rairos.senses.sight`   | camera capture, plus motion, face and colour-blob detection    | Pi Camera (picamera2) or USB webcam (OpenCV)      |
| `rairos.senses.hearing` | microphone capture, loudness, pitch, voice-activity detection, claps | any ALSA mic (sounddevice), with WebRTC-VAD if installed     |
| `rairos.senses.balance` | IMU attitude: roll and pitch, with fall detection               | MPU6050 over I²C (smbus2)                         |
| `rairos.voice`          | text-to-speech, offline speech-to-text, wake word, spoken commands | Piper or espeak-ng, and Vosk                         |
| `rairos.locomotion`     | leg inverse kinematics, plus **static** and **dynamic** walking gaits | PCA9685 servo board(s) (Adafruit ServoKit)        |

Touch, smell and taste are intentionally left out. Balance (the vestibular
sense) is included because the dynamic gait needs it.

Every hardware piece has a simulated backend, so the whole stack runs and tests on a laptop.

```
              ┌───────────── EventBus (pub/sub, threaded) ─────────────┐
 sight.* ◄────┤ Sight     Hearing      Balance       Voice       Walker ├────► servos
 hearing.*    │ camera    microphone   IMU           TTS / STT   gait + IK│
 balance.*    └────────────────────────────────────────────────────────┘
```

## Install

Do this on the Pi, with Raspberry Pi OS Bookworm (64-bit):

```bash
sudo apt install -y python3-picamera2 python3-opencv libportaudio2 espeak-ng alsa-utils i2c-tools
sudo raspi-config nonint do_i2c 0            # enable I2C for the servo board and IMU
python3 -m venv --system-site-packages .venv # system site packages so picamera2/opencv are visible
source .venv/bin/activate
pip install -e ".[all]"
rairos info                                  # shows which backends were found
```

Speech models are separate downloads:

* **Vosk** (speech-to-text): `vosk-model-small-en-us-0.15` from <https://alphacephei.com/vosk/models>
* **Piper** (text-to-speech, optional): e.g. `en_US-lessac-medium.onnx` + `.json` from <https://huggingface.co/rhasspy/piper-voices>

On a laptop, `pip install -e ".[dev]"` and everything runs simulated.

## Quick start

```bash
rairos sim                                    # simulated robot: type "walk forward", "trot gait", "stop"
rairos gait --gait crawl --plot crawl.png     # simulate a gait and plot footfalls + stability
rairos run config/quadruped.yaml              # run a real robot from a config file
rairos say "hello world"
```

```python
from rairos import Robot
from rairos.senses import Sight, Hearing, Balance
from rairos.voice import Voice
from rairos.locomotion import Walker

robot = Robot("rex")
robot.add(Sight(config={"detectors": ["face", "color:red"]}))
robot.add(Hearing())
robot.add(Balance())
voice  = robot.add(Voice(config={"wake_word": "robot", "stt_model": "~/models/vosk-model-small-en-us-0.15"}))
walker = robot.add(Walker(config={"body": "quadruped", "gait": "crawl"}))

@voice.command("walk forward")
def _(): walker.walk(vx=0.04)

@voice.command("turn {direction}")
def _(direction): walker.walk(wz=0.4 if direction == "left" else -0.4)

@robot.bus.on("sight.face")
def _(ev): voice.say("hello human")

robot.run_forever()
```

## Walking gaits

`rairos.locomotion` gives you a 3-DOF leg model (coxa, femur, tibia) with
analytic inverse kinematics, quadruped and hexapod body presets, and two kinds
of gait. Both kinds take a body velocity command `(vx, vy, wz)`, so they can
walk forward, sideways and turn in place.

### Static gaits (`StaticGait`)

The centre of mass stays inside the support polygon **at every instant**, so the
robot can freeze mid-step without falling.

* **crawl** (quadruped). One leg moves at a time. Before each lift there is a
  *body-sway* window: all four feet are down while the body slides over the
  triangle of the three feet that will hold it up. The sway target is predicted
  for the middle of the coming swing. With the default settings the centre of
  mass stays at least about 27 mm inside the support triangle at 4 cm/s.
* **wave** (hexapod): one leg at a time, so five feet are always down.
* **tetrapod** (hexapod): two legs at a time, so four feet are always down.

![crawl](docs/gait_crawl.png)

### Dynamic gaits (`DynamicGait`)

These gaits let the centre of mass leave the support polygon. In a trot only a
diagonal pair is down, and the robot stays up through rhythm and speed. Timing
comes from a **Central Pattern Generator**: one Hopf oscillator per leg, coupled
so that the oscillators lock into the gait's phase pattern. Calling
`walker.set_gait("pace")` while trotting changes the coupling, and the
oscillators re-synchronise in about 1.5 s **without stopping**.

* **trot**, **pace**, **bound** (quadruped); **tripod** (hexapod)
* **Balance reflex**: a PD controller on IMU roll and pitch lengthens or shortens
  the legs to keep the body level. It is on by default for dynamic gaits and can
  be enabled for static ones with `balance_gain`.
* Swing feet follow a cycloid path, so they lift off and touch down with zero
  velocity and don't scuff or slam.

![trot](docs/gait_trot.png)

Switching between a static and a dynamic gait works like this: the walker
finishes its current steps, plants every foot, swaps the gait and then resumes
the last command.

## Event topics

| Topic | Payload |
|---|---|
| `sight.motion` | `{"area", "boxes"}` |
| `sight.face` | `{"faces", "center": (x, y)}`. Centre is normalised to -1..1, with +x to the right and +y up |
| `sight.color` | `{"name", "center", "pixel", "radius", "area"}` |
| `hearing.audio` | `np.int16` chunk (16 kHz mono) |
| `hearing.level` | `{"rms", "db", "pitch_hz"}` |
| `hearing.loud` | `{"db"}` (a clap or bang) |
| `hearing.speech_start` / `hearing.speech_end` | `None` / `{"duration"}` |
| `balance.attitude` | `{"roll", "pitch", "roll_rate", "pitch_rate"}` |
| `balance.fall` | `{"roll", "pitch"}`. The walker halts when it sees this |
| `voice.speaking` | `True` / `False`. Hearing mutes itself while this is True |
| `voice.partial`, `voice.heard` | live and final transcripts |
| `voice.wake`, `voice.command`, `voice.unknown` | the wake word was heard, a command matched, or nothing matched |
| `walker.cmd` ← | `{"vx", "vy", "wz"}` to drive the walker from anywhere |
| `walker.gait` ←, `walker.halt` ←, `walker.height` ← | control topics |
| `walker.state` | `{"gait", "static", "phase", "cmd", "idle", "margin", "height"}` at 5 Hz |

## Hardware notes

* **Servos**: a PCA9685 board at 0x40. A hexapod's 18 servos need a second
  board at 0x41 (bridge the A0 pad). Power the servos from a separate 5–6 V
  supply rated at several amps, **never** from the Pi's 5 V pin.
* **Calibration**: the joint angle 0 is defined as the coxa pointing straight
  out, the femur horizontal and the tibia straight. Use `servo_map` in the YAML
  to set each joint's `offset` (the servo's degrees at joint angle 0) and its
  `direction` (`-1` for a mirrored servo).
* **IMU**: an MPU6050 on I²C bus 1 at 0x68. Mount it flat with x pointing
  forward. The conventions are roll > 0 when the left side is up, and
  pitch > 0 when the nose is down.
* **Audio**: a USB mic plus a speaker, or a ReSpeaker HAT. Set
  `hearing.device` if the default input isn't the right one.

## Extending

Subclass `rairos.Module`, implement `setup()`, `step(dt)` and `teardown()`,
then `registry.register("name", Cls)` to make it usable from YAML.
`examples/custom_module.py` shows how.

## Tests

```bash
pytest          # 36 tests: IK round-trips, gait stability, CPG locking, senses, voice, the full robot


I wrote this while disabled and in wheelchair but I had the idea before the incident and thought this needed to exist so armed with claude code and a bit of patience I generated this 
