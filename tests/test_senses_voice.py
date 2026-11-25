import math
import time

import numpy as np
import pytest

from rairos.core import EventBus, Robot
from rairos.senses import Balance, Hearing, Sight
from rairos.senses.balance import SimIMU
from rairos.senses.sight import ColorDetector, MotionDetector, SimCamera
from rairos.voice import PrintTTS, TextSTT, Voice
from rairos.voice.commands import CommandSet


def collect(bus, pattern):
    out = []
    bus.subscribe(pattern, out.append)
    return out


# -- bus --------------------------------------------------------------------
def test_bus_wildcards_and_errors():
    bus = EventBus()
    got = collect(bus, "sight.*")
    bus.subscribe("sight.face", lambda ev: 1 / 0)  # failing handler must not break others
    bus.publish("sight.face", 1)
    bus.publish("hearing.loud", 2)
    assert [e.data for e in got] == [1]
    assert bus.latest("hearing.loud").data == 2


def test_bus_threaded():
    bus = EventBus()
    got = collect(bus, "*")
    bus.start()
    for i in range(50):
        bus.publish("x", i)
    time.sleep(0.2)
    bus.stop()
    assert [e.data for e in got] == list(range(50))


# -- sight ------------------------------------------------------------------
def test_color_detector_finds_red_ball():
    cam = SimCamera()
    frame = cam.read()
    res = ColorDetector("red").process(frame)
    assert res and res["radius"] > 5
    assert -1 <= res["center"][0] <= 1


def test_motion_detector():
    det = MotionDetector()
    a = np.zeros((120, 160, 3), np.uint8)
    b = a.copy()
    b[40:80, 60:100] = 255
    assert det.process(a) is None
    res = det.process(b)
    assert res and res["boxes"]


def test_sight_module_publishes():
    bus = EventBus()
    got = collect(bus, "sight.color")
    s = Sight(bus, {"camera": "sim", "detectors": ["color:red"]})
    s.setup()
    for _ in range(3):
        s.step(0.1)
    assert got and got[0].data["name"] == "red"


# -- hearing ----------------------------------------------------------------
def test_hearing_loud_and_speech():
    bus = EventBus()
    loud = collect(bus, "hearing.loud")
    start, end = collect(bus, "hearing.speech_start"), collect(bus, "hearing.speech_end")
    h = Hearing(bus, {"backend": "sim"})
    rng = np.random.default_rng(0)
    t = 0.0
    quiet = lambda: rng.normal(0, 30, 480).astype(np.int16)  # noqa: E731
    for _ in range(60):
        h.process(quiet(), t); t += 0.03
    tone = (8000 * np.sin(2 * np.pi * 440 * np.arange(480) / 16000)).astype(np.int16)
    for _ in range(20):
        h.process(tone, t); t += 0.03
    for _ in range(40):
        h.process(quiet(), t); t += 0.03
    assert start and end and end[0].data["duration"] > 0.3
    bang = rng.normal(0, 20000, 480).clip(-32768, 32767).astype(np.int16)
    h.process(bang, t)
    assert loud


def test_hearing_mutes_while_speaking():
    bus = EventBus()
    audio = collect(bus, "hearing.audio")
    h = Hearing(bus, {"backend": "sim"})
    h.setup()
    bus.publish("voice.speaking", True)
    h.process(np.zeros(480, np.int16))
    assert not audio
    h.teardown()


# -- balance ----------------------------------------------------------------
def test_balance_estimates_tilt_and_falls():
    bus = EventBus()
    falls = collect(bus, "balance.fall")
    imu = SimIMU()
    b = Balance(bus, {"fall_deg": 30}, imu=imu)
    imu.set_tilt(roll=math.radians(10), pitch=math.radians(-5))
    for _ in range(300):
        b.step(0.01)
    assert b.roll == pytest.approx(math.radians(10), abs=1e-3)
    assert b.pitch == pytest.approx(math.radians(-5), abs=1e-3)
    imu.set_tilt(roll=math.radians(60))
    for _ in range(300):
        b.step(0.01)
    assert falls


# -- voice ------------------------------------------------------------------
def test_command_matching():
    cs = CommandSet()
    hit = []
    cs.add("walk forward", lambda: hit.append("fwd"))
    cs.add("turn {direction}", lambda direction: hit.append(direction))
    m = cs.match("Turn LEFT!")
    assert m and m.slots == {"direction": "left"}
    m = cs.match("walk forwards")  # fuzzy
    assert m and m.command.pattern == "walk forward"
    assert cs.match("make me a sandwich") is None
    assert cs.phrases() == ["walk forward"]


def test_voice_wake_word_flow():
    bus = EventBus()
    cmds = collect(bus, "voice.command")
    tts = PrintTTS()
    v = Voice(bus, {"wake_word": "robot", "wake_timeout": 5}, tts=tts, stt=TextSTT())
    moves = []

    @v.command("walk forward")
    def _():
        moves.append("fwd")
        v.say("ok")

    v.hear_text("walk forward")          # not addressed -> ignored
    assert not moves
    v.hear_text("robot walk forward")    # wake word + command
    v.hear_text("robot")                 # bare wake word ...
    v.hear_text("walk forward")          # ... then the command
    assert moves == ["fwd", "fwd"] and len(cmds) == 2
    assert tts.spoken == ["ok", "ok"]


def test_robot_from_config_runs():
    robot = Robot.from_config({"name": "t", "modules": {
        "sight": {"camera": "sim", "detectors": ["color:red"]},
        "hearing": {"backend": "sim"},
        "balance": {"backend": "sim"},
        "voice": {"tts": "print", "stt": "text"},
        "walker": {"body": "quadruped", "gait": "crawl", "servos": "sim"},
    }})
    seen = collect(robot.bus, "*")
    from rairos.cli import wire_voice_to_walker

    wire_voice_to_walker(robot["voice"], robot["walker"])
    with robot:
        robot["voice"].hear_text("walk forward")
        time.sleep(1.0)
        assert not robot["walker"].gait.idle
    topics = {e.topic for e in seen}
    assert {"sight.color", "hearing.audio", "balance.attitude", "voice.command", "walker.state"} <= topics
