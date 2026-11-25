"""Hearing + sight reflexes: clap to start/stop walking, greet faces.

    python examples/clap_and_look.py
"""
import time

from rairos import Robot
from rairos.locomotion import Walker
from rairos.senses import Hearing, Sight
from rairos.voice import Voice

robot = Robot("reflexes")
robot.add(Hearing(config={"loud_db": -14}))
robot.add(Sight(config={"detectors": ["face", "motion"]}))
voice = robot.add(Voice(config={"stt": "text"}))
walker = robot.add(Walker())

last_greet = [0.0]


@robot.bus.on("hearing.loud")
def clap(ev):
    if walker.gait.idle:
        walker.walk(vx=0.03)
        voice.say("walking")
    else:
        walker.halt()
        voice.say("stopping")


@robot.bus.on("sight.face")
def face(ev):
    if time.monotonic() - last_greet[0] > 10:
        last_greet[0] = time.monotonic()
        voice.say("Hello human")


@robot.bus.on("sight.motion")
def motion(ev):
    print(f"motion: {ev.data['area']:.1%} of the view")


robot.run_forever()
