"""Follow a coloured ball: sight -> walker, with spoken status.

    python examples/follow_ball.py --color red          # on the Pi
    python examples/follow_ball.py --sim                # anywhere
"""
import argparse
import time

from rairos import Robot
from rairos.locomotion import Walker
from rairos.senses import Sight
from rairos.voice import Voice

p = argparse.ArgumentParser()
p.add_argument("--color", default="red")
p.add_argument("--sim", action="store_true")
args = p.parse_args()

robot = Robot("follower")
robot.add(Sight(config={"camera": "sim" if args.sim else "auto", "detectors": [f"color:{args.color}"]}))
voice = robot.add(Voice(config={"tts": "print" if args.sim else "auto", "stt": "text"}))
walker = robot.add(Walker(config={"body": "quadruped", "gait": "crawl",
                                  "servos": "sim" if args.sim else "auto"}))

state = {"last_seen": 0.0, "tracking": False}


@robot.bus.on("sight.color")
def on_ball(ev):
    cx, _ = ev.data["center"]           # -1 (left) .. +1 (right)
    size = ev.data["radius"]
    state["last_seen"] = time.monotonic()
    if not state["tracking"]:
        state["tracking"] = True
        voice.say(f"I see a {args.color} ball")
    turn = -0.6 * cx                    # steer toward it
    forward = 0.04 if size < 60 else 0.0  # stop when it's close (big in the image)
    walker.walk(vx=forward, wz=turn)


def watchdog():
    if state["tracking"] and time.monotonic() - state["last_seen"] > 1.5:
        state["tracking"] = False
        walker.halt()
        voice.say("lost it")


with robot:
    try:
        while True:
            watchdog()
            time.sleep(0.1)
    except KeyboardInterrupt:
        pass
