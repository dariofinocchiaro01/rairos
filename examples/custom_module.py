"""Writing your own module: a 'curiosity' behaviour that reacts to the senses.

Any Module gets: self.bus, self.config, self.publish(), a loop at rate_hz,
and setup()/step()/teardown() hooks.
"""
import random

from rairos import Module, Robot
from rairos.core import registry
from rairos.locomotion import Walker
from rairos.senses import Hearing


class Curiosity(Module):
    name = "curiosity"
    rate_hz = 1.0

    def setup(self):
        self.bored = 0
        self.bus.subscribe("hearing.loud", self.on_noise)

    def on_noise(self, ev):
        self.bored = 0
        self.publish("walker.cmd", {"wz": random.choice([-0.5, 0.5])})  # look around

    def step(self, dt):
        self.bored += 1
        if self.bored == 5:
            self.publish("walker.cmd", {"vx": 0.03})   # wander
        if self.bored == 15:
            self.publish("walker.halt")


registry.register("curiosity", Curiosity)   # now usable from YAML:  modules: {curiosity: {}}

if __name__ == "__main__":
    robot = Robot("curious")
    robot.add(Hearing(config={"backend": "sim"}))
    robot.add(Walker(config={"servos": "sim"}))
    robot.add(Curiosity())
    robot.bus.subscribe("walker.state", lambda ev: print(ev.data["cmd"], f"margin={ev.data['margin']:.3f}"))
    robot.run_forever()
