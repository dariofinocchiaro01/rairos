"""Voice-controlled walking robot.

Say: "robot walk forward", "robot turn left", "robot trot gait", "robot stop"...

    python examples/voice_control.py --vosk ~/models/vosk-model-small-en-us-0.15
    python examples/voice_control.py            # no model: type commands instead
"""
import argparse
import threading

from rairos import Robot
from rairos.cli import wire_voice_to_walker
from rairos.locomotion import Walker
from rairos.senses import Balance, Hearing
from rairos.voice import Voice

p = argparse.ArgumentParser()
p.add_argument("--vosk", help="path to a Vosk model directory")
p.add_argument("--piper", help="path to a Piper voice .onnx")
p.add_argument("--wake", default="robot")
args = p.parse_args()

robot = Robot("talker")
robot.add(Hearing())
robot.add(Balance())
voice = robot.add(Voice(config={"stt_model": args.vosk, "tts_model": args.piper,
                                "wake_word": args.wake, "use_grammar": True}))
walker = robot.add(Walker(config={"body": "quadruped", "gait": "crawl"}))

wire_voice_to_walker(voice, walker)   # register commands BEFORE start (grammar is built at start)


@voice.command("hello", "how are you")
def _hello():
    voice.say("Hello! I am r A I ros, ready to walk.")


robot.bus.subscribe("voice.partial", lambda ev: print(f"  … {ev.data}", end="\r"))
robot.bus.subscribe("voice.heard", lambda ev: print(f"  heard: {ev.data}"))
robot.bus.subscribe("balance.fall", lambda ev: voice.say("Whoa, I fell over"))

if voice.config.get("stt_model") is None:
    def keyboard():
        for line in iter(input, "quit"):
            voice.hear_text(f"{args.wake} {line}")
    threading.Thread(target=keyboard, daemon=True).start()
    print("No Vosk model given: type commands (without the wake word).")

robot.start()
voice.say("Online")
try:
    threading.Event().wait()
except KeyboardInterrupt:
    pass
finally:
    robot.stop()
