"""rairos command line.

    rairos info                       which backends / hardware are available
    rairos gait --gait crawl --plot   simulate a gait, report stability, optional plot
    rairos sim                        full simulated robot, type voice commands
    rairos run robot.yaml             run a robot from a config file
    rairos say "hello"                test text-to-speech
"""
from __future__ import annotations

import argparse
import importlib
import logging
import shutil
import sys
import time


def _has(mod: str) -> bool:
    try:
        importlib.import_module(mod)
        return True
    except Exception:  # noqa: BLE001
        return False


def cmd_info(_args) -> int:
    checks = [
        ("sight", "OpenCV (cv2)", _has("cv2")),
        ("sight", "Pi camera (picamera2)", _has("picamera2")),
        ("hearing", "sounddevice + PortAudio", _has("sounddevice")),
        ("hearing", "webrtcvad", _has("webrtcvad")),
        ("voice", "Vosk STT", _has("vosk")),
        ("voice", "Piper TTS binary", bool(shutil.which("piper"))),
        ("voice", "espeak-ng", bool(shutil.which("espeak-ng") or shutil.which("espeak"))),
        ("hardware", "PCA9685 ServoKit", _has("adafruit_servokit")),
        ("hardware", "smbus2 (IMU)", _has("smbus2")),
    ]
    from . import __version__

    print(f"rAIros {__version__}  (python {sys.version.split()[0]})\n")
    for area, name, ok in checks:
        print(f"  {'✔' if ok else '·'} {area:<9} {name}")
    print("\n· = missing: that part falls back to its simulated backend.")
    return 0


def cmd_gait(args) -> int:
    from .locomotion import Body, available_gaits, make_gait

    body = Body.quadruped() if args.body == "quadruped" else Body.hexapod()
    gait = make_gait(args.gait or ("crawl" if args.body == "quadruped" else "wave"), body)
    gait.set_command(args.vx, args.vy, args.wz)
    dt, steps = 1.0 / args.rate, int(args.seconds * args.rate)
    log = {"t": [], "margin": [], "feet": [], "stance": []}
    for i in range(steps):
        feet = gait.update(dt)
        body.ik(feet)  # make sure every pose is reachable
        log["t"].append(i * dt)
        log["margin"].append(gait.margin())
        log["feet"].append({k: v.copy() for k, v in feet.items()})
        log["stance"].append({n: not s for n, s in gait.swinging.items()})
    m = log["margin"]
    stable = sum(x > 0 for x in m) / len(m)
    print(f"body={args.body} gait={gait.name} ({'static' if gait.statically_stable else 'dynamic'}) "
          f"cmd=({args.vx}, {args.vy}, {args.wz})")
    print(f"available gaits for this body: {', '.join(available_gaits(body))}")
    print(f"stability margin: min {min(m) * 1000:.1f} mm, mean {sum(m) / len(m) * 1000:.1f} mm, "
          f"statically stable {stable:.0%} of the time")
    if args.plot:
        _plot_gait(log, body, gait, args.plot)
        print(f"plot written to {args.plot}")
    return 0


def _plot_gait(log, body, gait, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = body.names
    fig, axes = plt.subplots(3, 1, figsize=(9, 9), gridspec_kw={"height_ratios": [1.2, 1, 1.6]})
    t = log["t"]
    ax = axes[0]
    for i, n in enumerate(names):
        on = [s[n] for s in log["stance"]]
        start = None
        for j, v in enumerate(on + [False]):
            if v and start is None:
                start = j
            elif not v and start is not None:
                ax.broken_barh([(t[start], t[j - 1] - t[start] + t[1])], (i - 0.4, 0.8), color="#3b6ea8")
                start = None
    ax.set_yticks(range(len(names)), names)
    ax.set_title(f"{gait.name}: footfall diagram (bars = foot on the ground)")
    ax.set_xlim(t[0], t[-1])
    ax = axes[1]
    ax.plot(t, [x * 1000 for x in log["margin"]], color="#3b6ea8")
    ax.axhline(0, color="#c0392b", lw=1, ls="--")
    ax.set_ylabel("margin (mm)")
    ax.set_title("static stability margin (> 0: CoM inside support polygon)")
    ax.set_xlim(t[0], t[-1])
    ax = axes[2]
    for n in names:
        xs = [f[n][0] * 1000 for f in log["feet"]]
        zs = [f[n][2] * 1000 for f in log["feet"]]
        ax.plot(xs, zs, label=n, lw=1)
    ax.set_xlabel("foot x, body frame (mm)")
    ax.set_ylabel("foot z (mm)")
    ax.set_title("foot trajectories (side view)")
    ax.legend(ncol=len(names), fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)


def build_sim_robot():
    """A complete simulated robot: senses, voice and a walking quadruped."""
    from .core import Robot
    from .locomotion import Walker
    from .senses import Balance, Hearing, Sight
    from .voice import Voice

    robot = Robot("rairos-sim")
    robot.add(Sight(config={"camera": "sim", "detectors": ["motion", "color:red"], "rate_hz": 10}))
    robot.add(Hearing(config={"backend": "sim"}))
    robot.add(Balance(config={"backend": "sim"}))
    voice = robot.add(Voice(config={"tts": "print", "stt": "text", "wake_word": None}))
    walker = robot.add(Walker(config={"body": "quadruped", "gait": "crawl", "servos": "sim"}))
    wire_voice_to_walker(voice, walker)
    return robot


def wire_voice_to_walker(voice, walker, speed: float = 0.04, turn: float = 0.4):
    @voice.command("walk forward", "go forward", "forward")
    def _fwd():
        walker.walk(vx=speed)
        voice.say("walking forward")

    @voice.command("walk back", "go back", "backward", "reverse")
    def _back():
        walker.walk(vx=-speed)
        voice.say("backing up")

    @voice.command("turn {direction}")
    def _turn(direction):
        walker.walk(wz=turn if "left" in direction else -turn)
        voice.say(f"turning {direction}")

    @voice.command("strafe {direction}", "step {direction}")
    def _strafe(direction):
        walker.walk(vy=speed if "left" in direction else -speed)

    @voice.command("stop", "halt", "freeze")
    def _stop():
        walker.halt()
        voice.say("stopping")

    @voice.command("sit down", "sit")
    def _sit():
        walker.sit()
        voice.say("sitting")

    @voice.command("stand up", "stand")
    def _stand():
        walker.stand()
        voice.say("standing")

    @voice.command("{gait} gait", "switch to {gait}")
    def _gait(gait):
        try:
            walker.set_gait(gait)
            voice.say(f"switching to {gait}")
        except (KeyError, ValueError):
            voice.say(f"I can't {gait}")


def cmd_sim(args) -> int:
    robot = build_sim_robot()
    bus = robot.bus
    bus.subscribe("voice.unknown", lambda ev: print(f"   (no command matches '{ev.data}')"))
    if args.verbose:
        bus.subscribe("sight.color", lambda ev: print(f"   [sight] red ball at {tuple(round(c, 2) for c in ev.data['center'])}"))
        bus.subscribe("hearing.loud", lambda ev: print(f"   [hearing] loud sound {ev.data['db']:.1f} dBFS"))
    bus.subscribe("walker.state", lambda ev: setattr(cmd_sim, "state", ev.data))
    robot.start()
    print("Simulated rAIros robot running. Type a command (walk forward, turn left, trot gait,\n"
          "crawl gait, sit, stand, stop) or 'status' / 'quit'.")
    try:
        for line in sys.stdin:
            line = line.strip()
            if line in ("quit", "exit"):
                break
            if line == "status":
                s = getattr(cmd_sim, "state", None)
                print(f"   {s}" if s else "   (no state yet)")
                continue
            if line:
                robot["voice"].hear_text(line)
                time.sleep(0.2)
    except KeyboardInterrupt:
        pass
    finally:
        robot.stop()
    return 0


def cmd_run(args) -> int:
    from .core import Robot

    robot = Robot.from_config(args.config)
    if "voice" in robot.modules and "walker" in robot.modules:
        wire_voice_to_walker(robot["voice"], robot["walker"])
    print("\n".join(robot.describe()))
    robot.run_forever()
    return 0


def cmd_say(args) -> int:
    from .voice import make_tts

    make_tts(args.tts, model=args.model).say(args.text)
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="rairos", description="rAIros robot framework")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("info", help="list available backends").set_defaults(fn=cmd_info)

    g = sub.add_parser("gait", help="simulate a walking gait")
    g.add_argument("--body", choices=["quadruped", "hexapod"], default="quadruped")
    g.add_argument("--gait", default=None)
    g.add_argument("--vx", type=float, default=0.03)
    g.add_argument("--vy", type=float, default=0.0)
    g.add_argument("--wz", type=float, default=0.0)
    g.add_argument("--seconds", type=float, default=6.0)
    g.add_argument("--rate", type=float, default=50.0)
    g.add_argument("--plot", metavar="PNG")
    g.set_defaults(fn=cmd_gait)

    sub.add_parser("sim", help="interactive simulated robot").set_defaults(fn=cmd_sim)

    r = sub.add_parser("run", help="run a robot from a YAML config")
    r.add_argument("config")
    r.set_defaults(fn=cmd_run)

    s = sub.add_parser("say", help="speak some text")
    s.add_argument("text")
    s.add_argument("--tts", default="auto")
    s.add_argument("--model", default=None)
    s.set_defaults(fn=cmd_say)

    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(asctime)s %(name)s %(levelname)s: %(message)s")
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
