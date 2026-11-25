import math

import numpy as np
import pytest

from rairos.locomotion import (Body, HopfCPG, Walker, available_gaits, make_gait, stability_margin,
                               swing_profile)
from rairos.locomotion.gait import QUAD_PATTERNS
from rairos.hardware import SimServos


@pytest.mark.parametrize("body", [Body.quadruped(), Body.hexapod()])
def test_ik_fk_roundtrip(body):
    rng = np.random.default_rng(1)
    for leg in body.legs:
        for _ in range(50):
            p = body.neutral[leg.name] + rng.uniform(-0.03, 0.03, 3)
            assert np.allclose(leg.fk(*leg.ik(p)), p, atol=1e-6)


def test_stability_margin_basic():
    square = [(1, 1), (-1, 1), (-1, -1), (1, -1)]
    assert stability_margin(square) == pytest.approx(1.0)
    assert stability_margin(square, (2, 0)) < 0
    assert stability_margin([(1, 1), (-1, -1)]) <= 0  # a line can't hold you up


def test_swing_profile_soft_landing():
    assert swing_profile(0) == pytest.approx((0, 0))
    assert swing_profile(1) == pytest.approx((1, 0))
    assert swing_profile(0.5)[1] == pytest.approx(1)


def run(gait, seconds, dt=0.02):
    margins, feet = [], []
    for _ in range(int(seconds / dt)):
        f = gait.update(dt)
        gait.body.ik(f)
        margins.append(gait.margin())
        feet.append({k: v.copy() for k, v in f.items()})
    return margins, feet


@pytest.mark.parametrize("cmd", [(0.04, 0, 0), (-0.03, 0, 0), (0, 0.03, 0), (0, 0, 0.4), (0.03, 0, 0.2)])
def test_crawl_is_statically_stable(cmd):
    g = make_gait("crawl", Body.quadruped())
    g.set_command(*cmd)
    margins, _ = run(g, 3 * g.period)
    assert min(margins) > 0.01, "CoM must stay >1 cm inside the support triangle"


@pytest.mark.parametrize("name", ["wave", "tetrapod"])
def test_hexapod_static_gaits_stable(name):
    g = make_gait(name, Body.hexapod())
    g.set_command(0.03)
    margins, _ = run(g, 2 * g.period)
    assert min(margins) > 0


def test_trot_is_dynamic():
    g = make_gait("trot", Body.quadruped())
    g.set_command(0.06)
    margins, _ = run(g, 2.0)
    assert max(margins) <= 0.0  # only a diagonal pair is ever down
    assert not g.statically_stable


@pytest.mark.parametrize("name", ["crawl", "trot", "bound"])
def test_feet_are_continuous(name):
    g = make_gait(name, Body.quadruped())
    g.set_command(0.04)
    _, feet = run(g, 4.0, dt=0.01)
    for a, b in zip(feet, feet[1:]):
        for n in a:
            assert np.linalg.norm(a[n] - b[n]) < 0.015, f"{n} jumped"


@pytest.mark.parametrize("name", ["crawl", "trot", "wave", "tripod"])
def test_robot_moves_forward(name):
    body = Body.quadruped() if name in ("crawl", "trot") else Body.hexapod()
    g = make_gait(name, body)
    g.set_command(0.04)
    _, feet = run(g, 4.0)
    # stance feet slide backwards relative to the body => the body walks forwards
    moved = []
    for a, b in zip(feet, feet[1:]):
        for n in a:
            if abs(a[n][2] - body.neutral[n][2]) < 1e-9 and abs(b[n][2] - body.neutral[n][2]) < 1e-9:
                moved.append(b[n][0] - a[n][0])
    assert np.mean(moved) < 0


@pytest.mark.parametrize("name", ["crawl", "trot"])
def test_halt_returns_to_neutral(name):
    body = Body.quadruped()
    g = make_gait(name, body)
    g.set_command(0.05)
    run(g, 2.0)
    g.halt()
    t = 0.0
    while not g.idle and t < 3 * g.period:
        g.update(0.02)
        t += 0.02
    assert g.idle
    for _ in range(200):
        g.update(0.02)
    for n in body.names:
        assert np.allclose(g.feet()[n], body.neutral[n], atol=1e-6)


def test_cpg_locks_after_transition():
    cpg = HopfCPG([QUAD_PATTERNS["trot"][n] for n in ["FL", "FR", "RL", "RR"]], freq=2.0)
    target = QUAD_PATTERNS["pace"]
    cpg.set_offsets([target[n] for n in ["FL", "FR", "RL", "RR"]])
    cpg.nudge(seed=0)
    for _ in range(200):
        cpg.step(0.02)
    ph = cpg.phases()
    rel = [(ph[i] - ph[0]) % 1.0 for i in range(4)]
    want = [(target[n] - target["FL"]) % 1.0 for n in ["FL", "FR", "RL", "RR"]]
    for r, w in zip(rel, want):
        assert min(abs(r - w), 1 - abs(r - w)) < 0.01


def test_balance_reflex_levels_body():
    g = make_gait("trot", Body.quadruped())
    g.set_command(0.03)
    g.set_attitude(roll=math.radians(5), pitch=0)  # left side up
    f = g.update(0.02)
    # left feet pulled up (shorter legs), right feet pushed down
    assert f["FL"][2] > f["FR"][2]


def test_available_gaits():
    assert set(available_gaits(Body.quadruped())) == {"crawl", "trot", "pace", "bound"}
    assert set(available_gaits(Body.hexapod())) == {"wave", "tetrapod", "tripod"}
    with pytest.raises(ValueError):
        make_gait("trot", Body.hexapod())


def test_walker_drives_servos_and_switches_gait():
    servos = SimServos()
    w = Walker(config={"body": "quadruped", "gait": "crawl"}, servos=servos)
    from rairos.locomotion.walker import default_servo_map

    servos.mapping = default_servo_map(w.body, {})
    w.setup()
    w.walk(vx=0.03)
    for _ in range(100):
        w.step(0.02)
    assert len(servos.angles) == 12
    assert all(0 <= a <= 180 for a in servos.angles.values())
    w.set_gait("trot")              # static -> dynamic: halt, swap, resume
    for _ in range(300):
        w.step(0.02)
    assert w.gait.name == "trot" and not w.gait.idle
    w.set_gait("pace")              # dynamic -> dynamic: live morph
    assert w.gait.name == "pace"
