import math

import numpy as np
import pytest
import torch
from scipy.special import j0

from roomfno.fdtd import COURANT, MATERIALS, Room, alpha_from_beta, pulse_state
from roomfno.geometry import batch_rooms, empty_room, ood_room, random_air_points, random_room


@pytest.fixture(autouse=True)
def double_precision():
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(torch.float32)


def as_room(air, beta):
    return Room(torch.as_tensor(air, dtype=torch.float64)[None], torch.as_tensor(beta, dtype=torch.float64)[None])


def t(v):
    return torch.tensor([[float(v)]])


def test_rigid_room_conserves_energy():
    rng = np.random.default_rng(0)
    air, _ = random_room(rng)
    room = as_room(air, np.zeros_like(air))
    x, y = random_air_points(room.air, 1)
    s = pulse_state(room.air, x, y, t(3), t(1))
    e0 = room.energy(s)
    e1 = room.energy(room.advance(s, 2000))
    assert torch.allclose(e0, e1, rtol=1e-9)


@pytest.mark.parametrize("maker", [random_room, ood_room])
def test_absorbing_walls_never_add_energy(maker):
    rng = np.random.default_rng(1)
    air, beta = batch_rooms(maker, rng, 8)
    room = Room(air.double(), beta.double())
    x, y = random_air_points(room.air, 1)
    s = pulse_state(room.air, x, y, torch.full((8, 1), 3.0), torch.ones(8, 1))
    e = room.energy(s)
    for _ in range(40):
        s = room.advance(s, 10)
        e2 = room.energy(s)
        assert (e2 <= e * (1 + 1e-12)).all()
        e = e2


def test_eigenfrequency_of_rigid_box():
    """cos mode of a rigid box must oscillate at the analytic frequency."""
    air, _ = empty_room(128)
    room = as_room(air, np.zeros_like(air))
    i = torch.arange(128.0) - 4 + 0.5
    mode = torch.cos(3 * math.pi * i / 120)[None, :] * torch.cos(2 * math.pi * i / 120)[:, None]
    p0 = (mode * room.air[0])[None]
    w = math.pi / 120 * math.hypot(3, 2)          # rad per (h/c)
    s = torch.stack([p0, torch.zeros_like(p0)], 1)
    s[:, 1] = p0 * (1 - math.cos(w * COURANT)) / COURANT   # p at rest at n = 0
    n = 300
    out = room.advance(s, n)[:, 0]
    expected = p0 * math.cos(w * COURANT * n)
    assert (out - expected).abs().max() < 0.02


def free_field_error(scale):
    """Relative error against the exact Hankel integral, same physics on a finer grid."""
    size, sig, n, rmax = 120 * scale + 8, 4.0 * scale, 60 * scale, 55 * scale
    air, _ = empty_room(size)
    room = as_room(air, np.zeros_like(air))
    c = size // 2
    s = pulse_state(room.air, t(c), t(c), t(sig), t(1))
    # at rest at n = 0: p[-1] = p[1]
    s[:, 1] = -0.5 * (room.step(s[:, 0], s[:, 0])[0] - s[:, 0]) / COURANT
    got = room.advance(s, n)[0, 0, c, c:c + rmax].numpy()
    k = np.linspace(0, 3 / scale, 4001)
    kernel = sig ** 2 * np.exp(-(k * sig) ** 2 / 2) * np.cos(k * COURANT * n) * k
    exact = np.trapezoid(kernel * j0(np.outer(np.arange(rmax), k)), k, axis=1)
    return np.linalg.norm(got - exact) / np.linalg.norm(exact)


def test_free_field_converges_to_analytic_solution_at_second_order():
    e = [free_field_error(s) for s in (1, 2, 4)]
    assert e[0] < 0.04
    assert 3.5 < e[0] / e[1] < 4.5
    assert 3.5 < e[1] / e[2] < 4.5


@pytest.mark.parametrize("beta", list(MATERIALS.values()))
def test_wall_reflection_coefficient(beta):
    """Plane pulse in a rigid duct hitting a wall: R = (1 - beta) / (1 + beta)."""
    n, w = 600, 8
    air = torch.zeros(1, w + 2, n)
    air[:, 1:-1, 1:-1] = 1
    b = torch.zeros_like(air)
    b[:, 1:-1, -1] = beta
    b[:, 0, :] = b[:, -1, :] = 0
    room = Room(air, b)
    x = torch.arange(float(n))
    f = lambda c: torch.exp(-((x - c) / 8) ** 2 / 2) * air
    s = torch.stack([f(400.0), (f(400.0) - f(400.0 - COURANT)) / COURANT], 1)
    out = room.advance(s, int(400 / COURANT))[0, 0, w // 2]
    peak = out[out.abs().argmax()].item()
    assert peak == pytest.approx((1 - beta) / (1 + beta), abs=0.015)
    assert alpha_from_beta(beta) == pytest.approx(1 - ((1 - beta) / (1 + beta)) ** 2)


def test_solver_is_linear_and_solids_stay_silent():
    rng = np.random.default_rng(3)
    air, beta = random_room(rng)
    room = as_room(air, beta)
    a = torch.randn(1, 2, 128, 128) * room.air
    b = torch.randn(1, 2, 128, 128) * room.air
    lhs = room.advance(2 * a - 3 * b, 16)
    rhs = 2 * room.advance(a, 16) - 3 * room.advance(b, 16)
    assert torch.allclose(lhs, rhs, atol=1e-9)
    assert (lhs * (1 - room.air)).abs().max() == 0


def test_net_flow_is_conserved_for_absorbing_walls():
    rng = np.random.default_rng(4)
    air, beta = batch_rooms(random_room, rng, 6)
    room = Room(air.double(), beta.double())
    s = torch.randn(6, 2, 128, 128) * room.air[:, None]
    assert torch.allclose(room.flow(room.advance(s, 500)), room.flow(s), rtol=1e-9, atol=1e-8)
