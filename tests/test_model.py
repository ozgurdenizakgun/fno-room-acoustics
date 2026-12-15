import numpy as np
import torch

from roomfno.fdtd import COURANT, Room
from roomfno.geometry import batch_rooms, random_room
from roomfno.model import STEPS, GatedFNO, free_space_symbol


def rooms(n=2):
    return batch_rooms(random_room, np.random.default_rng(5), n)


def test_free_space_symbol_equals_solver_on_a_torus():
    n = 32
    s = torch.randn(1, 2, n, n, dtype=torch.float64)
    p, prev = s[:, 0], s[:, 0] - COURANT * s[:, 1]
    for _ in range(STEPS):
        nb = sum(torch.roll(p, d, a) for d in (1, -1) for a in (1, 2))
        p, prev = (2 - 4 * COURANT ** 2) * p + COURANT ** 2 * nb - prev, p
    truth = torch.stack([p, (p - prev) / COURANT], 1)
    f = torch.fft.rfft2(s)
    sym = free_space_symbol(n).double()
    out = torch.fft.irfft2(torch.einsum("ioxy,boxy->bixy", sym + 0j, f), s=(n, n))
    assert torch.allclose(out, truth, atol=1e-4)


def test_network_is_linear_in_the_state_and_silent_in_solids():
    air, beta = rooms()
    net = GatedFNO(width=8, modes=8, depth=2).eval()
    a, b = torch.randn(2, 2, 2, 128, 128)
    with torch.no_grad():
        g = net.encode(air, beta)
        lhs = net.propagate(2 * a - 3 * b, g, air)
        rhs = 2 * net.propagate(a, g, air) - 3 * net.propagate(b, g, air)
    assert torch.allclose(lhs, rhs, atol=1e-3 * lhs.abs().max().item())
    assert (lhs * (1 - air[:, None])).abs().max() == 0


def test_conservation_layer_carries_the_flow_exactly():
    air, beta = rooms()
    air, beta = air.double(), beta.double()
    net = GatedFNO(width=8, modes=8, depth=2).double().eval()
    s = torch.randn(2, 2, 128, 128, dtype=torch.float64) * air[:, None]
    room = Room(air, beta)
    with torch.no_grad():
        y = net.rollout(s, air, beta, 3)[:, -1]
    assert torch.allclose(room.flow(y), room.flow(s), rtol=1e-9, atol=1e-6)
    assert (y * (1 - air[:, None])).abs().max() == 0


def test_energy_limit_keeps_the_room_passive():
    """An untrained network amplifies freely; with the limit the energy can never rise."""
    torch.manual_seed(3)
    air, beta = batch_rooms(random_room, np.random.default_rng(3), 4, 128, "cpu")
    net, room = GatedFNO(width=8, modes=8, depth=2, hidden=8), Room(air, beta)
    net.limit = True
    s = torch.randn(4, 2, 128, 128) * air[:, None]
    s = room.advance(s, 4)
    e = [room.energy(s)]
    for y in net.rollout(s, air, beta, 5).unbind(1):
        e.append(room.energy(y))
    e = torch.stack(e)
    assert (e[1:] <= e[:-1] * 1.01).all()
