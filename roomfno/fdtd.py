"""Reference solver: 2D scalar wave equation with locally reacting walls.

Second-order FDTD on a square grid at the 2D stability limit (Courant number
1/sqrt(2)). An air cell next to a solid cell sees an impedance boundary with
normalised specific admittance ``beta`` = rho*c / Z (0 = rigid, 1 = matched).

    (1 + a) p[n+1] = (2 - L^2 K) p[n] + L^2 * sum(air neighbours p[n]) - (1 - a) p[n-1]

with K the number of air neighbours and a = L/2 * sum(beta of solid neighbours).

The state is (p, q): p is the pressure, q = (p[n] - p[n-1]) / L approximates
(h/c) dp/dt, so both channels have the same units and similar size.
All fields are (batch, 1, H, W) or (batch, H, W) tensors; solid cells hold 0.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

COURANT = 2 ** -0.5
C_SOUND = 343.0      # m/s
CELL = 0.05          # m
DT = COURANT * CELL / C_SOUND   # s, about 0.103 ms

# Normal-incidence absorption alpha = 1 - ((1 - beta) / (1 + beta))^2
MATERIALS = {
    "concrete": 0.005,   # alpha = 0.02
    "wood": 0.03,        # alpha = 0.11
    "curtain": 0.16,     # alpha = 0.48
    "foam": 0.6,         # alpha = 0.94
}


def alpha_from_beta(beta: float) -> float:
    return 1 - ((1 - beta) / (1 + beta)) ** 2


def neighbour_sum(x: torch.Tensor) -> torch.Tensor:
    """Sum of the four neighbours; cells outside the grid count as zero."""
    x = F.pad(x, (1, 1, 1, 1))
    return x[..., :-2, 1:-1] + x[..., 2:, 1:-1] + x[..., 1:-1, :-2] + x[..., 1:-1, 2:]


class Room:
    """Precomputed coefficients for a batch of rooms.

    air:  1 in air, 0 in solid. The outermost cells must be solid.
    beta: admittance of solid cells (ignored in air).
    """

    def __init__(self, air: torch.Tensor, beta: torch.Tensor):
        self.air = air
        self.beta = beta * (1 - air)
        lam2 = COURANT ** 2
        k = neighbour_sum(air)
        a = 0.5 * COURANT * neighbour_sum(self.beta)
        self.a = a * air
        self.c0 = (2 - lam2 * k) / (1 + a) * air
        self.c1 = lam2 / (1 + a) * air
        self.c2 = (1 - a) / (1 + a) * air

    def __getitem__(self, idx) -> "Room":
        return Room(self.air[idx], self.beta[idx])

    def step(self, p, p_prev):
        return self.c0 * p + self.c1 * neighbour_sum(p) - self.c2 * p_prev, p

    def advance(self, state: torch.Tensor, n: int) -> torch.Tensor:
        """Advance a (batch, 2, H, W) state by n time steps."""
        p = state[:, 0]
        prev = p - COURANT * state[:, 1]
        for _ in range(n):
            p, prev = self.step(p, prev)
        return torch.stack([p, (p - prev) / COURANT], 1)

    def flow(self, state: torch.Tensor) -> torch.Tensor:
        """Net volume flow, conserved exactly by the scheme for any wall absorption.

        Summing the update over all air cells cancels the Laplacian and leaves
        Q = sum(L q[n] + a (p[n] + p[n-1])) = const.
        """
        p, q = state[:, 0], state[:, 1]
        return (COURANT * q + self.a * (2 * p - COURANT * q)).sum((-1, -2))

    def energy(self, state: torch.Tensor) -> torch.Tensor:
        """Discrete energy; exactly conserved when every wall is rigid.

        E = |q|^2 / 2 + <p[n], A p[n-1]> / 2 with A = -Laplacian of the air graph.
        """
        return wave_energy(state, self.air)


def wave_energy(state, air):
    p, q = state[:, 0], state[:, 1]
    prev = p - COURANT * q
    lap = neighbour_sum(prev) - neighbour_sum(air) * prev
    return 0.5 * (q ** 2).sum((-1, -2)) - 0.5 * (p * lap * air).sum((-1, -2))


def pulse_state(air, cx, cy, sigma, amp, ricker=False):
    """Pressure pulses at rest; every argument is (batch, n_pulses).

    ricker=False: Gaussian bump. ricker=True: the bump times (1 - r^2 / 2 sigma^2), which has
    zero mean, like a loudspeaker that cannot change the static pressure of the room.
    """
    h, w = air.shape[-2:]
    y = torch.arange(h, device=air.device, dtype=air.dtype)[None, None, :, None]
    x = torch.arange(w, device=air.device, dtype=air.dtype)[None, None, None, :]
    r2 = (x - cx[..., None, None]) ** 2 + (y - cy[..., None, None]) ** 2
    r2 = r2 / (2 * sigma[..., None, None] ** 2)
    ricker = torch.as_tensor(ricker, device=air.device, dtype=air.dtype).expand_as(amp)[..., None, None]
    p = (amp[..., None, None] * (1 - ricker * r2) * torch.exp(-r2)).sum(1) * air
    return torch.stack([p, torch.zeros_like(p)], 1)
