"""Fourier neural operators that advance the wave state by one large time step.

GatedFNO is linear in the state, as the wave equation is. A small CNN turns the
room into gate fields once per geometry; every time step then only needs linear
spectral and local operators multiplied by those gates. Superposition, amplitude
scaling and silence in / silence out hold by construction.

VanillaFNO is the textbook architecture with the same width, depth and modes.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .fdtd import COURANT, neighbour_sum, wave_energy

STEPS = 16   # FDTD steps replaced by one network step


def geometry_features(air, beta):
    solid = 1 - air
    b = beta * solid
    return torch.stack([solid, b, torch.log10(b.clamp_min(1e-3)) / 3 * solid], 1)


class SpectralConv(nn.Module):
    """Truncated Fourier layer: modes kx in [0, m), ky in [-m, m)."""

    def __init__(self, c, m):
        super().__init__()
        self.m = m
        self.weight = nn.Parameter(torch.randn(2, c, c, 2 * m, m) / c)

    def forward(self, x):
        m, (h, w) = self.m, x.shape[-2:]
        f = torch.fft.rfft2(x)
        low = torch.cat([f[..., :m, :m], f[..., -m:, :m]], -2)
        low = torch.einsum("bixy,ioxy->boxy", low, torch.complex(self.weight[0], self.weight[1]))
        out = torch.zeros(x.shape[0], x.shape[1], h, w // 2 + 1, dtype=f.dtype, device=x.device)
        out[..., :m, :m] = low[..., :m, :]
        out[..., -m:, :m] = low[..., m:, :]
        return torch.fft.irfft2(out, s=(h, w))


def free_space_symbol(n, steps=STEPS):
    """Exact Fourier multiplier of `steps` solver steps without walls, (2, 2, n, n//2+1)."""
    ky = 2 * math.pi * torch.fft.fftfreq(n, dtype=torch.float64)[:, None]
    kx = 2 * math.pi * torch.fft.rfftfreq(n, dtype=torch.float64)[None]
    two_cos = 2 - 4 * COURANT ** 2 + 2 * COURANT ** 2 * (torch.cos(kx) + torch.cos(ky))
    one = torch.ones_like(two_cos)
    # p' = two_cos p - (p - L q),  q' = (p' - p) / L
    m = torch.stack([torch.stack([two_cos - 1, COURANT * one], -1),
                     torch.stack([(two_cos - 2) / COURANT, one], -1)], -2)
    return torch.linalg.matrix_power(m, steps).permute(2, 3, 0, 1).float()


class GatedFNO(nn.Module):
    """free=True adds the closed-form open-air propagator, so the learned part
    only has to represent what the walls do. Kept as an ablation: it makes rollouts
    unstable, because wall discontinuities feed undamped high wavenumbers."""

    def __init__(self, width=24, modes=24, depth=4, hidden=32, free=False, n=128, conserve=True):
        super().__init__()
        self.cfg = dict(kind="gated", width=width, modes=modes, depth=depth, hidden=hidden, free=free, n=n,
                        conserve=conserve)
        self.free, self.conserve = free, conserve
        self.limit = False     # energy limit, switched on by load(); training runs without it
        if free:
            self.register_buffer("symbol", free_space_symbol(n), persistent=False)
        self.width, self.depth = width, depth
        enc, c = [], 3
        for d in (1, 2, 4, 1):
            enc += [nn.Conv2d(c, hidden, 3, padding=d, dilation=d), nn.GELU()]
            c = hidden
        self.encoder = nn.Sequential(*enc, nn.Conv2d(hidden, width * (depth + 1), 1))
        self.lift = nn.Conv2d(2, width, 1, bias=False)
        self.spectral = nn.ModuleList(SpectralConv(width, modes) for _ in range(depth))
        self.local = nn.ModuleList(nn.Conv2d(width, width, 3, padding=1, bias=False) for _ in range(depth))
        self.head = nn.Conv2d(width, 2, 1, bias=False)

    def encode(self, air, beta):
        """Gate fields, (batch, depth + 1, width, H, W). Depends on the room only."""
        g = 1 + self.encoder(geometry_features(air, beta))
        return g.unflatten(1, (self.depth + 1, self.width))

    @staticmethod
    def flow_weights(air, beta):
        """Weights of the conserved flow Q = <w_p, p> + <w_q, q>, and the uniform q shift
        that raises Q by one."""
        a = 0.5 * COURANT * neighbour_sum(beta * (1 - air)) * air
        w = torch.stack([2 * a, COURANT * (air - a)], 1)
        return w, air / w[:, 1].sum((-1, -2), keepdim=True)

    def propagate(self, state, gates, air, flow=None):
        """One large step. With `flow` (from flow_weights) the output carries exactly the
        net flow of the input. The constant-pressure mode of the true operator is a
        defective double eigenvalue 1, so an unconstrained error eps there grows like
        (1 + sqrt(eps))^n.

        With `limit` the output is also scaled down whenever it carries more energy than
        the input, because a passive room cannot create sound. This is the only step that
        is not linear in the state; it still commutes with changing the loudness."""
        x = self.lift(state) * gates[:, 0]
        for i in range(self.depth):
            x = x + gates[:, i + 1] * (self.spectral[i](x) + self.local[i](x))
        x = self.head(x)
        if self.free:
            f = torch.fft.rfft2(state)
            f = torch.stack([(self.symbol[i] * f).sum(1) for i in (0, 1)], 1)
            x = x + torch.fft.irfft2(f, s=state.shape[-2:])
        x = x * air[:, None]
        if flow is not None:
            w, shift = flow
            for k in range(1 + self.limit):
                if k:      # measured after the flow correction, which itself changes the energy
                    before, after = wave_energy(state, air), wave_energy(x, air)
                    x = x * (before.clamp_min(0) / after.clamp_min(1e-30)).clamp(max=1).sqrt()[:, None, None, None]
                gap = (w * (state - x)).sum((1, 2, 3))
                x = torch.stack([x[:, 0], x[:, 1] + gap[:, None, None] * shift], 1)
        return x

    def rollout(self, state, air, beta, n):
        gates, out = self.encode(air, beta), []
        flow = self.flow_weights(air, beta) if self.conserve else None
        for _ in range(n):
            state = self.propagate(state, gates, air, flow)
            out.append(state)
        return torch.stack(out, 1)


class VanillaFNO(nn.Module):
    def __init__(self, width=24, modes=24, depth=4, hidden=64):
        super().__init__()
        self.cfg = dict(kind="vanilla", width=width, modes=modes, depth=depth, hidden=hidden)
        self.depth = depth
        self.lift = nn.Conv2d(5, width, 1)
        self.spectral = nn.ModuleList(SpectralConv(width, modes) for _ in range(depth))
        self.local = nn.ModuleList(nn.Conv2d(width, width, 3, padding=1) for _ in range(depth))
        self.head = nn.Sequential(nn.Conv2d(width, hidden, 1), nn.GELU(), nn.Conv2d(hidden, 2, 1))

    def propagate(self, state, geom, air):
        scale = state.square().mean((1, 2, 3), keepdim=True).sqrt() + 1e-12
        x = self.lift(torch.cat([state / scale, geom], 1))
        for i in range(self.depth):
            x = x + F.gelu(self.spectral[i](x) + self.local[i](x))
        return self.head(x) * scale * air[:, None]

    def rollout(self, state, air, beta, n):
        geom, out = geometry_features(air, beta), []
        for _ in range(n):
            state = self.propagate(state, geom, air)
            out.append(state)
        return torch.stack(out, 1)


def build(cfg):
    cfg = dict(cfg)
    return {"gated": GatedFNO, "vanilla": VanillaFNO}[cfg.pop("kind")](**cfg)


def load(path, device="cpu", limit=True):
    ck = torch.load(path, map_location=device, weights_only=True)
    model = build(ck["cfg"])
    model.load_state_dict(ck["ema"])
    model.limit = limit
    return model.to(device).eval()


def n_params(model):
    return sum(p.numel() for p in model.parameters())
