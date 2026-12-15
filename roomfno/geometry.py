"""Random rooms. Every room is (air mask, admittance map) on an N x N grid."""
from __future__ import annotations

import math

import numpy as np
import torch

BORDER = 4
BETA_MAX = 0.8


def random_beta(rng):
    """Log-uniform admittance, so hard and soft walls are equally common."""
    return float(np.exp(rng.uniform(math.log(0.003), math.log(BETA_MAX))))


def _paint(air, beta, mask, b):
    air[mask] = 0.0
    beta[mask] = b


def empty_room(n=128, b=0.005):
    air = np.ones((n, n), np.float32)
    beta = np.zeros((n, n), np.float32)
    m = np.ones((n, n), bool)
    m[BORDER:-BORDER, BORDER:-BORDER] = False
    _paint(air, beta, m, b)
    return air, beta


def random_room(rng, n=128):
    """Training distribution: partitions with gaps, boxes, discs, tilted bars."""
    air, beta = empty_room(n, random_beta(rng))
    if rng.random() < 0.5:     # different material on each outer wall
        idx = np.arange(n)
        yy, xx = np.meshgrid(idx, idx, indexing="ij")
        d = np.stack([yy, n - 1 - yy, xx, n - 1 - xx]).argmin(0)
        bs = np.array([random_beta(rng) for _ in range(4)], np.float32)
        beta = np.where(air == 0, bs[d], 0).astype(np.float32)
    if rng.random() < 0.35:    # smaller room: thicker outer walls
        m = np.ones((n, n), bool)
        t = rng.integers(BORDER, n // 4, 4)
        m[t[0]:n - t[1], t[2]:n - t[3]] = False
        if rng.random() < 0.5:
            _paint(air, beta, m & (air > 0), random_beta(rng))
        else:
            b = beta.max()
            _paint(air, beta, m, b)
    yy, xx = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    for _ in range(rng.integers(0, 6)):
        kind = rng.choice(["wall", "box", "disc", "bar"])
        b = random_beta(rng)
        cx, cy = rng.uniform(12, n - 12, 2)
        if kind == "wall":     # partition with one or two openings
            t = rng.integers(2, 7)
            along = np.arange(n)
            keep = np.ones(n, bool)
            for _ in range(rng.integers(1, 3)):
                g = rng.integers(4, 30)
                s = rng.integers(BORDER, n - BORDER - g)
                keep[s:s + g] = False
            at = rng.integers(16, n - 16)
            m = np.zeros((n, n), bool)
            m[at:at + t] = keep[along]
            if rng.random() < 0.5:
                m = m.T
        elif kind == "box":
            w, h = rng.uniform(2, 18, 2)
            m = (abs(xx - cx) <= w) & (abs(yy - cy) <= h)
        elif kind == "disc":
            m = (xx - cx) ** 2 + (yy - cy) ** 2 <= rng.uniform(2, 16) ** 2
        else:
            th = rng.uniform(0, math.pi)
            u = (xx - cx) * math.cos(th) + (yy - cy) * math.sin(th)
            v = -(xx - cx) * math.sin(th) + (yy - cy) * math.cos(th)
            m = (abs(u) <= rng.uniform(8, 45)) & (abs(v) <= rng.uniform(1.2, 4))
        _paint(air, beta, m, b)
    if air.sum() < 0.2 * n * n:
        return random_room(rng, n)
    return air, beta


def ood_room(rng, n=128):
    """Shapes absent from training: elliptical shells, pillar grids, diffusers, strokes."""
    air, beta = empty_room(n, random_beta(rng))
    yy, xx = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    kind = rng.choice(["ellipse", "pillars", "diffuser", "stroke"])
    b = random_beta(rng)
    if kind == "ellipse":
        a, c = rng.uniform(40, 58, 2)
        r = ((xx - n / 2) / a) ** 2 + ((yy - n / 2) / c) ** 2
        m = r >= 1
    elif kind == "pillars":
        pitch = rng.integers(14, 26)
        rad = rng.uniform(2, 5)
        m = ((xx % pitch - pitch / 2) ** 2 + (yy % pitch - pitch / 2) ** 2) <= rad ** 2
    elif kind == "diffuser":
        depth = rng.integers(2, 22, n // 5 + 1)
        m = yy < BORDER + depth[xx // 5]
    else:
        m = np.zeros((n, n), bool)
        t = np.linspace(0, 1, 400)
        q = rng.uniform(15, n - 15, (4, 2))
        c = ((1 - t)[:, None] ** 3 * q[0] + 3 * ((1 - t) ** 2 * t)[:, None] * q[1]
             + 3 * ((1 - t) * t ** 2)[:, None] * q[2] + t[:, None] ** 3 * q[3])
        for x, y in c:
            m |= (xx - x) ** 2 + (yy - y) ** 2 <= 9
    _paint(air, beta, m, b)
    return air, beta


def batch_rooms(maker, rng, count, n=128, device="cpu"):
    rooms = [maker(rng, n) for _ in range(count)]
    air = torch.from_numpy(np.stack([r[0] for r in rooms])).to(device)
    beta = torch.from_numpy(np.stack([r[1] for r in rooms])).to(device)
    return air, beta


def random_air_points(air, count, generator=None):
    """Pick `count` random air cells per room; returns (x, y) float tensors."""
    b, h, w = air.shape
    flat = air.reshape(b, -1).cpu()
    idx = torch.multinomial(flat, count, replacement=True, generator=generator)
    return ((idx % w).float().to(air.device), (idx // w).float().to(air.device))
