"""Endless training data: a pool of rooms whose waves evolve with the solver.

Each training step draws some rooms, asks the solver for the next states, trains
on them and writes the advanced states back. The network therefore sees young
pulses and old reverberant fields alike and never the same sample twice.

Optionally the first `own` rooms are advanced by the network instead, for much
longer. Whatever mode the network amplifies then comes to dominate those states,
and training on the solver's answer for them removes it.
"""
from __future__ import annotations

import numpy as np
import torch

from .fdtd import Room, pulse_state
from .geometry import batch_rooms, random_air_points, random_room
from .model import STEPS


class Pool:
    def __init__(self, size, seed, device, n=128, max_age=60, own=0, own_age=400):
        self.rng = np.random.default_rng(seed)
        self.gen = torch.Generator().manual_seed(seed)
        self.device, self.n, self.max_age, self.size = device, n, max_age, size
        air, beta = batch_rooms(random_room, self.rng, size, n, device)
        self.room = Room(air, beta)
        self.state = self.fresh(air)
        self.age = np.zeros(size, int)
        self.own, self.own_age = own, own_age
        self.limit = self.limits(np.arange(size))
        for i in range(0, size, 64):      # start with mixed ages
            sl = slice(i, min(i + 64, size))
            k = int(self.rng.integers(0, max_age // 2))
            self.state[sl] = self.room[sl].advance(self.state[sl], STEPS * k)
            self.age[sl] = k

    def limits(self, idx):
        return np.where(idx < self.own, self.rng.integers(1, self.own_age, len(idx)), self.rng.integers(1, self.max_age, len(idx)))

    def feed(self, idx, state):
        """Replace the advanced states of own-track rooms by the network's."""
        self.state[idx] = self.normalise(state)

    def fresh(self, air):
        b, np_ = air.shape[0], 4
        x, y = random_air_points(air, np_, self.gen)
        ricker = (self.rng.random((b, np_)) < 0.5).astype(np.float32)
        sig = self.rng.uniform(2.5, 6, (b, np_)) + ricker      # both kinds stay resolved
        sig = torch.from_numpy(sig.astype(np.float32)).to(self.device)
        amp = self.rng.normal(size=(b, np_)) * (np.arange(np_) < self.rng.integers(1, np_ + 1, (b, 1)))
        s = pulse_state(air, x, y, sig, torch.from_numpy(amp.astype(np.float32)).to(self.device),
                        torch.from_numpy(ricker).to(self.device))
        return self.normalise(s)

    @staticmethod
    def normalise(s):
        return s / (s.square().mean((1, 2, 3), keepdim=True).sqrt() + 1e-8)

    def batch(self, size, unroll):
        """Returns (room, state, targets) with targets (batch, unroll, 2, H, W)."""
        half = size // 2 if self.own else 0      # the first half of the batch is the own track
        idx_np = np.concatenate([self.rng.choice(self.own, half, replace=False) if half else np.zeros(0, int),
                                 self.own + self.rng.choice(self.size - self.own, size - half, replace=False)])
        idx = torch.from_numpy(idx_np).to(self.device)
        room, s0 = self.room[idx], self.state[idx]
        s, targets = s0, []
        for _ in range(unroll):
            s = room.advance(s, STEPS)
            targets.append(s)
        targets = torch.stack(targets, 1)
        self.state[idx] = self.normalise(s)
        self.last = idx[:half]
        self.age[idx_np] += unroll
        old = idx_np[self.age[idx_np] >= self.limit[idx_np]]
        self.renewed = np.isin(idx_np[:half], old)
        if len(old):
            j = torch.from_numpy(old).to(self.device)
            air, beta = batch_rooms(random_room, self.rng, len(old), self.n, self.device)
            new = Room(air, beta)
            for name in ("air", "beta", "a", "c0", "c1", "c2"):
                getattr(self.room, name)[j] = getattr(new, name)
            self.state[j] = self.fresh(air)
            self.age[old] = 0
            self.limit[old] = self.limits(old)
        return room, s0, targets


def test_set(maker, count, seed, device, n=128):
    """Fixed rooms with one zero-mean pulse each."""
    rng = np.random.default_rng(seed)
    air, beta = batch_rooms(maker, rng, count, n, device)
    x, y = random_air_points(air, 1, torch.Generator().manual_seed(seed))
    sig = torch.from_numpy(rng.uniform(3.5, 5, (count, 1)).astype(np.float32)).to(device)
    return Room(air, beta), pulse_state(air, x, y, sig, torch.ones(count, 1, device=device), True)


test_set.__test__ = False   # not a pytest test
