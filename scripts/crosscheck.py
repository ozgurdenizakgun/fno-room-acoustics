"""Second look at the headline numbers: fresh rooms, pressure-only error, a separately written solver.

    python scripts/crosscheck.py | tee docs/results/crosscheck.txt
"""
import math
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "tests")]
from evaluate import DEV, coarse_solver, growth_per_step, truth             # noqa: E402
from roomfno.fdtd import wave_energy                                        # noqa: E402
from roomfno.geometry import ood_room, random_room                          # noqa: E402
from roomfno.model import STEPS, GatedFNO, geometry_features, load          # noqa: E402
from roomfno.pool import test_set                                           # noqa: E402
from roomfno.train import rel                                               # noqa: E402

ROOMS, HORIZON, MARKS = 300, 60, (1, 10, 40, 60)


def corrected_rollout(net, s, room, n):
    """Standard FNO with the flow correction and energy limit of the gated network added after each step."""
    geom, out = geometry_features(room.air, room.beta), []
    w, shift = GatedFNO.flow_weights(room.air, room.beta)
    for _ in range(n):
        x = net.propagate(s, geom, room.air)
        for k in range(2):
            if k:
                before, after = wave_energy(s, room.air), wave_energy(x, room.air)
                x = x * (before.clamp_min(0) / after.clamp_min(1e-30)).clamp(max=1).sqrt()[:, None, None, None]
            gap = (w * (s - x)).sum((1, 2, 3))
            x = torch.stack([x[:, 0], x[:, 1] + gap[:, None, None] * shift], 1)
        s = x
        out.append(s)
    return torch.stack(out, 1)


def separate_solver(air, beta, p, q, n):
    """The same scheme written again from the cell balance, as a sparse matrix in double precision."""
    cells = np.argwhere(air > 0)
    at = tuple(cells.T)
    index = -np.ones(air.shape, int)
    index[at] = np.arange(len(cells))
    lam = math.sqrt(0.5)
    rows, cols, vals, a = [], [], [], np.zeros(len(cells))
    for c, (y, x) in enumerate(cells):
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            j = index[y + dy, x + dx]
            if j >= 0:
                rows += [c, c]
                cols += [j, c]
                vals += [1, -1]
            else:
                a[c] += lam / 2 * beta[y + dy, x + dx]
    laplacian = sp.csr_matrix((vals, (rows, cols)), shape=(len(cells),) * 2)
    now, old = p[at], p[at] - lam * q[at]
    for _ in range(n):
        now, old = (2 * now + lam ** 2 * (laplacian @ now) - (1 - a) * old) / (1 + a), now
    out = np.zeros((2, *air.shape))
    out[0][at], out[1][at] = now, (now - old) / lam
    return out


def fresh_rooms(nets):
    print(f"Relative error in %, median (90th percentile) of {ROOMS} rooms after {MARKS} network steps")
    for split, maker, seed in (("like training", random_room, 9100000), ("unseen shapes", ood_room, 9200000)):
        errs = {}
        for start in range(0, ROOMS, 10):
            room, s0 = test_set(maker, 10, seed + start, DEV)
            t = truth(room, s0, HORIZON)
            runs = {k: m.rollout(s0, room.air, room.beta, HORIZON) for k, m in nets.items()}
            runs["standard + corrections"] = corrected_rollout(nets["standard"], s0, room, HORIZON)
            for k, y in runs.items():
                errs.setdefault(k, []).append(rel(y, t).cpu().numpy())
                errs.setdefault(k + ", pressure only", []).append(rel(y[:, :, :1], t[:, :, :1]).cpu().numpy())
            y, air = coarse_solver(room, s0, HORIZON)
            t2 = F.avg_pool2d(t[:, :, 0], 2)[:, :, None] * air[:, None, None]
            errs.setdefault("coarse solver, pressure only", []).append(rel(y, t2).cpu().numpy())
        errs = {k: 100 * np.concatenate(v) for k, v in errs.items()}
        print(f"\n{split}")
        for k, v in errs.items():
            cols = [f"{np.median(v[:, m - 1]):7.2f} ({np.quantile(v[:, m - 1], .9):6.1f})" for m in MARKS]
            print(f"  {k:42s}" + " ".join(cols))
        e, rng = errs["gated"][:, 39], np.random.default_rng(0)
        low, high = np.quantile([np.median(rng.choice(e, len(e))) for _ in range(5000)], [.025, .975])
        print(f"  gated median after 40 steps, 95% bootstrap interval: {low:.2f} to {high:.2f}")
        print(f"  rooms where gated beats standard after 40 steps: {(e < errs['standard'][:, 39]).mean():.1%}")


def solver_agreement(net):
    print("\nSeparately written solver, 10 rooms, 640 solver steps")
    room, s0 = test_set(random_room, 10, 9300000, DEV)
    t, y = truth(room, s0, 40)[:, -1], net.rollout(s0, room.air, room.beta, 40)[:, -1]
    air, beta, s, t, y = (v.cpu().double().numpy() for v in (room.air, room.beta, s0, t, y))
    norm = np.linalg.norm
    for i in range(10):
        o = separate_solver(air[i], beta[i], s[i, 0], s[i, 1], 40 * STEPS)
        print(f"  room {i}: solvers differ by {norm(o - t[i]) / norm(o):.1e}, network error {norm(y[i] - o) / norm(o):.3f}")


def solver_growth():
    print("\nGrowth per step as measured for the solver itself, 40 rooms")
    for split, maker, seed in (("like training", random_room, 71), ("unseen shapes", ood_room, 72)):
        room, _ = test_set(maker, 40, seed, DEV)
        g = growth_per_step(lambda s: room.advance(s, STEPS), (40, 2, 128, 128), room.air)
        print(f"  {split}: median {np.median(g):.5f}, worst {g.max():.5f}, rooms above 1.001: {(g > 1.001).sum()}")


@torch.no_grad()
def main():
    models = ROOT / "models"
    nets = {"gated": load(models / "gated.pt", DEV), "gated, no energy limit": load(models / "gated.pt", DEV, limit=False),
            "standard": load(models / "vanilla.pt", DEV)}
    before = ROOT / "runs/gated2/model.pt"
    if before.exists():
        nets["gated, before last training stage"] = load(before, DEV)
    fresh_rooms(nets)
    solver_agreement(nets["gated"])
    solver_growth()
    from test_fdtd import free_field_error
    torch.set_default_dtype(torch.float64)
    print("\nSolver against the exact free field, grid refined 1, 2 and 4 times:",
          ", ".join(f"{100 * free_field_error(s):.2f}%" for s in (1, 2, 4)))


if __name__ == "__main__":
    main()
