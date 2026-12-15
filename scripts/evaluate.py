"""Measure the operators against the solver on fixed rooms never used in training.

    python scripts/evaluate.py --gated models/gated.pt --vanilla models/vanilla.pt

Writes docs/results/metrics.json and the figures in docs/figures.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from roomfno.fdtd import COURANT, DT, Room                             # noqa: E402
from roomfno.geometry import ood_room, random_air_points, random_room   # noqa: E402
from roomfno.model import STEPS, GatedFNO, load, n_params               # noqa: E402
from roomfno.pool import test_set                             # noqa: E402
from roomfno.train import rel                                 # noqa: E402

DEV = "mps" if torch.backends.mps.is_available() else "cpu"
MS = STEPS * DT * 1000


def coarse_solver(room, s0, n):
    """Pressure from the same solver on a grid twice as coarse, started from two exact time levels."""
    air = (F.avg_pool2d(room.air[:, None], 2)[:, 0] > 0.5).float()
    solid = F.avg_pool2d(1 - room.air[:, None], 2)[:, 0]
    r = Room(air, F.avg_pool2d(room.beta[:, None], 2)[:, 0] / solid.clamp_min(1e-6) * (1 - air))
    p0, p2 = ((F.avg_pool2d(s[:, :1], 2)[:, 0] * air) for s in (s0, room.advance(s0, 2)))
    s, out = torch.stack([p2, (p2 - p0) / COURANT], 1), []
    for i in range(n):
        s = r.advance(s, STEPS // 2 - (i == 0))
        out.append(s[:, :1])
    return torch.stack(out, 1), air


def truth(room, s0, n):
    out, s = [], s0
    for _ in range(n):
        s = room.advance(s, STEPS)
        out.append(s)
    return torch.stack(out, 1)


def stepper(net, room):
    """One-step function with the room encoded once."""
    if isinstance(net, GatedFNO):
        gates = net.encode(room.air, room.beta)
        flow = net.flow_weights(room.air, room.beta) if net.conserve else None
        return lambda s: net.propagate(s, gates, room.air, flow)
    return lambda s: net.rollout(s, room.air, room.beta, 1)[:, 0]


def growth_per_step(step, shape, air, n=400, tail=100):
    """Dominant growth factor of a linear step per room, by power iteration."""
    s = torch.randn(shape, generator=torch.Generator().manual_seed(0)).to(air.device) * air[:, None]
    logs = []
    for _ in range(n):
        s = step(s)
        norm = s.square().sum((1, 2, 3), keepdim=True).sqrt()
        s = s / norm
        logs.append(norm[:, 0, 0, 0].log())
    return torch.stack(logs[-tail:]).mean(0).exp().cpu().numpy()


def t20(h, fs):
    """Reverberation time from the -5 to -25 dB part of the Schroeder decay."""
    d = np.cumsum(h[::-1] ** 2)[::-1]
    db = 10 * np.log10(d / d[0] + 1e-12)
    i, j = np.argmax(db < -5), np.argmax(db < -25)
    return (j - i) / fs * 3 if j > i > 0 else np.nan


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gated", default="models/gated.pt")
    ap.add_argument("--vanilla", default="models/vanilla.pt")
    ap.add_argument("--rooms", type=int, default=100)
    a = ap.parse_args()
    nets = {"Gated FNO": load(a.gated, DEV)}
    if Path(a.vanilla).exists():
        nets["Standard FNO"] = load(a.vanilla, DEV)
    res = dict(step_ms=MS, rooms=a.rooms, params={k: n_params(m) for k, m in nets.items()})
    horizon, marks = 60, [1, 5, 10, 20, 40, 60]
    curves, examples = {}, {}

    for split, maker, seed in (("test", random_room, 2024), ("unseen shapes", ood_room, 2025)):
        errs = {}
        for start in range(0, a.rooms, 10):
            room, s0 = test_set(maker, 10, seed * 1000 + start, DEV)
            t = truth(room, s0, horizon)
            runs = {k: m.rollout(s0, room.air, room.beta, horizon) for k, m in nets.items()}
            for k, y in runs.items():
                errs.setdefault(k, []).append(rel(y, t).cpu().numpy())
            y, air = coarse_solver(room, s0, horizon)           # compared on its own grid, so no interpolation error
            errs.setdefault("Coarse solver", []).append(rel(y, F.avg_pool2d(t[:, :, 0], 2)[:, :, None] * air[:, None, None]).cpu().numpy())
            if start == 0:
                examples[split] = (room.air.cpu(), t[:, :, 0].cpu(), runs["Gated FNO"][:, :, 0].cpu())
        errs = {k: np.concatenate(v) for k, v in errs.items()}
        curves[split] = errs
        res[split] = {k: {f"{m * MS:.1f} ms": dict(median=float(np.median(v[:, m - 1])), p90=float(np.quantile(v[:, m - 1], .9)))
                          for m in marks} for k, v in errs.items()}

    # linearity: response to a sum minus the sum of responses
    room, s1 = test_set(random_room, 10, 91, DEV)
    _, s2 = test_set(random_room, 10, 92, DEV)
    s2 = s2 * room.air[:, None]
    res["superposition_error_20_steps"] = {}
    for k, m in nets.items():
        f = lambda s: m.rollout(s, room.air, room.beta, 20)[:, -1:]
        res["superposition_error_20_steps"][k] = float(rel(f(s1 + s2), f(s1) + f(s2)).median())

    # long run: does the predicted field ever gain energy? (0.82 s)
    long = 500
    res["long_run"] = {}
    for split, maker, seed in (("test", random_room, 31), ("unseen shapes", ood_room, 32)):
        room, s0 = test_set(maker, 40, seed, DEV)
        e0 = room.energy(s0)
        x, y = random_air_points(room.air, 1, torch.Generator().manual_seed(seed))
        at = (y[:, 0].long() * 128 + x[:, 0].long())
        mic = lambda s: s[:, 0].flatten(1).gather(1, at[:, None])[:, 0]
        rows = {}
        for k in [*nets, "Solver"]:
            step = stepper(nets[k], room) if k in nets else (lambda s: room.advance(s, STEPS))
            s, es, hs = s0, [], []
            for _ in range(long):
                s = step(s)
                es.append(room.energy(s) / e0)
                hs.append(mic(s))
            rows[k] = (torch.stack(es, 1).cpu().numpy(), torch.stack(hs, 1).cpu().numpy())
        ref = rows["Solver"][0]
        out = {}
        if nets["Gated FNO"].conserve:        # the same network without the energy limit
            s, es, step = s0, [], stepper(load(a.gated, DEV, limit=False), room)
            for _ in range(long):
                s = step(s)
                es.append(room.energy(s) / e0)
            rows["Gated FNO without energy limit"] = (torch.stack(es, 1).cpu().numpy(),)
        for k in [k for k in rows if k != "Solver"]:
            e = rows[k][0]
            out[k] = dict(rooms_with_energy_above_start=int((np.nan_to_num(e, nan=1e9) > 1.02).any(1).sum()), rooms=40,
                          median_level_error_db_at_minus_30_db=float(np.nanmedian([abs(10 * np.log10(abs(x[i]) / y[i]))
                              for x, y in zip(e, ref) if (i := int(np.argmax(y < 1e-3))) > 0])))
        res["long_run"][split] = out
        curves["energy " + split] = {k: v[0] for k, v in rows.items()}

    # stability of the linear operators without the energy limit: growth factor of the worst mode, 40 rooms
    res["growth_per_step"] = {}
    room, _ = test_set(ood_room, 40, 72, DEV)
    for name, path in (("final model, unseen shapes", a.gated), ("before self-generated states, unseen shapes", "runs/gated2/model.pt")):
        if Path(path).exists():
            g = growth_per_step(stepper(load(path, DEV, limit=False), room), (40, 2, 128, 128), room.air)
            res["growth_per_step"][name] = dict(median=float(np.median(g)), worst=float(g.max()), rooms_above_1_001=int((g > 1.001).sum()))
    room, _ = test_set(random_room, 40, 71, DEV)
    for name, path in (("final model", a.gated), ("before self-generated states", "runs/gated2/model.pt"), ("4.5 min, with conservation", "runs/ab_full/model.pt"),
                       ("4.5 min, without conservation", "runs/ab_noconserve/model.pt")):
        if Path(path).exists():
            g = growth_per_step(stepper(load(path, DEV, limit=False), room), (40, 2, 128, 128), room.air)
            res["growth_per_step"][name] = dict(median=float(np.median(g)), worst=float(g.max()), rooms_above_1_001=int((g > 1.001).sum()))
    g = growth_per_step(lambda s: room.advance(s, STEPS), (40, 2, 128, 128), room.air)
    res["growth_per_step"]["solver"] = dict(median=float(np.median(g)), worst=float(g.max()))

    # same training time, one change at a time
    res["ablation"] = {}
    for name, run in (("full model", "ab_full"), ("no flow conservation", "ab_noconserve"),
                      ("extra closed-form open-air layer", "ab_free"), ("standard FNO", "v_lr2"), ("standard FNO, higher rate", "v_lr5")):
        path = ROOT / "runs" / run / "model.pt"
        if path.exists():
            room, s0 = test_set(random_room, 50, 5150, DEV)
            e = rel(load(path, DEV, limit=False).rollout(s0, room.air, room.beta, 40), truth(room, s0, 40)).median(0).values
            res["ablation"][name] = {str(m): float(e[m - 1]) for m in (1, 10, 40)}

    # reverberation time at a microphone, sampled every solver step pair via staggered runs
    room, s0 = test_set(random_room, 30, 55, DEV)
    x, y = random_air_points(room.air, 1, torch.Generator().manual_seed(8))
    at = y[:, 0].long() * 128 + x[:, 0].long()
    net, frames = nets["Gated FNO"], 250
    step = stepper(net, room)
    h = {"fno": torch.zeros(30, frames * 8), "fdtd": torch.zeros(30, frames * 8)}
    s = s0
    for j in range(8):
        f, r = s, s
        for i in range(frames):
            h["fno"][:, i * 8 + j] = f[:, 0].flatten(1).gather(1, at[:, None])[:, 0].cpu()
            h["fdtd"][:, i * 8 + j] = r[:, 0].flatten(1).gather(1, at[:, None])[:, 0].cpu()
            f, r = step(f), room.advance(r, STEPS)
        s = room.advance(s, 2)
    fs = 1 / (2 * DT)
    hp = lambda v: v - np.convolve(np.pad(v, 60, mode="edge"), np.ones(121) / 121, "valid")   # drop the static offset
    a1 = [(t20(hp(u), fs), t20(hp(v), fs)) for u, v in zip(h["fno"].double().numpy(), h["fdtd"].double().numpy())]
    ok = np.array([p for p in a1 if np.isfinite(p).all()])
    res["reverberation"] = dict(rooms=len(ok), median_relative_error=float(np.median(np.abs(ok[:, 0] / ok[:, 1] - 1))),
                                p90_relative_error=float(np.quantile(np.abs(ok[:, 0] / ok[:, 1] - 1), .9)),
                                solver_range_s=[float(ok[:, 1].min()), float(ok[:, 1].max())])

    out = ROOT / "docs/results"
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(res, indent=1))
    torch.save(dict(curves=curves, examples=examples, t20=ok), ROOT / "runs/eval.pt")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    t = time.time()
    main()
    print(f"{time.time() - t:.0f} s")
