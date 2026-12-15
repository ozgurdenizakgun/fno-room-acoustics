"""Train an operator on the endless pool. Stops cleanly on a time budget or low battery."""
from __future__ import annotations

import argparse
import copy
import json
import math
import re
import subprocess
import time
from pathlib import Path

import torch

from .geometry import random_room
from .model import STEPS, build, n_params
from .pool import Pool, test_set


def rel(pred, target):
    """Relative L2 error per sample and step over both state channels."""
    num = (pred - target).square().sum((-1, -2, -3))
    return (num / (target.square().sum((-1, -2, -3)) + 1e-12)).sqrt()


def battery():
    """Battery percent, or 100 on mains power / other systems."""
    try:
        out = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout
    except OSError:
        return 100
    m = re.search(r"(\d+)%", out)
    return int(m[1]) if m and "Battery Power" in out else 100


@torch.no_grad()
def validate(model, room, s0, n=40):
    truth, s = [], s0
    for _ in range(n):
        s = room.advance(s, STEPS)
        truth.append(s)
    e = rel(model.rollout(s0, room.air, room.beta, n), torch.stack(truth, 1)).median(0).values
    return {str(k): round(e[k - 1].item(), 4) for k in (1, 5, 10, 20, 40) if k <= n}


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--out", required=True)
    a.add_argument("--kind", default="gated")
    a.add_argument("--width", type=int, default=24)
    a.add_argument("--modes", type=int, default=24)
    a.add_argument("--depth", type=int, default=4)
    a.add_argument("--free", action="store_true", help="ablation: add the closed-form open-air layer")
    a.add_argument("--no-conserve", action="store_true", help="ablation: drop the exact flow constraint")
    a.add_argument("--minutes", type=float, default=6)
    a.add_argument("--batch", type=int, default=16)
    a.add_argument("--lr", type=float, default=2e-3)
    a.add_argument("--pool", type=int, default=1024)
    a.add_argument("--unroll", type=int, default=1, help="final unroll length; reached in stages")
    a.add_argument("--own", type=int, default=0, help="rooms advanced by the network itself, to remove slowly growing modes")
    a.add_argument("--init", help="checkpoint to continue from")
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--min-battery", type=int, default=25)
    args = a.parse_args()

    torch.manual_seed(args.seed)
    dev = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.init:
        ck = torch.load(args.init, map_location="cpu", weights_only=True)
        model = build(ck["cfg"])
        model.load_state_dict(ck["ema"])
    else:
        cfg = dict(kind=args.kind, width=args.width, modes=args.modes, depth=args.depth)
        if args.kind == "gated":
            cfg.update(free=args.free, conserve=not args.no_conserve)
        model = build(cfg)
    model = model.to(dev)
    ema = copy.deepcopy(model).requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=1e-5)
    pool = Pool(args.pool, 1000 + args.seed, dev, own=args.own)
    vroom, vs0 = test_set(random_room, 32, 777, dev)
    log = open(out / "log.jsonl", "w")
    print(f"{model.cfg} params={n_params(model):,} device={dev}", flush=True)

    start, budget, it, last = time.time(), args.minutes * 60, 0, time.time()
    running = torch.zeros((), device=dev)
    while True:
        frac = (time.time() - start) / budget
        stop = frac >= 1 or (it % 200 == 0 and battery() < args.min_battery)
        if stop or (it and it % 500 == 0):
            val = validate(ema.eval(), vroom, vs0)
            rec = dict(it=it, min=round((time.time() - start) / 60, 1), loss=round(running.item() / max(1, (it - 1) % 500 + 1), 5),
                       unroll=u if it else 0, val=val, batt=battery())
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n"); log.flush()
            torch.save(dict(cfg=model.cfg, ema={k: v.cpu() for k, v in ema.state_dict().items()}, it=it), out / "model.pt")
            running.zero_()
            if stop:
                break
        warm = min(1, (it + 1) / 300)
        for g in opt.param_groups:
            g["lr"] = args.lr * warm * (0.5 * (1 + math.cos(math.pi * min(frac, 1))) + 0.01)
        u = 1 + int(min(frac / 0.8, 0.999) * args.unroll)
        bs = max(4, args.batch // u)
        room, s0, target = pool.batch(bs, u)
        pred = model.rollout(s0, room.air, room.beta, u)
        loss = rel(pred, target).mean()
        if args.own:
            keep = torch.from_numpy(~pool.renewed).to(dev)
            pool.feed(pool.last[keep], pred[:len(keep), -1].detach()[keep])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        running += loss.detach()
        d = min(0.999, (1 + it) / (10 + it))
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), 1 - d)
        it += 1


if __name__ == "__main__":
    main()
