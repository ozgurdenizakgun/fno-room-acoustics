"""Pack a GatedFNO checkpoint for the WebGPU engine (half precision, base64 JSON)
and write a small PyTorch fixture that the browser must reproduce."""
import argparse
import base64
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from roomfno.geometry import batch_rooms, empty_room, random_room          # noqa: E402
from roomfno.fdtd import Room                    # noqa: E402
from roomfno.model import load                    # noqa: E402
from roomfno.pool import test_set                 # noqa: E402


def b64(a, dtype):
    return base64.b64encode(np.ascontiguousarray(a, dtype=dtype).tobytes()).decode()


def conv_blocks(w):
    """(out, in, k, k) -> [out/4][ky][kx][in/4] column-major mat4x4."""
    o, i, k, _ = w.shape
    return w.reshape(o // 4, 4, i // 4, 4, k, k).transpose(0, 4, 5, 2, 3, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/gated.pt")
    ap.add_argument("--out", default="web/weights.json")
    ap.add_argument("--fixture", default="web/fixture.json")
    a = ap.parse_args()
    net = load(a.model)
    c, d = net.width, net.depth
    tensors, layers = {}, []
    convs = [m for m in net.encoder if isinstance(m, torch.nn.Conv2d)]
    for i, m in enumerate(convs):
        w = m.weight.detach().numpy()
        if w.shape[1] % 4:                # three input features -> pad to four
            w = np.pad(w, ((0, 0), (0, 4 - w.shape[1] % 4), (0, 0), (0, 0)))
        tensors[f"enc{i}.w"], tensors[f"enc{i}.b"] = conv_blocks(w), m.bias.detach().numpy()
        layers.append({"in": w.shape[1], "out": w.shape[0], "size": w.shape[2], "dilation": m.dilation[0], "act": i < len(convs) - 1})
    tensors["lift"] = net.lift.weight.detach().numpy()[:, :, 0, 0].reshape(c // 4, 4, 2).transpose(0, 2, 1)
    tensors["head"] = net.head.weight.detach().numpy()[:, :, 0, 0].reshape(2, c // 4, 4).transpose(1, 2, 0)
    for i in range(d):
        w = net.spectral[i].weight.detach().numpy()             # re/im, in, out, row, kx
        w = w.reshape(2, c // 4, 4, c // 4, 4, w.shape[3], w.shape[4])
        tensors[f"spec{i}"] = w.transpose(5, 6, 3, 1, 0, 2, 4)  # row, kx, out, in, re/im, column, row
        tensors[f"loc{i}"] = conv_blocks(net.local[i].weight.detach().numpy())
    blob = dict(cfg=net.cfg, encoder=layers, tensors={k: b64(v, "<f2") for k, v in tensors.items()})
    Path(a.out).write_text(json.dumps(blob))

    room, s0 = test_set(random_room, 2, 4242, "cpu")
    with torch.no_grad():
        # second case: an empty room with a slowly growing mode, where the energy limit acts
        air, beta = batch_rooms(lambda rng, n: empty_room(n, 0.03), None, 1, 128, "cpu")
        room.air[1], room.beta[1] = air[0], beta[0]
        room = Room(room.air, room.beta)
        net.limit, s = False, torch.randn(1, 2, 128, 128, generator=torch.Generator().manual_seed(0)) * air[:, None]
        gates, flow = net.encode(air, beta), net.flow_weights(air, beta)
        for _ in range(300):
            s = net.propagate(s, gates, air, flow)
            s = s / s.abs().max()
        free, net.limit = net.propagate(s, gates, air, flow), True
        print(f"energy ratio of one step without the limit: {(room[1:].energy(free) / room[1:].energy(s)).item():.4f}")
        s0[1] = s[0]
        y = net.rollout(s0, room.air, room.beta, 10)
    fx = [dict(air=b64(room.air[i], "<f4"), beta=b64(room.beta[i], "<f4"), s0=b64(s0[i].permute(1, 2, 0), "<f4"),
               y1=b64(y[i, 0].permute(1, 2, 0), "<f4"), y10=b64(y[i, 9].permute(1, 2, 0), "<f4"),
               ref=b64(room[i:i + 1].advance(s0[i:i + 1], 160)[0].permute(1, 2, 0), "<f4")) for i in range(2)]
    Path(a.fixture).write_text(json.dumps(fx))
    print(f"{a.out}: {Path(a.out).stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
