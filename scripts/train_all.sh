#!/bin/sh
# Full training. Both architectures get the same time: 75 min one-step, 45 min multi-step.
# Then short ablations with 4.5 min each. About 4.5 h on an Apple M6.
set -e
PY=${PY:-python}
mkdir -p models
$PY -m roomfno.train --out runs/gated1 --lr 5e-3 --minutes 75
$PY -m roomfno.train --out runs/gated2 --init runs/gated1/model.pt --lr 1e-3 --unroll 4 --minutes 45
cp runs/gated2/model.pt models/gated.pt
echo GATED DONE
$PY -m roomfno.train --out runs/v_lr2 --kind vanilla --lr 2e-3 --minutes 4.5
$PY -m roomfno.train --out runs/v_lr5 --kind vanilla --lr 5e-3 --minutes 4.5
LR=$($PY - <<'P'
import json
f = lambda n: json.loads(open(f"runs/{n}/log.jsonl").read().splitlines()[-1])["loss"]
print("5e-3" if f("v_lr5") < f("v_lr2") else "2e-3")
P
)
echo "standard FNO learning rate: $LR"
$PY -m roomfno.train --out runs/vanilla1 --kind vanilla --lr $LR --minutes 75
$PY -m roomfno.train --out runs/vanilla2 --init runs/vanilla1/model.pt --lr 1e-3 --unroll 4 --minutes 45
cp runs/vanilla2/model.pt models/vanilla.pt
$PY -m roomfno.train --out runs/ab_full --lr 5e-3 --minutes 4.5
$PY -m roomfno.train --out runs/ab_noconserve --no-conserve --lr 5e-3 --minutes 4.5
$PY -m roomfno.train --out runs/ab_free --free --lr 5e-3 --minutes 4.5
echo ALL DONE
