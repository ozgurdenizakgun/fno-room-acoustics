#!/bin/sh
# Last stage, 40 min per architecture: half of each batch comes from states the network made itself.
set -e
PY=${PY:-python}
$PY -m roomfno.train --out runs/gated3 --init runs/gated2/model.pt --lr 7e-4 --unroll 2 --own 256 --seed 7 --batch 12 --minutes 40
cp runs/gated3/model.pt models/gated.pt
echo GATED3 DONE
$PY -m roomfno.train --out runs/vanilla3 --init runs/vanilla2/model.pt --lr 7e-4 --unroll 2 --own 256 --seed 7 --batch 12 --minutes 40
# This stage made the standard FNO worse on the validation rooms (55% -> 74% after 40 steps),
# so models/vanilla.pt stays at stage two, its best version.
echo ALL DONE
