# Real-Time Room Acoustics with a Fourier Neural Operator

**A neural operator learns the wave equation in rooms of any shape and runs live in the browser:
draw walls, pick how much they absorb, and watch sound reflect, diffract and interfere at 60 frames
per second, next to the classical solver it was trained on.**

A network that predicts one static field is a regression problem. A wave is harder: the network has
to be applied to its own output hundreds of times, so small errors can grow without limit. This
project covers the whole path: a verified wave solver, endless training data generated on the GPU,
an operator with the physics of rooms built in, tests against two baselines, and a custom
WebGPU engine for the demo.

**Result.** On 100 unseen rooms the predicted field differs from the solver by 6.5% (median) after
66 ms, when the sound has crossed the room almost four times. A standard FNO of the same size is at 49%. The
error is about the same (6.6%) for wall shapes that never appeared in training. Part of that gap comes
from two physics corrections applied after each step: given the same corrections, the standard FNO
improves from 45% to 29% on a second set of rooms, where the gated network is at 6.1%. The classical
solver is still faster in 2D, and some rooms are much harder than the median; see
[Second check](#second-check-on-fresh-rooms) and [Where it fails](#where-it-fails).

**[Open the live demo](https://ozgurdenizakgun.github.io/fno-room-acoustics/)** (14 MB, needs WebGPU)

[![Double slit in the live demo](docs/figures/demo.jpg)](https://ozgurdenizakgun.github.io/fno-room-acoustics/)

The demo runs in current Chrome, Edge or Safari on a computer. `docs/demo.html` is the same page as a
single file with the network inside, for offline use. All results here are simulated, none are
measured.

```mermaid
flowchart LR
    A[Random rooms<br/>walls, boxes, discs, bars] --> B[Wave solver<br/>FDTD, on the GPU]
    B --> C[Endless pool<br/>1024 rooms in motion]
    C --> D[Gated FNO<br/>1 step = 16 solver steps]
    D --> E[Evaluation<br/>rollouts, stability, reverberation]
    D --> F[WebGPU engine<br/>live demo]
    D -. its own states .-> C
```

## Scope

| | |
|---|---|
| Equation | 2D linear wave equation, c = 343 m/s |
| Room | 6 x 6 m inside a 128 x 128 grid of 5 cm cells |
| Walls | Any shape; absorption from about 1% to 99% at normal incidence (demo: concrete 2%, foam 94%) |
| Frequency | Up to about 700 Hz (pulses), 100-600 Hz (tone) |
| Network step | 16 solver steps, 1.65 ms |
| Training shapes | Partitions with gaps, boxes, discs, tilted bars |
| Unseen shapes | Elliptical shells, pillar grids, stepped diffusers, freehand curves |

## Physics in the architecture

**Linear in the sound, nonlinear only in the walls.** The wave equation is linear in the pressure
field, so the network is too. A small CNN reads the room once and produces gate fields. Every time
step then uses only Fourier layers, 3 x 3 convolutions and multiplication by those gates. Two sounds
played together give the sum of both: the violation is 0.00015% after 20 steps, against 10% for the
standard FNO. This is also what makes the steady speaker tone in the demo possible, because its
response can be added to any other sound.

**Conserved air flow.** The solver keeps one quantity constant for any wall absorption: the net
volume flow, Q = Σ (λq + a(pⁿ + pⁿ⁻¹)). In a rigid room uniform pressure belongs to a defective double
eigenvalue 1, so a network error ε there grows like (1 + √ε)ⁿ, not (1 + ε)ⁿ. The browser showed this as
a slow pressure drift. A linear projection after every step now carries Q over exactly.

**Energy limit.** A passive room cannot create sound. If a step would return more energy than it
received, the field is scaled down to the incoming energy. This acts only at inference, does not
change the errors below, and commutes with changing the loudness, but superposition is only exact
while the limit is idle.

| Change, same 4.5 min of training | 1 step | 10 steps | 40 steps |
|---|---|---|---|
| Gated FNO with conserved flow | 2.5% | 13% | **21%** |
| without conserved flow | 2.6% | 15% | 33% |
| with an exact open-air layer added | 3.7% | 69% | diverges |
| Standard FNO (better of two learning rates) | 9.0% | 42% | 78% |

The third row is a negative result worth keeping. Open air has a closed-form solution in Fourier
space, so building it in looked like free accuracy. It made rollouts explode: the layer passes high
wavenumbers undamped, and every wall edge feeds them.

## Results

Median relative L2 error over 100 rooms, 90th percentile in brackets. Each room starts with one pulse.
The networks are scored on both state channels (pressure and its time difference), the coarse solver on
pressure only; scoring everything on pressure does not change the picture, see below.

| Rooms like the training set | 1.6 ms | 16 ms | 66 ms | 99 ms |
|---|---|---|---|---|
| **Gated FNO** (5.36 M parameters) | 1.0% (6.9%) | 3.6% (12%) | **6.5%** (23%) | **6.9%** (22%) |
| Standard FNO (5.33 M) | 4.2% (16%) | 20% (44%) | 49% (240%) | 75% (495%) |
| Solver on a grid twice as coarse | 7.3% (28%) | 58% (84%) | 123% (165%) | 137% (223%) |

| Unseen wall shapes | 1.6 ms | 16 ms | 66 ms | 99 ms |
|---|---|---|---|---|
| **Gated FNO** | 1.2% (7.7%) | 4.7% (16%) | **6.6%** (28%) | **7.4%** (36%) |
| Standard FNO | 5.1% (19%) | 22% (69%) | 66% (460%) | 91% (1574%) |
| Solver on a grid twice as coarse | 9.2% (33%) | 60% (112%) | 111% (191%) | 125% (253%) |

![Error over time](docs/figures/error_over_time.png)

A typical room with a wall shape the network has never seen (median error of ten, not the best one):

![Unseen room](docs/figures/example_unseen.png)

**Reverberation time.** Measured from the decay at a random microphone in 30 rooms, the network is
within 0.4% of the solver (median) and within 9% in nine rooms out of ten. The solver values range
from 0.07 to 0.94 s. Two rooms fail: 0.22 s instead of 0.33 s, and 0.09 s instead of 0.71 s.

**Long runs.** Over 0.82 s the energy never rises more than 2% above its starting value in 80 rooms.
Without the energy limit it did in 4 of them, for the standard FNO in 37.

### Second check on fresh rooms

`scripts/crosscheck.py` repeats the 66 ms measurement on 300 + 300 rooms with new seeds, because the
rooms above were evaluated several times during development.

| Error at 66 ms, median (90th percentile) | Like the training set | Unseen shapes |
|---|---|---|
| **Gated FNO** | **6.1%** (22%) | **7.1%** (23%) |
| Gated FNO, pressure only | 5.3% (17%) | 6.2% (17%) |
| Standard FNO | 45% (168%) | 59% (328%) |
| Standard FNO with our flow correction and energy limit | 29% (70%) | 32% (70%) |
| Coarse solver, pressure only | 113% (180%) | 114% (177%) |

The 95% interval of the gated median, from the choice of rooms alone, is 5.3-7.1% and 6.2-8.3%. The
fourth row adds the corrections to the finished standard FNO. One *trained* with them was not tested and
could do better. The script also solves ten rooms with a separately written double-precision solver,
which agrees with `roomfno/fdtd.py` to better than 1e-4.

### Training

Both networks got 75 min of one-step training and 45 min with up to four steps unrolled, on an Apple
M6. A last 40 min stage fed the networks states they had produced themselves, so that slowly growing
errors appear in the training data. On 40 rooms like the training set it cut the fastest growth in the
gated network from 2.6% to 0.7% per step. The solver itself reads 0.5% by this measure, probably because
it also picks up the harmless linear drift of uniform pressure, so counts of slowly growing rooms say
little. On unseen shapes the worst room did not improve (32% to 40% per step, a sealed pocket). The
median error hardly moved either (6.4% to 6.1% on the 300 fresh rooms, within the interval above). The
same stage made the standard FNO worse on the validation rooms, so
the tables use its better, earlier version.

## Speed, honestly

| In the browser, Apple M6 | Time for 1.65 ms of sound |
|---|---|
| Network, one step | 0.9 ms |
| Solver, 16 steps | 0.07 ms |

The network keeps up with 60 frames per second easily, but the solver is about 12 times faster. A 2D
wave equation on a small grid is the best case for a classical solver: five-point stencil, no system
to solve. Operators can pay off where one solver step is expensive or the step limit is severe, such
as 3D, implicit or multiscale problems. This project shows the method and its failure modes, not a
speedup.

The demo needs one network evaluation per frame: eight copies of the field, staggered by two solver
steps, take turns. After each edit the solver fills the first 1.4 ms of them, then the network
continues alone.

## Where it fails

- **Hard rooms.** One room in ten has over 22% error at 99 ms. Many thin columns are difficult: the
  demo's "Columns" room reaches 21% after 100 ms.
- **Late decay.** Errors are relative to the current sound level. Once the sound has dropped by 40 dB
  or more, what is left in the network's field can be mostly error. The energy limit keeps it small,
  it does not make it right. The demo shows the difference live.
- **Sealed pockets.** Two of the unseen rooms contain closed air pockets of a few cells. Sound cannot
  enter them, the network leaks into them, and without the energy limit one grows by 40% per step.
  The demo treats closed pockets under 0.4 m² as wall. The tables keep these rooms.
- **Phase counts.** The L2 error punishes a correct wave that arrives slightly late. This is also why
  the coarse solver scores so badly.
- **Model limits.** 2D, one absorption value for all frequencies, no air absorption, stair-stepped
  walls, nothing above about 700 Hz. It is not a tool for designing real rooms.
- **One seed, uneven tuning.** Every network was trained once, so small differences between rows mean
  little. The gated network also got more design and size trials than the standard FNO, which got two
  learning rates.

## Run it

```bash
conda env create -f environment.yml && conda activate waveroom
python -m pytest                      # 15 tests
./scripts/train_all.sh                # about 4.5 h: both networks and the ablations
./scripts/finetune.sh                 # 80 min: last stage
python scripts/evaluate.py            # docs/results/metrics.json
python scripts/crosscheck.py | tee docs/results/crosscheck.txt   # 5 min
python scripts/figures.py
python scripts/export_web.py && python scripts/build_demo.py
```

The trained weights are in `models/`, so the tests, the second check and the export work without training.
`evaluate.py` does too, but it overwrites `metrics.json`, and the ablation and growth rows need the
checkpoints that `train_all.sh` writes to `runs/`. The pinned versions in `environment.yml` are the ones
used for the results; `docs/results/training_logs/` holds the log of every run.

The solver tests compare against theory: energy conservation in a rigid room, the eigenfrequency of
a box, second-order convergence to the analytic free field, the reflection coefficient of each wall
material, and the conserved flow. To run the demo from source, export the weights as above, serve `web/` (`python -m http.server -d web`) and open
`selftest.html`. It checks the WebGPU engine against stored PyTorch outputs, including a case where the
energy limit is active.

| Path | Content |
|---|---|
| `roomfno/fdtd.py` | Wave solver, materials, energy and flow |
| `roomfno/geometry.py` | Random rooms, training and unseen shapes |
| `roomfno/model.py` | Gated and standard FNO |
| `roomfno/pool.py`, `train.py` | Endless data and training |
| `scripts/` | Training, evaluation, second check, figures, export |
| `web/` | WebGPU engine, page and self-test |
| `models/` | Trained weights |

## References

- Li et al., *Fourier Neural Operator for Parametric Partial Differential Equations*, ICLR 2021.
- Kowalczyk and van Walstijn, *Room Acoustics Simulation Using 3-D Compact Explicit FDTD Schemes*, IEEE TASLP 2011.
