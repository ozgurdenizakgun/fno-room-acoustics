"""Figures for the README from runs/eval.pt (written by evaluate.py)."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from roomfno.fdtd import DT            # noqa: E402
from roomfno.model import STEPS        # noqa: E402

MS = STEPS * DT * 1000
WAVE = LinearSegmentedColormap.from_list("wave", ["#0b7a80", "#8fd0d0", "#ffffff", "#f0a78a", "#b8442a"])
COL = {"Gated FNO": "#b8442a", "Standard FNO": "#7a6a9b", "Coarse solver": "#0b7a80"}
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 160})


def main():
    d = torch.load(ROOT / "runs/eval.pt", weights_only=False)
    out = ROOT / "docs/figures"
    out.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4), sharey=True)
    for ax, split in zip(axes, ("test", "unseen shapes")):
        for k, e in d["curves"][split].items():
            t = np.arange(1, e.shape[1] + 1) * MS
            ax.plot(t, np.median(e, 0) * 100, color=COL[k], lw=2)
            ax.fill_between(t, *np.quantile(e, [.25, .75], 0) * 100, color=COL[k], alpha=.15, lw=0)
            ax.annotate(k, (t[-1], np.median(e, 0)[-1] * 100), xytext=(4, {"Coarse solver": 5, "Standard FNO": -5}.get(k, 0)), textcoords="offset points", color=COL[k], va="center")
        ax.set(title="Rooms like the training set" if split == "test" else "Wall shapes never trained on", xlabel="Simulated time (ms)", yscale="log")
        ax.margins(x=0)
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:g}")
    axes[0].set_ylabel("Relative error (%)\nmedian and middle half of rooms")
    fig.tight_layout(w_pad=7)
    fig.savefig(out / "error_over_time.png", bbox_inches="tight")

    for split, name in (("test", "example_test"), ("unseen shapes", "example_unseen")):
        air, t, y = d["examples"][split]
        steps = [4, 14, 29, 59]
        e = d["curves"][split]["Gated FNO"][:10, 29]
        i = int(np.argsort(e)[5])          # a typical room, not the best one
        fig, ax = plt.subplots(3, 4, figsize=(10, 7.9))
        for c, s in enumerate(steps):
            lim = np.quantile(np.abs(t[i, s].numpy()), .995)
            for r, (img, lab) in enumerate(((t[i, s], "Solver"), (y[i, s], "Network"), (5 * (y[i, s] - t[i, s]), "Difference × 5"))):
                a = np.ma.masked_where(air[i].numpy() == 0, img.numpy())
                ax[r, c].set_facecolor("#3a3438")
                ax[r, c].imshow(a, cmap=WAVE, vmin=-lim, vmax=lim)
                ax[r, c].set(xticks=[], yticks=[])
                if c == 0:
                    ax[r, c].set_ylabel(lab)
                if r == 0:
                    ax[r, c].set_title(f"{(s + 1) * MS:.0f} ms", fontsize=11)
        fig.tight_layout()
        fig.savefig(out / f"{name}.png", bbox_inches="tight")


if __name__ == "__main__":
    main()
