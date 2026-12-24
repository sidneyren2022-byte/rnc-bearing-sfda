"""Draw independent diagnostic plots from the archived paired contrasts."""

import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def render(root, out):
    with (root / "08_pair_direction.csv").open() as f:
        data = [r for r in csv.DictReader(f) if r["effect"] == "mask"]
    tasks = [("P0", "P1"), ("P1", "P0"), ("P0", "P2"), ("P2", "P0")]
    for field, title in [
        ("false_alarm_pp", "Healthy false alarms"),
        ("macro_f1_pp", "Macro F1"),
    ]:
        fig, axs = plt.subplots(1, 2, figsize=(8, 6), layout="constrained")
        limit = max(
            abs(float(r[field])) for r in data if r["role"] in ("seen", "unseen")
        )
        for ax, role, label in zip(
            axs, ["seen", "unseen"], ["Adaptation bearings", "Held-out bearings"]
        ):
            cells = {
                (int(r["pair"]), r["source"], r["target"]): float(r[field])
                for r in data
                if r["role"] == role
            }
            assert len(cells) == 40
            v = np.array([[cells[i, a, b] for a, b in tasks] for i in range(1, 11)])
            im = ax.imshow(v, cmap="RdBu_r", aspect="auto", vmin=-limit, vmax=limit)
            ax.set_xticks(range(4), [a + "→" + b for a, b in tasks])
            ax.set_yticks(range(10), range(1, 11))
            ax.set(ylabel="Pair", title=label)
            for (i, j), value in np.ndenumerate(v):
                ax.text(
                    j,
                    i,
                    f"{value:+.1f}",
                    ha="center",
                    va="center",
                    color="white" if abs(value) > 0.55 * limit else "#151515",
                )
        fig.colorbar(im, ax=axs, label="Change (percentage points)", shrink=0.8)
        fig.suptitle(f"{title} • Average effect of masking", weight="bold")
        for ext in ("pdf", "png"):
            fig.savefig(out / f"{field}.{ext}", dpi=220)
        plt.close(fig)
