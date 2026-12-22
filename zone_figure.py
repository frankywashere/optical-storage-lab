"""Illustrate detector geometry with the measured outputs of the paired simulation."""

from pathlib import Path
import json
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Wedge

root = Path(__file__).parent / "next_results"
runs = json.loads((root / "files.json").read_text())
dense = [r for r in runs if r["degree"] == 51]
navy = "#12344a"
caption = "#435e70"
blue = "#2f639b"
green = "#037568"
palette = ["#93d5cc", "#4aada7", "#197e86", "#19485b"]
fig = plt.figure(figsize=(10.2, 5.05), dpi=165)
fig.text(
    0.04,
    0.915,
    "A different way to measure the same returning light",
    fontsize=18,
    weight=600,
    color=navy,
)
fig.text(
    0.04,
    0.852,
    "Same written marks and photon budget   /   Three files of 32 KiB each   /   188 GB encoding trial",
    fontsize=10.8,
    color=caption,
)
for j in range(2):
    ax = fig.add_axes([0.045 + 0.24 * j, 0.38, 0.205, 0.4])
    ax.axis("off")
    ax.set_aspect("equal")
    ax.set_xlim(-1.04, 1.04)
    ax.set_ylim(-1.04, 1.04)
    for k in range(4):
        b = np.sqrt((k + 1) / 4) if j else 1
        a = np.sqrt(k / 4) if j else 0
        ax.add_patch(
            Wedge(
                (0, 0),
                b,
                90 * k if not j else 0,
                90 * k + 90 if not j else 360,
                width=b - a,
                facecolor=palette[k],
                ec="white",
                lw=1.4,
            )
        )
    center = 0.1475 + 0.24 * j
    fig.text(
        center,
        0.325,
        ["Four quarters", "Four rings"][j],
        ha="center",
        fontsize=12,
        weight=600,
        color=navy,
    )
    fig.text(
        center,
        0.255,
        ["0 of 3 files recovered", "3 of 3 files recovered"][j],
        ha="center",
        fontsize=10.3,
        color=(blue, green)[j],
    )
ax = fig.add_axes([0.578, 0.355, 0.36, 0.373])
ax.set_xlim(0, 1.8)
ax.set_ylim(-0.47, 2.63)
for k, seed in enumerate(sorted(set(r["seed"] for r in dense))):
    for j in range(2):
        value = next(
            r["ber_percent"]
            for r in dense
            if r["seed"] == seed and r["rings"] == bool(j)
        )
        y = 2 - k + 0.16 - 0.32 * j
        ax.barh(y, value, height=0.226, color=(blue, green)[j])
        ax.text(
            value + 0.038, y, f"{value:.2f}%", va="center", fontsize=9.5, color=navy
        )
ax.set_yticks([2, 1, 0], ["File 1", "File 2", "File 3"], fontsize=10, color=navy)
ax.set_xticks([])
ax.spines[:].set_visible(False)
ax.tick_params(axis="both", length=0, pad=6)
fig.text(
    0.534, 0.756, "Bit errors before correction", fontsize=12, weight=600, color=navy
)
fig.text(0.575, 0.261, "■  Quarters", fontsize=10.5, color=blue)
fig.text(0.75, 0.261, "■  Rings", fontsize=10.5, color=green)
fig.text(
    0.04,
    0.134,
    "Rings separate the centre of the return beam from its outer edges. The reader uses those signals",
    fontsize=11,
    color=navy,
)
fig.text(
    0.04,
    0.076,
    "to estimate mark size and position. The capacity assumes four layers with identical performance.",
    fontsize=11,
    color=navy,
)
fig.savefig(root / "reader.png")
