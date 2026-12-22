"""Render a physical scale drawing from the heat model for the report."""

import numpy as np
from matplotlib import use

use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from pathlib import Path
from scipy.special import expit
from medium import FORMATS, grid, heat_tables, tile_heat, medium_for
from dataclasses import replace

ink = "#122E42"
muted = "#435D6C"
color = LinearSegmentedColormap.from_list("thermal", ["#EFF5F4", "#85C8C0", "#075466"])
fig = plt.figure(figsize=(11, 7.05), dpi=175, facecolor="#ffffff")
fig.text(
    0.055,
    0.94,
    "How one laser could encode five bits",
    fontsize=22,
    color=ink,
    weight=600,
)
fig.text(
    0.055,
    0.894,
    "Eight pulse energies change the size. Four firing times move the mark along the track.",
    color=muted,
    fontsize=13,
)
f = FORMATS["extra32"]
m = replace(medium_for(f), grid=7)
x, y, _ = grid(f, m)
tables = heat_tables(f, m)
ids = np.arange(32).reshape(8, 4).T
marks = tile_heat(tables, ids, ids, ids)
rows = expit((marks - m.threshold) / m.transition).reshape(4, 8, -1, len(np.unique(x)))
arr = rows.transpose(0, 2, 1, 3).reshape(4 * rows.shape[2], -1)
ax = fig.add_axes([0.176, 0.156, 0.785, 0.625])
ax.imshow(
    arr,
    cmap=color,
    vmin=0,
    vmax=1,
    extent=[0, 8, 0, 4],
    aspect="auto",
    interpolation="bilinear",
)
for i in range(1, 8):
    ax.axvline(i, c="white", lw=4)
for i in range(1, 4):
    ax.axhline(i, c="white", lw=4)
for i in range(8):
    ax.axvline(i + 0.5, c="#D7873E", lw=1.2, dashes=(2.3, 2.7))
ax.set_xticks(np.arange(8) + 0.5, [str(k) for k in range(1, 9)])
ax.xaxis.tick_top()
ax.set_yticks([3.5, 2.5, 1.5, 0.5], ["Earliest", "Early", "Late", "Latest"])
ax.tick_params(axis="both", colors=ink, labelsize=12, length=0, pad=10)
for a in ax.spines.values():
    a.set_visible(False)
fig.text(0.055, 0.823, "Firing time", fontsize=11, weight=600, color=muted)
fig.text(0.176, 0.845, "Pulse energy", fontsize=11, color=ink, weight=600)
fig.text(0.96, 0.845, "Low   →   high", ha="right", fontsize=11, color=muted)
fig.text(
    0.055,
    0.086,
    "Each box spans 291 nm along the track and 320 nm across. The dashed line marks the centre.",
    fontsize=11.4,
    color=ink,
)
fig.text(
    0.055,
    0.04,
    "Simulated material change for repeated symbols at nominal exposure. No retail disc was measured.",
    color=muted,
    fontsize=10.6,
)
fig.savefig(Path(__file__).parent / "results" / "marks.png")
