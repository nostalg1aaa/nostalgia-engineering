"""Regenerate the README figure with matplotlib installed."""
from math import degrees
from pathlib import Path
import tempfile

import matplotlib.pyplot as plt
from verify import run

with tempfile.TemporaryDirectory() as folder:
    traces = run(folder)

plt.rcParams.update({"svg.fonttype": "none", "svg.hashsalt": "arm", "font.size": 11,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.bottom": False, "axes.spines.left": False,
                     "text.color": "#17334a", "axes.labelcolor": "#466175",
                     "xtick.color": "#466175", "ytick.color": "#466175"})
fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), sharey=True)
for i, ax in enumerate(axes, 1):
    ax.grid(axis="y", color="#e1e9ed")
    ax.set(xlim=(0, 2.55), ylim=(-1, 34), yticks=[0, 10, 20, 30], xlabel="Time (s)")
    ax.tick_params(length=0, pad=7)
    ax.set_xticks([0, .5, 1, 1.5, 2])
    ax.set_title(["1.0 kg   /   matched", "1.5 kg   /   extra load"][i-1],
                 loc="left", fontsize=13, fontweight="bold", pad=12)
    ax.plot([0, .5, .5, 2], [0, 0, 30, 30], color="#798b99", lw=1.5, ls="--")
    for key, color in [("A", "#b64f21"), ("B", "#00766e")]:
        rows = traces[key+str(i)][:401]
        y = [degrees(r["angle_rad"]) for r in rows]
        ax.plot([r["time_s"] for r in rows], y, color=color, lw=2.6)
        ax.text(2.04, y[-1], f"{y[-1]:.1f}°", color=color, va="center", fontweight="bold")
axes[0].set_ylabel("Angle (deg)")
fig.legend(axes[0].lines, ["Target", "PD", "PD + gravity compensation"],
           loc="lower center", frameon=False, ncol=3)
fig.subplots_adjust(bottom=.25, top=.86, left=.09, right=.99, wspace=.11)
fig.savefig(Path(__file__).with_name("response.svg"), metadata={"Date": None})
