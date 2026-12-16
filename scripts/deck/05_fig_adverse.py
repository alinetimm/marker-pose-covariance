"""Figure of the adverse conditions: share of views with a pose that is offered and honest.

Reads results/deck5/synthetic_adverse.json, writes figures/deck5/adverse.{pdf,png}.
Run: python scripts/deck/05_fig_adverse.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
SERIES = (("centre", "One marker", "#257de0", "o"), ("deck", "Deck of five", "#f47230", "s"))
PANELS = (("bend", "Curvature (mm)"), ("wind", "Ripple amplitude (mm)"), ("glare", "Glare radius (mm)"),
          ("shadow", "Shadow (% light lost)"), ("dark", "Low light (% light lost)"), ("blur", "Motion blur (px)"),
          ("tilt", "Tilt (deg)"), ("all", "All together (level)"))


def main(source=ROOT / "results/deck5/synthetic_adverse.json", out=ROOT / "figures/deck5"):
    rows = json.loads(Path(source).read_text(encoding="utf-8"))["rows"]
    plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.edgecolor": MUTED, "axes.linewidth": 0.6,
                         "xtick.color": INK, "ytick.color": INK, "pdf.fonttype": 42})
    fig, axes = plt.subplots(2, 4, figsize=(7.16, 3.3), sharey=True)
    for ax, (name, label) in zip(axes.flat, PANELS):
        for key, _, color, marker in SERIES:
            for distance, style in ((1000, "-"), (2000, (0, (3, 2)))):
                r = [x for x in rows if x["condition"] == name and x["distance_mm"] == distance]
                y = [100 * x[key]["offered"] * (x[key]["honest"] or 0) / x["views"] for x in r]
                ax.plot([x["level"] for x in r], y, color=color, ls=style, lw=1.5, marker=marker, ms=3.5,
                        mfc=color if distance == 1000 else "white", mew=1, clip_on=False, zorder=3)
        ax.set_xlabel(label, labelpad=2)
        ax.set_xticks([x["level"] for x in r])
        if name in ("bend", "shadow", "dark", "wind"):           # close levels: thin the labels
            skip = {"bend": (2,), "shadow": (85, 95), "dark": (85, 92), "wind": (1,)}[name]
            ax.set_xticks([x["level"] for x in r if x["level"] not in skip])
        ax.set_ylim(0, 100)
        ax.set_yticks([0, 50, 100])
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(length=2, pad=2)
    for ax in axes[:, 0]:
        ax.set_ylabel("Views with an\nhonest pose (%)")
    handles = [Line2D([], [], color=c, marker=m, ms=4, lw=1.5, label=n) for _, n, c, m in SERIES]
    handles += [Line2D([], [], color=MUTED, lw=1.5, ls=s, label=n) for s, n in (("-", "1 m"), ((0, (3, 2)), "2 m"))]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, handlelength=2.4)
    fig.tight_layout(rect=(0, 0, 1, 0.93), h_pad=1.0, w_pad=0.8)
    out.mkdir(parents=True, exist_ok=True)
    for kind in ("pdf", "png"):
        fig.savefig(out / f"adverse.{kind}", dpi=200)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
