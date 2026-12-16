"""Figures of paper/deck5.tex, in the style of scripts/05_figures.py. Writes figures/deck5/<name>.{pdf,png}.

Blue circle: one marker. Green triangle: five markers without checks. Orange square: the deck of the paper.
Photos are cropped to the target, in gray. Run: .venv/bin/python scripts/deck/17_figures.py [name ...]
"""
import json
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402
from matplotlib.ticker import FuncFormatter, NullLocator  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.covariance import CHI2_6_MEDIAN  # noqa: E402
from src.deck.estimator import centre_only  # noqa: E402
from src.deck.evaluate import PROC, RESULTS, TEST_SCENES, inside_95, load_take  # noqa: E402
from src.deck.target import CAMERA, MEASURED, load_target  # noqa: E402
from src.deck.variants import estimator  # noqa: E402
from src.pose import load_camera  # noqa: E402
from src.rev1.core import model_cov, nees_batch, published_sigmas, load_base, sigma_at_speed  # noqa: E402

OUT, ONE, TWO = ROOT / "figures/deck5", 3.5, 7.16
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#d9d8d4"
STYLE = {"A": dict(label="One marker", color="#2a78d6", marker="o", ls="--"),
         "B": dict(label="Five, no checks", color="#1baf7a", marker="^", ls=":"),
         "C": dict(label="Deck of five", color="#eb6834", marker="s", ls="-")}
PERTURBATION = {"D2": "D2\nfast", "D3": "D3\ndark", "D4": "D4\ncover", "D5": "D5\nlosses", "D6": "D6\nglare"}
EDGES = [0, 1, 2, 3, 5, 10, 20]
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Nimbus Roman", "STIXGeneral"], "mathtext.fontset": "stix",
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "legend.frameon": False, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.linewidth": 0.6, "lines.linewidth": 1.3, "lines.markersize": 4, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.5, "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for kind in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{kind}", dpi=300)
    plt.close(fig)


def evaluation():
    e = pd.read_parquet(PROC / "evaluation.parquet")
    return e[e["take"].str[:2].isin(TEST_SCENES)]


def frame_of(take, index):
    """Frame of an MJPEG file, found by its start and end markers."""
    data, start = (ROOT / f"data/raw/{take}.mjpg").read_bytes(), 0
    for _ in range(index):
        start = data.find(b"\xff\xd8\xff", data.find(b"\xff\xd9", start))
    return cv2.imdecode(np.frombuffer(data[start:data.find(b"\xff\xd9", start) + 2], np.uint8), cv2.IMREAD_GRAYSCALE)


def photo(ax, take, index, title, baseline, pad):
    target, camera = load_target(MEASURED), load_camera(CAMERA)
    seen, image = load_take(take)[index][2], frame_of(take, index)
    sheet = np.array([[-210, -148, 0], [210, -148, 0], [210, 148, 0], [-210, 148, 0]], float)
    pose = estimator("C", target, camera).estimate(seen, 1.0)

    def to_image(points, p):
        return cv2.projectPoints(np.asarray(points, float), cv2.Rodrigues(p.R)[0], p.t, camera.K, camera.dist)[0].reshape(-1, 2)
    ax.imshow(image, cmap="gray", vmin=0, vmax=255)
    for i, c in seen.items():
        ok = i in pose.accepted
        ax.plot(*np.vstack([c, c[:1]]).T, color=STYLE["C"]["color"] if ok else "#d03b3b", lw=1.6, ls="-" if ok else ":")
    poses = [("C", pose)]
    if baseline:
        poses.insert(0, ("A", estimator("A", target, camera).estimate(centre_only(seen), 1.0)))
    for key, p in poses:
        a, b = to_image([[0, 0, 0], [0, 0, -160]], p)
        ax.annotate("", b, a, arrowprops=dict(arrowstyle="-|>", color=STYLE[key]["color"], lw=2, shrinkA=0, shrinkB=0))
    corners = to_image(sheet, pose)
    (x0, y0), (x1, y1) = corners.min(0) - pad, corners.max(0) + pad
    ax.set_xlim(x0, x1), ax.set_ylim(y1, y0)
    ax.axis("off"), ax.set_title(title, pad=3)


def setup():
    fig = plt.figure(figsize=(TWO, 2.0))
    left, middle, right = (fig.add_axes(r) for r in ((0.0, 0.0, 0.235, 0.9), (0.245, 0.0, 0.235, 0.9), (0.50, 0.0, 0.5, 0.9)))
    photo(left, "D6_take01", 2626, "(a) Glare, D6", True, 4)
    photo(middle, "D4_take02", 5317, "(b) Partial cover, D4", False, 4)
    ax = right
    ax.set_xlim(0, 100), ax.set_ylim(0, 58), ax.axis("off"), ax.set_title("(c) Pipeline", pad=3)

    def box(x, y, w, h, text, fill="#ffffff", dashed=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1", fc=fill, ec=INK, lw=0.7, ls=(0, (4, 2)) if dashed else "-"))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", linespacing=1.1, fontsize=8)

    def arrow(*points, dashed=False):
        for k, (a, b) in enumerate(zip(points[:-1], points[1:])):
            ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>" if k == len(points) - 2 else "-", mutation_scale=7, lw=0.7, color=INK,
                                         ls=(0, (4, 2)) if dashed else "-", shrinkA=0, shrinkB=0))
    tint = "#fbe3d8"
    box(0, 40, 27, 15, "Corners of\neach marker")
    box(36, 40, 27, 15, "Two poses per\nmarker (IPPE)")
    box(72, 40, 28, 15, "Consensus on\nthe pose pairs", tint)
    box(72, 20, 28, 13, "Two gates\nper marker", tint)
    box(36, 20, 27, 13, "Joint PnP on\naccepted")
    box(0, 20, 27, 13, "Deck pose, $\\Sigma$\nand speed noise")
    box(0, 2, 27, 11, "Error, NEES", dashed=True)
    box(36, 2, 64, 11, "ChArUco corners of the sheet: reference", dashed=True)
    arrow((27, 47.5), (36, 47.5)), arrow((63, 47.5), (72, 47.5)), arrow((86, 40), (86, 33))
    arrow((72, 26.5), (63, 26.5)), arrow((36, 26.5), (27, 26.5)), arrow((13.5, 20), (13.5, 13)), arrow((36, 7.5), (27, 7.5), dashed=True)
    save(fig, "setup")


def binned(d, column, statistic, least=30):
    g = d.groupby(pd.cut(d.speed, EDGES, include_lowest=True), observed=True)
    rows = [(np.sqrt(max(i.left, 0.35) * i.right), statistic(p[column])) for i, p in g if len(p) >= least]
    return np.array(rows).T


def speed_axis(ax, xlabel):
    ax.set_xscale("log"), ax.set_xticks([0.5, 1, 2, 5, 10, 20]), ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlabel(xlabel)


def one_marker():
    """Median NEES of one marker against speed, E2, E3 and E5 of the first study."""
    g, models = published_sigmas(), json.loads((ROOT / "results/rev1/models.json").read_text(encoding="utf-8"))
    ratio = g["mjpg"]["sigma_board_px"] / g["mjpg"]["sigma_marker_px"]
    numbers = pd.read_csv(ROOT / "revision/numbers_old_new.csv", index_col="key").new
    s0, c, parts = float(numbers["mlBase"]), float(numbers["mlGain"]), []
    for name in ("E2", "E3", "E5"):
        b, q = load_base(name), g["vp8"]
        s = sigma_at_speed(b["speed"], s0, c)
        parts.append(pd.DataFrame({"speed": b["speed"], "fixed": nees_batch(b["e"], model_cov(b, q["sigma_marker_px"], q["sigma_board_px"])),
                                   "model": nees_batch(b["e"], model_cov(b, s, ratio * s))}))
    d = pd.concat(parts, ignore_index=True)
    fig, ax = plt.subplots(figsize=(ONE, 1.75), constrained_layout=True)
    blue = STYLE["A"]["color"]
    ax.plot(*binned(d, "fixed", np.median), color=blue, marker="o", mfc="white", ls=":", label="Noise between frames")
    ax.plot(*binned(d, "model", np.median), color=blue, marker="o", ls="--", label="Static and speed noise")
    ax.axhline(CHI2_6_MEDIAN, color=INK, lw=0.8, ls=(0, (4, 2)))
    ax.text(11, CHI2_6_MEDIAN * 1.15, r"$\chi^2_6$ median", color=MUTED, va="bottom")
    ax.set_yscale("log"), ax.set_ylim(1.5, 2000), speed_axis(ax, "Marker speed (px/frame)")
    ax.set_ylabel("Median NEES"), ax.legend(loc="upper left")
    save(fig, "one_marker")


def ablation():
    t = pd.read_csv(RESULTS / "ablation.csv")
    panels = (("usable", "Usable pose (% of frames)", 100), ("deg_p95", "Rotation error, 95th pct. (deg)", 1),
              ("mm", "Median translation error (mm)", 1), ("inside", "Frames inside 95% interval (%)", 100))
    fig, axes = plt.subplots(1, 4, figsize=(TWO, 1.95), constrained_layout=True)
    for ax, (column, label, scale) in zip(axes, panels):
        for k, v in enumerate("ABC"):
            y = [scale * t[(t.scene == s) & (t.variant == v)][column].iloc[0] for s in PERTURBATION]
            ax.plot(np.arange(5) + 0.22 * (k - 1), y, ls="", marker=STYLE[v]["marker"], ms=5, color=STYLE[v]["color"], label=STYLE[v]["label"], clip_on=False)
        ax.set_xticks(range(5), PERTURBATION.values()), ax.tick_params(axis="x", length=0, labelcolor=INK)
        ax.set_title(label), ax.grid(axis="x", visible=False), ax.set_xlim(-0.5, 4.5)
    axes[0].set_ylim(80, 100.5), axes[3].set_ylim(0, 100), axes[3].axhline(95, color=INK, lw=0.8, ls=(0, (4, 2)))
    for ax in axes[1:3]:
        ax.set_yscale("log"), ax.yaxis.set_minor_locator(NullLocator()), ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    axes[1].set_yticks([0.5, 1, 2, 5, 10, 20, 40]), axes[2].set_yticks([0.5, 1, 2, 5, 10])
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3, handletextpad=0.2)
    save(fig, "ablation")


def speed():
    e = evaluation()
    e = e[e.offered]
    fig, axes = plt.subplots(1, 2, figsize=(ONE, 1.8), constrained_layout=True)
    for v in "AC":
        d = e[e.variant == v]
        axes[0].plot(*binned(d, "nees", np.median), **STYLE[v])
        x, y = binned(d, "nees", inside_95)
        axes[1].plot(x, 100 * y, **STYLE[v])
    axes[0].axhline(CHI2_6_MEDIAN, color=INK, lw=0.8, ls=(0, (4, 2))), axes[1].axhline(95, color=INK, lw=0.8, ls=(0, (4, 2)))
    axes[0].set_ylim(0, 12), axes[1].set_ylim(40, 100)
    for ax, title in zip(axes, ("(a) Median NEES", "(b) Inside interval (%)")):
        speed_axis(ax, "Speed (px/frame)"), ax.set_title(title), ax.set_xticks([0.5, 2, 5, 20])
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2)
    save(fig, "speed")


def visible():
    e, subsets = evaluation(), json.loads((RESULTS / "tests.json").read_text(encoding="utf-8"))["subsets"]
    fig, axes = plt.subplots(1, 2, figsize=(ONE, 1.8), constrained_layout=True)
    for v in "AC":
        d = e[(e.variant == v) & (e.seen >= 2)]
        share = d.groupby("seen").usable.apply(lambda u: 100 * (u == True).mean())  # noqa: E712
        axes[0].plot(share.index, share, **STYLE[v], clip_on=False, zorder=3)
    s = pd.DataFrame([r for r in subsets if r["variant"] == "C"])
    axes[1].plot(s.markers, s.deg, **STYLE["C"])
    axes[1].plot(s.markers, s.deg_p95, color=STYLE["C"]["color"], marker="s", mfc="white", ls=":")
    axes[1].text(1.35, s.deg_p95.iloc[0], "95th pct.", va="center", color=MUTED), axes[1].text(1.3, s.deg.iloc[0] + 0.02, "median", va="bottom", color=MUTED)
    axes[0].set_ylim(0, 100), axes[0].set_xticks([2, 3, 4, 5]), axes[1].set_ylim(0, 3), axes[1].set_xticks([1, 2, 3, 4, 5])
    for ax, title, label in zip(axes, ("(a) Usable pose (%)", "(b) Rotation error (deg)"), ("Markers visible", "Markers given")):
        ax.set_title(title), ax.set_xlabel(label)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2)
    save(fig, "visible")


FIGURES = {f.__name__: f for f in (setup, one_marker, ablation, speed, visible)}
if __name__ == "__main__":
    for name in sys.argv[1:] or FIGURES:
        FIGURES[name]()
