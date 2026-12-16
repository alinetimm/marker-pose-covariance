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
E2_FRAMES = (326, 1143)                               # a slow and a fast frame of E2
COVERED = range(5040, 5290)                          # frames of D4_take02 searched for 2, 3, 4 and 5 visible markers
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


SHEET = np.array([[-210, -148, 0], [210, -148, 0], [210, 148, 0], [-210, 148, 0]], float)


def to_image(points, pose, camera):
    return cv2.projectPoints(np.asarray(points, float), cv2.Rodrigues(pose.R)[0], pose.t, camera.K, camera.dist)[0].reshape(-1, 2)


def crop(ax, corners, aspect, pad=6):
    """Window around the sheet, of a fixed width / height, so that nothing else of the room is shown."""
    low, high = corners.min(0) - pad, corners.max(0) + pad
    centre, (w, h) = (low + high) / 2, high - low
    w, h = max(w, h * aspect), max(h, w / aspect)
    ax.set_xlim(centre[0] - w / 2, centre[0] + w / 2), ax.set_ylim(centre[1] + h / 2, centre[1] - h / 2)
    ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)


def photo(ax, take, index, aspect=420 / 297, normals="AC", outline=True):
    """One analysed frame: accepted markers in orange, and the normal of the deck from each estimator.

    When no marker is seen, the window is the one of the last frame that had a pose.
    """
    target, camera, frames = load_target(MEASURED), load_camera(CAMERA), load_take(take)
    seen, last = frames[index][2], index
    while not frames[last][2]:
        last -= 1
    deck = estimator("C", target, camera)
    e = pd.read_parquet(PROC / "evaluation.parquet", columns=["take", "frame", "variant", "speed"])
    speed = e[(e["take"] == take) & (e.variant == "C") & (e.frame == index)].speed
    speed = float(speed.iloc[0]) if len(speed) else 1.0          # 1 px/frame where there is no reference; only for the drawing
    pose = deck.estimate(frames[last][2], speed)
    ax.imshow(frame_of(take, index), cmap="gray", vmin=0, vmax=255)
    if outline:
        for i, c in seen.items():
            ok = i in pose.accepted
            ax.plot(*np.vstack([c, c[:1]]).T, color=STYLE["C"]["color"] if ok else "#d03b3b", lw=1.2, ls="-" if ok else ":")
    poses = [("C", pose)] if seen and "C" in normals else []
    if "A" in normals and 4 in seen:
        poses.insert(0, ("A", estimator("A", target, camera).estimate(centre_only(seen), speed)))
    for key, p in poses:
        a, b = to_image([[0, 0, 0], [0, 0, -170]], p, camera)
        ax.annotate("", b, a, arrowprops=dict(arrowstyle="-|>", color=STYLE[key]["color"], lw=1.6, mutation_scale=8, shrinkA=0, shrinkB=0))
    crop(ax, to_image(SHEET, pose, camera), aspect)


def short_percent(x):
    return f"{x:.0f}%" if x < 99 or x == 100 else ">99.9%" if x > 99.9 else f"{x:.1f}%"


# Illustrative moments: (recording, frame of the photo). The footer of the figure has the whole recording.
MOMENTS = {"D2": ("D2_take01", 485, "Fast motion"), "D3": ("D3_take02", 1486, "Low light"), "D4": ("D4_take02", 5160, "Partial cover"),
           "D5": ("D5_take02", 480, "Total loss"), "D6": ("D6_take01", 2519, "Glare")}
HALF_WINDOW_S = 3.0


def moments():
    """Photo of an instant, the errors around it and the result of the whole recording, one column per condition."""
    e, t = evaluation(), pd.read_csv(RESULTS / "ablation.csv").set_index(["scene", "variant"])
    fig = plt.figure(figsize=(TWO, 3.9))
    grid = fig.add_gridspec(3, 5, height_ratios=(1.0, 0.85, 0.85), left=0.085, right=0.997, top=0.955, bottom=0.235, hspace=0.13, wspace=0.08)
    for k, (scene, (take, index, name)) in enumerate(MOMENTS.items()):
        top = fig.add_subplot(grid[0, k])
        photo(top, take, index)
        top.set_title(f"{scene}: {name.lower()}", pad=3)
        frames = load_take(take)
        when = frames[index][0]
        clock = np.array([f[0] - when for f in frames])
        near = np.flatnonzero(np.abs(clock) <= HALF_WINDOW_S)
        missing = {"A": np.array([4 not in frames[i][2] for i in near]), "C": np.array([not frames[i][2] for i in near])}
        for row, (column, label, limits) in enumerate((("deg", "Rotation\nerror (deg)", (0.05, 90)), ("mm", "Translation\nerror (mm)", (0.05, 90)))):
            ax = fig.add_subplot(grid[row + 1, k])
            ax.fill_between(clock[near], 0, 1, where=missing["A"], transform=ax.get_xaxis_transform(), color=STYLE["A"]["color"], alpha=0.16, lw=0, step="mid")
            ax.fill_between(clock[near], 0, 1, where=missing["C"], transform=ax.get_xaxis_transform(), color="#8a8984", alpha=0.75, lw=0, step="mid")
            for v in "AC":
                d = e[(e["take"] == take) & (e.variant == v) & e.offered].set_index("frame")[column].reindex(near)
                ax.plot(clock[near], d, color=STYLE[v]["color"], lw=1.0, marker=".", ms=1.6)
            ax.axhline(15 if column == "deg" else 20, color=INK, lw=0.7, ls=(0, (4, 2)))
            ax.axvline(0, color=INK, lw=0.8)
            ax.set_yscale("log"), ax.set_ylim(*limits), ax.set_xlim(-HALF_WINDOW_S, HALF_WINDOW_S)
            ax.yaxis.set_minor_locator(NullLocator()), ax.set_yticks([0.1, 1, 10], ["0.1", "1", "10"] if k == 0 else [])
            ax.set_xticks([-2, 0, 2], ["-2", "photo", "2"] if row else [])
            ax.tick_params(length=2, pad=2)
            if k == 0:
                ax.set_ylabel(label)
            if row:
                ax.set_xlabel("Time (s)", labelpad=1)
        x = top.get_position()
        a, c = t.loc[(scene, "A")], t.loc[(scene, "C")]
        for line, field in enumerate(("usable", "inside")):
            y = 0.126 - 0.04 * line
            for value, where, v in ((a[field], 0.16, "A"), (c[field], 0.62, "C")):
                at = x.x0 + where * x.width
                fig.text(at, y, short_percent(100 * value), ha="left", va="center")
                fig.add_artist(plt.Line2D([at - 0.009], [y], marker=STYLE[v]["marker"], ms=3.5, color=STYLE[v]["color"]))
    fig.text(0.004, 0.126, "Usable", va="center"), fig.text(0.004, 0.086, "Inside", va="center")
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    handles = [Line2D([], [], color=STYLE[v]["color"], marker=STYLE[v]["marker"], ms=4, lw=1.3, label=STYLE[v]["label"]) for v in "AC"]
    handles += [Patch(color=STYLE["A"]["color"], alpha=0.16, label="Centre marker not seen"), Patch(color="#8a8984", alpha=0.75, label="No marker seen"),
                Line2D([], [], color=INK, lw=0.7, ls=(0, (4, 2)), label="Usable limit")]
    fig.legend(handles=handles, loc="lower center", ncols=5, bbox_to_anchor=(0.5, -0.015), columnspacing=1.4, handletextpad=0.5)
    save(fig, "moments")


def setup():
    fig = plt.figure(figsize=(TWO, 2.0))
    left, ax = fig.add_axes((0.0, 0.0, 0.35, 0.9)), fig.add_axes((0.39, 0.0, 0.61, 0.9))
    photo(left, "D1_take01", 900, normals="C")
    left.set_title("(a) Target, D1", pad=3)
    ax.set_xlim(0, 100), ax.set_ylim(0, 58), ax.axis("off"), ax.set_title("(b) Pipeline", pad=3)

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
    fig = plt.figure(figsize=(ONE, 1.85))
    ax = fig.add_axes((0.47, 0.2, 0.5, 0.77))
    blue = STYLE["A"]["color"]
    lines = {"fixed": binned(d, "fixed", np.median), "model": binned(d, "model", np.median)}
    ax.plot(*lines["fixed"], color=blue, marker="o", mfc="white", ls=":", label="Noise between frames")
    ax.plot(*lines["model"], color=blue, marker="o", ls="--", label="Static + speed noise")
    ax.axhline(CHI2_6_MEDIAN, color=INK, lw=0.8, ls=(0, (4, 2)))
    ax.set_yscale("log"), ax.set_ylim(1.5, 9000), speed_axis(ax, "Marker speed (px/frame)")
    ax.set_xticks([0.5, 2, 5, 20]), ax.set_ylabel("Median NEES", labelpad=1), ax.legend(loc="upper left", handlelength=1.8, borderaxespad=0.1)
    b = load_base("E2")
    for k, (index, tag) in enumerate(zip(E2_FRAMES, "12")):
        row = int(np.flatnonzero(b["frame"] == index)[0])
        cap = cv2.VideoCapture(str(ROOT / "data/raw/E2.webm"))
        for _ in range(index + 1):
            image = cap.read()[1]
        small = fig.add_axes((0.0, 0.52 - 0.5 * k, 0.335, 0.46))
        small.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), cmap="gray", vmin=0, vmax=255)
        corners = np.vstack([b["mc"][row].reshape(-1, 2), b["bc"][row].reshape(-1, 2)])
        m = b["mc"][row].reshape(-1, 2)
        small.plot(*np.vstack([m, m[:1]]).T, color=blue, lw=1.2)
        crop(small, corners, 0.335 * ONE / (0.46 * 1.85), pad=25)
        label = dict(ha="center", va="center", fontsize=8, color="white", bbox=dict(boxstyle="circle,pad=0.15", fc=INK, ec="none"))
        small.text(0.1, 0.87, tag, transform=small.transAxes, **label)
        small.text(0.98, 0.97, f"{b['speed'][row]:.1f} px/frame", transform=small.transAxes, ha="right", va="top", fontsize=8,
                   bbox=dict(fc="white", ec="none", pad=1, alpha=0.85))
        x, y = lines["fixed"]
        j = int(np.argmin(np.abs(np.log(x / max(b["speed"][row], 0.5)))))
        ax.text(x[j], y[j] / 2.6, tag, **label)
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
    fig = plt.figure(figsize=(ONE, 2.45))
    axes = [fig.add_axes((0.09, 0.265, 0.39, 0.36)), fig.add_axes((0.585, 0.265, 0.39, 0.36))]
    frames = load_take("D4_take02")
    for k, n in enumerate((2, 3, 4, 5)):
        index = next(i for i in COVERED if len(frames[i][2]) == n)
        small = fig.add_axes((0.005 + 0.25 * k, 0.745, 0.24, 0.24))
        photo(small, "D4_take02", index, normals="C", aspect=0.24 * ONE / (0.24 * 2.45))
        small.text(0.5, -0.04, f"{n} seen", transform=small.transAxes, ha="center", va="top")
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
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncols=2)
    save(fig, "visible")


FIGURES = {f.__name__: f for f in (setup, moments, one_marker, ablation, speed, visible)}
if __name__ == "__main__":
    for name in sys.argv[1:] or FIGURES:
        FIGURES[name]()
