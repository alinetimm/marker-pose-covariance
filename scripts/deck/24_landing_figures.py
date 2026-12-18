"""Figures `reach` and `requirements` of paper/landing.tex, in the style of 17_figures.py.

Run: .venv/bin/python scripts/deck/24_landing_figures.py
"""
import importlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
base = importlib.import_module("17_figures")
from src.deck.landing import Rule, SEAS, Vehicle, designs, land  # noqa: E402
from src.deck.variants import configs  # noqa: E402

plt, save, STYLE, ROOT, PROC, RESULTS, TWO, INK, MUTED = (getattr(base, k) for k in "plt save STYLE ROOT PROC RESULTS TWO INK MUTED".split())
NullLocator = base.NullLocator
ORANGE, BLUE, GREEN = STYLE["C"]["color"], STYLE["A"]["color"], STYLE["B"]["color"]
SHOTS = (1300, 800, 500, 280)                # heights of the photos between the highest and the lowest frame, mm
PURPLE, SHADE = "#7b4fb0", "#d9d8d4"         # sway in (d) and the committed phase, apart from the series of (a) to (c)
EXAMPLE = dict(seed=5, sea="rough")           # the landing drawn in (d)


def letter(ax, text):
    ax.set_title(text, loc="left", pad=3)


def reach():
    """Frames of the descent, the markers seen at each height and the pose against the size of the marker in the image."""
    d = pd.read_parquet(PROC / "descent/D9_take01.parquet")
    bands = pd.DataFrame(json.loads((RESULTS / "descent.json").read_text(encoding="utf-8"))["D9_take01"]["bands"])
    far = pd.DataFrame(json.loads((RESULTS / "emulation.json").read_text(encoding="utf-8"))["far"])
    height = 3.45
    fig = plt.figure(figsize=(TWO, height))
    last, video = 0, cv2.VideoCapture(str(ROOT / "data/raw/D9_take01.mjpg"))
    late = d[d.time_s - d.time_s.iloc[0] > 193].where(d.deck_ok)  # the last of the five descents, with a deck pose
    picks = [int(late.height.idxmax())] + [int((late.height - h).abs().idxmin()) for h in SHOTS] + [int(late.height.idxmin())]
    images = {}
    for index in sorted(set(picks)):
        for _ in range(index - last):
            video.grab()
        last = index + 1
        images[index] = cv2.cvtColor(video.read()[1], cv2.COLOR_BGR2GRAY)
    for k, index in enumerate(picks):
        image, side = images[index], 0.158
        ax = fig.add_axes((0.008 + 0.1655 * k, 0.665, side, side * TWO * 0.75 / height))
        ax.imshow(image, cmap="gray", vmin=0, vmax=255), ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)
        for i in range(5):
            if d[f"m{i}_seen"][index]:
                c = np.asarray(d[f"m{i}_corners"][index]).reshape(4, 2)
                ax.plot(*np.vstack([c, c[:1]]).T, color=ORANGE, lw=1.2)
        ax.set_xlim(0, 1280), ax.set_ylim(960, 0)
        ax.text(0.5, 1.03, f"{d.height[index] / 1000:.2f} m", transform=ax.transAxes, ha="center", va="bottom")
    ax = fig.add_axes((0.065, 0.115, 0.535, 0.40))
    x = (bands.low + bands.high) / 2
    x.iloc[0] = 170
    ax.plot(x, 100 * bands.small, color=GREEN, marker="^", ls=":", label="Any small marker of the reference")
    ax.plot(x, 100 * bands.deck, **{**STYLE["C"], "label": "Any of the five markers"})
    ax.plot(x, 100 * bands.centre, **{**STYLE["A"], "label": "Centre marker"})
    ax.set_xscale("log"), ax.set_xlim(1750, 150), ax.set_ylim(0, 105), ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticks([1600, 1300, 900, 600, 400, 300, 200], ["1.6", "1.3", "0.9", "0.6", "0.4", "0.3", "0.2"])
    ax.set_xlabel("Height over the deck (m), going down", labelpad=1), ax.set_ylabel("Frames (%)"), ax.legend(loc="lower left")
    letter(ax, "(a) Markers detected in the descents by hand")
    ax = fig.add_axes((0.675, 0.115, 0.32, 0.40))
    middle = far.band.str.extract(r"\((\d+), (\d+)\]").astype(float)
    far["px"] = np.sqrt(middle[0].clip(lower=6) * middle[1])
    for v, style in (("sheet", dict(color=GREEN, marker="^", ls=":", label="Outer corners")), ("C", STYLE["C"]), ("A", STYLE["A"])):
        g = far[(far.variant == v) & (far.px < 100)].sort_values("px")
        ax.plot(g.px, 100 * g.usable, **style)
    ax.axvline(20, color=INK, lw=0.8, ls=(0, (4, 2))), ax.text(19.2, 38, "20 px", va="center")
    ax.set_xscale("log"), ax.set_xlim(150, 6.5), ax.set_ylim(0, 105), ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticks([80, 40, 20, 10], ["80", "40", "20", "10"]), ax.set_xlabel("Side of the 70 mm marker (px)", labelpad=1)
    ax.set_ylabel("Usable poses (%)"), ax.legend(loc="lower left", handlelength=1.6, borderaxespad=0.2)
    top = ax.secondary_xaxis("top", functions=(lambda p: 1426 * 0.07 / np.maximum(p, 1e-6), lambda m: 1426 * 0.07 / np.maximum(m, 1e-6)))
    top.set_xticks([1.25, 2.5, 5, 10], ["1.25", "2.5", "5", "10"]), top.xaxis.set_minor_locator(NullLocator()), top.set_xlabel("(b) Equivalent distance (m)", labelpad=2)
    save(fig, "reach")


def requirements():
    t = pd.read_csv(RESULTS / "requirements.csv")
    fig = plt.figure(figsize=(TWO, 1.95))
    axes = [fig.add_axes((0.052 + 0.232 * k, 0.335, 0.185, 0.54)) for k in range(3)]

    def line(ax, d, x, scale=1, what="good", **style):
        ax.plot(scale * d[x], 100 * d[what], clip_on=False, **style)
    q, full, none = t[t.test == "tilt"], dict(STYLE["C"], label="Trust rule"), dict(STYLE["A"], label="No rule")
    line(axes[0], q[(q.target == "perfect")], "amplitude", color=MUTED, ls=":", marker="", label="True pose, rule")
    line(axes[0], q[(q.target == "deck") & (q.rule == "full")], "amplitude", **full)
    line(axes[0], q[(q.target == "deck") & (q.rule == "none")], "amplitude", **none)
    axes[0].set_xticks([0, 3, 6, 9, 12, 15]), axes[0].set_xlabel("Deck sway (deg)", labelpad=1), letter(axes[0], "(a) Good landings (%)")
    q = t[t.test == "delay"]
    line(axes[1], q[q.compensate], "delay", **{**full, "label": "Compensated"}), line(axes[1], q[~q.compensate], "delay", **{**none, "label": "Not compensated"})
    axes[1].set_xlabel("Delay (s)", labelpad=1), letter(axes[1], "(b) Good landings (%)")
    q = t[(t.test == "outage") & (t.target == "deck")]
    line(axes[2], q[q.rule == "full"], "outage", what="bad", **full), line(axes[2], q[q.rule == "none"], "outage", what="bad", **none)
    axes[2].set_xlabel("Mean length of a loss (s)", labelpad=1), letter(axes[2], "(c) Bad landings (%)"), axes[2].set_ylim(0, 25)
    for ax in axes[:2]:
        ax.set_ylim(0, 105)
    for ax in axes:
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.27), ncols=1, handletextpad=0.5, labelspacing=0.1, borderaxespad=0)
    trace, landing = {}, importlib.import_module("21_landing")
    r = land(EXAMPLE["seed"], designs(base.load_target(base.MEASURED))["deck"], base.load_camera(base.CAMERA), configs()["C"], SEAS[EXAMPLE["sea"]],
             landing.vision(), Vehicle(), Rule(), trace=trace)
    print("example:", r)
    time, start = np.array(trace["t"]), trace["t"][int(np.argmax(trace["committed"]))]
    for k, (name, scale, label, ticks) in enumerate((("height", 1000, "Height (m)", [0, 2, 4]), ("tilt", 1, "Sway (deg)", [0, 8, 16]))):
        ax = fig.add_axes((0.757, 0.62 - 0.285 * k, 0.238, 0.255))
        ax.plot(time, np.array(trace[name]) / scale, color=(INK, PURPLE)[k], lw=1.0)
        ax.axvspan(start, time[-1], color=SHADE, alpha=0.8, lw=0), ax.set_xlim(0, time[-1]), ax.set_yticks(ticks), ax.set_ylim(0, ticks[-1] * 1.25)
        ax.set_ylabel(label, labelpad=2)
        if k:
            ax.axhline(8, color=INK, lw=0.7, ls=(0, (4, 2))), ax.set_xlabel("Time (s)", labelpad=1)
        else:
            ax.tick_params(labelbottom=False), letter(ax, "(d) One simulated landing")
    fig.text(0.876, 0.07, "shaded: committed to land", ha="center")
    save(fig, "requirements")


def link():
    """Good landings against the error of the time stamps and against the height where the markers leave the image."""
    t = pd.read_csv(RESULTS / "requirements.csv")
    fig, axes = plt.subplots(1, 2, figsize=(base.ONE, 1.55), gridspec_kw=dict(wspace=0.38, left=0.13, right=0.98, top=0.86, bottom=0.27))
    q = t[t.test == "stamp"].sort_values("stamp")
    axes[0].plot(q.stamp, 100 * q.good, **{**STYLE["C"], "label": None}, clip_on=False)
    axes[0].set_xlabel("Error of the stamps (s)", labelpad=1), axes[0].set_xticks([0.07, 0.13, 0.2, 0.27], ["0.07", "0.13", "0.20", "0.27"])
    letter(axes[0], "(a) Good landings (%)")
    for sea, style in (("moderate", dict(STYLE["C"], label="Moderate sea")), ("rough", dict(color=INK, marker="s", ls="--", mfc="white", label="Rough sea"))):
        q = t[(t.test == "blind") & (t.sea == sea)].sort_values("blind")
        axes[1].plot(q.blind / 1000, 100 * q.good, clip_on=False, **style)
    axes[1].set_xlabel("Height of the last pose (m)", labelpad=1), axes[1].set_xticks([0.3, 0.4, 0.5, 0.6])
    axes[1].legend(loc="lower left", handlelength=1.8, borderaxespad=0.1), letter(axes[1], "(b) Good landings (%)")
    for ax in axes:
        ax.set_ylim(0, 105)
    save(fig, "link")


if __name__ == "__main__":
    reach(), requirements(), link()
