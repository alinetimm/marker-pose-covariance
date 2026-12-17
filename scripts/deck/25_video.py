"""Video of the paper, made from the recordings: each scene beside the error measured in it.

Writes video/landing.mp4 (H.264, 1280 x 720, 30 fps, encoded by GStreamer) and video/landing_frames.csv, which links every frame of
the video to the frame of the recording it shows. Everything outside the sheet is blurred.
Run: .venv/bin/python scripts/deck/25_video.py [--preview]   (--preview: one PNG per scene, no video)
"""
import csv
import importlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts/deck")]
from src.deck.estimator import centre_only  # noqa: E402
from src.deck.evaluate import PROC, RESULTS, load_take  # noqa: E402
from src.deck.landing import SEAS, designs, land  # noqa: E402
from src.deck.target import CAMERA, MEASURED, load_target  # noqa: E402
from src.deck.variants import configs, estimator  # noqa: E402
from src.pose import Camera, load_camera  # noqa: E402

W, H, FPS = 1280, 720, 30
INK, MUTED, PAPER, GRID = (11, 11, 11), (82, 81, 78), (252, 252, 251), (217, 216, 212)      # RGB
BLUE, ORANGE, RED, GREEN = (42, 120, 214), (235, 104, 52), (208, 59, 59), (27, 175, 122)
SHEET = np.array([[-222, -160, 0], [222, -160, 0], [222, 160, 0], [-222, 160, 0]], float)
VIEW = (620, 465)                                  # size of each camera view
# take, first frame, seconds, title, caption
SCENES = [("D1_take01", 780, 8, "Slow rocking", "Five markers on one deck. Both estimates follow it."),
          ("D2_take01", 365, 8, "Fast motion", "One marker can take the wrong side of its two poses."),
          ("D3_take02", 1366, 8, "Low light", "In the dark, one marker looks larger and seems closer."),
          ("D4_take02", 5040, 8, "Partial cover", "Two visible markers are enough in these recordings."),
          ("D5_take02", 360, 8, "Total loss", "With nothing in view there is no pose, and the estimate says so."),
          ("D6_take01", 2400, 8, "Glare", "The single marker switches between its two poses."),
          ("D9_take01", 5880, 8, "Descent by hand, 2x speed", "Near the deck the markers leave the image. The decision to land comes earlier.")]
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans{}.ttf"
FONTS = {}


def font(size, bold=False):
    return FONTS.setdefault((size, bold), ImageFont.truetype(FONT.format("-Bold" if bold else ""), size))


class Page:
    """One RGB frame with a pencil."""

    def __init__(self):
        self.image = Image.new("RGB", (W, H), PAPER)
        self.pen = ImageDraw.Draw(self.image)

    def text(self, xy, words, size=22, color=INK, bold=False, anchor="la"):
        self.pen.text(xy, words, font=font(size, bold), fill=color, anchor=anchor)

    def line(self, points, color, width=2, dashed=False):
        points = [tuple(map(float, p)) for p in points]
        if not dashed:
            return self.pen.line(points, fill=color, width=width)
        (x0, y), (x1, _) = points
        for x in np.arange(x0, x1, 14):
            self.pen.line([(x, y), (min(x + 8, x1), y)], fill=color, width=width)

    def tag(self, xy, words, color):
        x0, y0, x1, y1 = self.pen.textbbox(xy, words, font=font(20, True))
        self.pen.rectangle((x0 - 6, y0 - 5, x1 + 6, y1 + 5), fill=PAPER)
        self.text(xy, words, 20, color, True)

    def picture(self, xy, rgb):
        self.image.paste(Image.fromarray(rgb), xy)

    def bgr(self):
        return cv2.cvtColor(np.asarray(self.image), cv2.COLOR_RGB2BGR)


def project(points, R, t, camera):
    return cv2.projectPoints(np.asarray(points, float), cv2.Rodrigues(R)[0], np.asarray(t, float), camera.K, camera.dist)[0].reshape(-1, 2)


def hide_room(gray, outline):
    """Only the sheet stays sharp."""
    low = cv2.resize(cv2.resize(gray, (32, 24), interpolation=cv2.INTER_AREA), gray.shape[::-1], interpolation=cv2.INTER_LINEAR)
    low = cv2.addWeighted(low, 0.6, np.full_like(low, 128), 0.4, 0)
    if outline is None:
        return low
    mask = np.zeros_like(gray)
    cv2.fillConvexPoly(mask, cv2.convexHull(np.clip(outline, -4000, 4000).astype(np.int32)), 255)
    return np.where(mask > 0, gray, low)


def draw_pose(rgb, pose, camera, color):
    a, b = project([[0, 0, 0], [0, 0, -150]], pose.R, pose.t, camera)
    if np.abs(np.r_[a, b]).max() < 5000:
        cv2.arrowedLine(rgb, tuple(map(int, a)), tuple(map(int, b)), color, 9, cv2.LINE_AA, tipLength=0.22)


def view(gray, seen, accepted, pose, camera, color):
    rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    for i, c in seen.items():
        cv2.polylines(rgb, [np.round(c).astype(np.int32)], True, color if i in accepted else RED, 7, cv2.LINE_AA)
    if pose is not None:
        draw_pose(rgb, pose, camera, color)
    return cv2.resize(rgb, VIEW, interpolation=cv2.INTER_AREA)


def axes(page, box, title, ticks, limit, log=True, names=None):
    """Draws an axis and returns the function from value to y."""
    x0, y0, x1, y1 = box
    scale = np.log10 if log else (lambda v: np.asarray(v, float))
    low, high = scale(ticks[0]), scale(ticks[-1])

    def y(v):
        return y1 - (np.clip(scale(v), low, high) - low) / (high - low) * (y1 - y0)
    for k, v in enumerate(ticks):
        page.line([(x0, y(v)), (x1, y(v))], GRID, 1)
        page.text((x0 - 8, y(v)), names[k] if names else f"{v:g}", 15, MUTED, anchor="rm")
    if limit is not None:
        page.line([(x0, y(limit)), (x1, y(limit))], INK, 1, dashed=True)
    page.text((x0, y0 - 8), title, 16, INK, anchor="lb")
    return y


def curve(page, xs, ys, color, width=3):
    """Polyline broken where there is no value."""
    run = []
    for x, y in zip(xs, ys):
        if np.isfinite(y):
            run.append((x, y))
            continue
        if len(run) > 1:
            page.line(run, color, width)
        run = []
    if len(run) > 1:
        page.line(run, color, width)


def bench_scene(scene, target, camera, table):
    """Frames of one recording: what each estimator sees, and its error in the last seconds."""
    take, first, seconds, title, caption = scene
    descent = take.startswith("D9")
    step = 2 if descent else 1
    n, total = int(seconds * FPS) * step, 4.0
    if descent:
        d = pd.read_parquet(PROC / "descent/D9_take01.parquet")
        frames = [({i: np.asarray(d[f"m{i}_corners"][k]).reshape(4, 2) for i in range(5) if d[f"m{i}_refined"][k]}, None) for k in range(first, first + n)]
        stamps, speeds, heights = d.time_s.to_numpy()[first:first + n], d.speed.to_numpy()[first:first + n], d.height.to_numpy()[first:first + n] / 1000
    else:
        d = pd.read_parquet(PROC / f"{take}.parquet", columns=["speed", "time_s"])
        frames = [(f[2], f[3]) for f in load_take(take)[first:first + n]]
        stamps, speeds = d.time_s.to_numpy()[first:first + n], d.speed.to_numpy()[first:first + n]
        e = table[table["take"] == take]
        error = {(v, c): e[(e.variant == v) & e.offered].set_index("frame")[c].reindex(range(first, first + n)).to_numpy() for v in "AC" for c in ("deg", "mm")}
    one, deck, outline = estimator("A", target, camera), estimator("C", target, camera), None
    video = cv2.VideoCapture(str(ROOT / f"data/raw/{take}.mjpg"))
    for _ in range(first):
        video.grab()
    clock = stamps - stamps[0]
    for k in range(n):
        image, (seen, ref) = video.read()[1], frames[k]
        if k % step:
            continue
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        c = deck.estimate(seen, speeds[k]) if seen else None
        a = one.estimate(centre_only(seen), speeds[k]) if 4 in seen else None
        offered = c is not None and bool(c.accepted) and not c.ambiguous
        source = ref if ref is not None else (c.R, c.t) if c is not None else None
        if source is not None:
            outline = project(SHEET, source[0], source[1], Camera(camera.K, np.zeros(5)))       # the lens model fails far outside the image
        clean = gray if descent and heights[k] < 0.4 else hide_room(gray, outline)           # there the sheet fills the image
        page = Page()
        page.text((20, 14), title, 30, bold=True)
        page.text((W - 20, 22), "Recorded on the bench", 18, MUTED, anchor="ra")
        xs = 70 + (clock[:k + 1] - max(0.0, clock[k] - total)) / total * 520
        keep = xs >= 70
        if descent:
            page.picture((20, 60), view(clean, seen, c.accepted if c else [], c if offered else None, camera, ORANGE))
            lost = not seen
            page.tag((30, 70), "Deck of five", ORANGE)
            page.text((670, 80), f"Height {heights[k]:.2f} m" if not lost else "No marker in view", 34, RED if lost else INK, True)
            page.text((670, 130), f"{len(seen)} of 5 markers detected", 24)
            y = axes(page, (720, 220, 1240, 520), "Height over the deck (m)", [0, 0.5, 1.0, 1.5], 0.7, log=False)
            page.text((1236, y(0.7) - 4), "decision to land, 0.7 m", 16, INK, anchor="rb")
            x = 720 + clock[:k + 1] / clock[-1] * 520
            has = np.array([bool(f[0]) for f in frames[:k + 1]])
            curve(page, x, np.where(has, y(heights[:k + 1]), np.nan), ORANGE, 4)
            page.text((720, 530), f"0 s to {clock[-1]:.0f} s. The line stops where no marker was detected.", 16, MUTED)
        else:
            page.picture((20, 60), view(clean, centre_only(seen), [4], a, camera, BLUE))
            page.picture((640, 60), view(clean, seen, c.accepted if c else [], c if offered else None, camera, ORANGE))
            page.tag((30, 70), "One marker", BLUE), page.tag((650, 70), "Deck of five", ORANGE)
            for left, column, name, limit in ((0, "deg", "Rotation error (deg), last 4 s", 15), (620, "mm", "Translation error (mm), last 4 s", 20)):
                y = axes(page, (70 + left, 558, 590 + left, 650), name, [0.1, 1, 10, 100], limit)
                for v, color in (("A", BLUE), ("C", ORANGE)):
                    with np.errstate(invalid="ignore"):
                        curve(page, xs[keep] + left, y(error[v, column][:k + 1])[keep], color)
            page.text((1240, 655), "dashed: limit of a usable pose", 14, MUTED, anchor="ra")
        page.text((W // 2, 690), caption, 22, anchor="mm")
        yield page, take, first + k


def card(title, lines, seconds):
    page = Page()
    page.text((W // 2, 150), title, 40, bold=True, anchor="mm")
    for k, (words, color) in enumerate(lines):
        page.text((W // 2, 260 + 58 * k), words, 25, color, anchor="mm")
    for k in range(int(seconds * FPS)):
        yield page, "", k


def simulated_scene(target, camera, seconds=11):
    """The landing of Fig. 4(d), drawn as it happens."""
    figures, trace = importlib.import_module("24_landing_figures"), {}
    vision = importlib.import_module("21_landing").vision()
    r = land(figures.EXAMPLE["seed"], designs(target)["deck"], camera, configs()["C"], SEAS[figures.EXAMPLE["sea"]], vision, trace=trace)
    t, commit = np.array(trace["t"]), int(np.argmax(trace["committed"]))
    n = int(seconds * FPS)
    panels = (("Height over the deck (m)", np.array(trace["height"]) / 1000, [0, 1, 2, 3, 4, 5], None), ("Distance from the centre (m)", np.array(trace["offset"]) / 1000, [0, 0.5, 1.0, 1.5, 2.0], 0.15),
              ("Sway of the deck (deg)", np.array(trace["tilt"]), [0, 8, 16, 24], 8))
    for k in range(n):
        now = min(len(t) - 1, int(np.searchsorted(t, t[-1] * min(1.0, k / (n - 45)))))
        page = Page()
        page.text((20, 14), "Landing on a rough sea", 30, bold=True)
        page.text((W - 20, 22), "SIMULATION", 20, RED, True, anchor="ra")
        done = now == len(t) - 1
        state = f"Touch: {r['offset'] / 1000:.2f} m from the centre, {r['tilt']:.0f} deg of sway" if done else "Committed to land" if now >= commit else "Descending" if trace["height"][now] > 800 else "Waiting for a level deck"
        page.text((W // 2, 85), state, 28, GREEN if done else ORANGE if now >= commit else INK, True, "mm")
        for j, (name, values, ticks, limit) in enumerate(panels):
            top = 150 + 175 * j
            y = axes(page, (90, top, 1240, top + 125), name, ticks, limit, log=False)
            x = 90 + t / t[-1] * 1150
            if now >= commit:
                page.pen.rectangle((x[commit], top, x[now], top + 125), fill=(251, 227, 216))
            page.line(list(zip(x[:now + 1], y(values[:now + 1]))), INK, 3) if now > 1 else None
        page.text((W // 2, 694), "Measured detection and noise. The sea, the wind and the vehicle are assumptions.", 20, anchor="mm")
        yield page, "simulation", now


def script():
    target, camera = load_target(MEASURED), load_camera(CAMERA)
    table = pd.read_parquet(PROC / "evaluation.parquet")
    a = pd.read_csv(RESULTS / "ablation.csv").set_index(["scene", "variant"])
    q = pd.read_csv(RESULTS / "requirements.csv")
    good = lambda **k: 100 * q[np.logical_and.reduce([q[c] == v for c, v in k.items()])].good.iloc[0]  # noqa: E731
    yield "title", card("Can a fiducial deck guide a landing?", [("Aline Timm, FURG", INK), ("One marker against a deck of five", MUTED)], 4)
    for s in SCENES:
        yield s[0], bench_scene(s, target, camera, table)
    yield "bench", card("On the bench, usable poses", [(f"One marker: {100 * a.usable['D2-D6', 'A']:.1f}%", BLUE), (f"Deck of five: {100 * a.usable['D2-D6', 'C']:.2f}%", ORANGE),
                                                      (f"{int(a.frames['D2-D6', 'C']):,} test frames with a reference", MUTED)], 4)
    yield "simulation", simulated_scene(target, camera)
    yield "end", card("What the landing asks for", [
        ("Markers with at least 20 px of side where the descent starts", INK),
        (f"Sway up to 6 deg: {good(test='tilt', target='deck', rule='full', amplitude=6):.1f}% of good landings in simulation", INK),
        (f"Delay of 0.27 s: {good(test='delay', compensate=True, delay=0.2667):.1f}% compensated, {good(test='delay', compensate=False, delay=0.2667):.1f}% without", INK),
        ("Decision to land at 0.7 m, before the markers leave the image", INK), ("Flight tests are the next step", MUTED)], 7)


def encode(source, target):
    """VP9 to H.264: this OpenCV writes no H.264, and its VP9 file is six times larger."""
    subprocess.run(["gst-launch-1.0", "-q", "filesrc", f"location={source}", "!", "matroskademux", "!", "vp9dec", "!",
                    "videoconvert", "!", "video/x-raw,format=I420", "!", "x264enc", "pass=quant", "quantizer=24",
                    "speed-preset=medium", "key-int-max=60", "!",
                    "video/x-h264,profile=high,stream-format=avc,alignment=au", "!", "mp4mux", "faststart=true", "!",
                    "filesink", f"location={target}"], check=True)


def main():
    out, preview = ROOT / "video", "--preview" in sys.argv
    raw = Path(tempfile.mkdtemp()) / "landing.webm"
    writer, rows, total = None, [], 0
    if not preview:
        writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"VP90"), FPS, (W, H))
        if not writer.isOpened():
            raise RuntimeError("no VP9 encoder in this OpenCV")
    for name, pages in script():
        pages = list(pages) if preview else pages
        if preview:
            for tag, share in (("a", 0.5), ("b", 0.95)):
                page = pages[int(share * (len(pages) - 1))][0]
                folder = Path(sys.argv[sys.argv.index("--preview") + 1])
                page.image.save(folder / f"{name}_{tag}.png")
            total += len(pages)
            continue
        for page, take, index in pages:
            writer.write(page.bgr())
            rows.append((total, name, take, index))
            total += 1
    if writer:
        writer.release()
        encode(raw, out / "landing.mp4")
        raw.unlink(), raw.parent.rmdir()
        with open(out / "landing_frames.csv", "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows([("video_frame", "scene", "source", "source_frame"), *rows])
    print(f"{total} frames, {total / FPS:.1f} s")


if __name__ == "__main__":
    main()
