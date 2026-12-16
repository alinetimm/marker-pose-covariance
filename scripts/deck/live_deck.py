"""Live deck demo: 5 markers that check each other, beside the single marker of the baseline.

On the deck: each marker with its id, green if accepted and red with the reason if rejected
(residuo, consenso, ambiguidade), the axes, and the 3-sigma ellipse of the tip of the normal.
In the text: state (DETECTADO, PARCIAL, RASTREADO, PERDIDO), online sigma, processing time per
frame, and error and NEES against the ChArUco reference, measured in a second thread. The
estimates never use the reference.

Keys: R starts and stops a recording, L switches the side by side view, Q or ESC quits.
A recording writes, with the same name, <name>_raw.mjpg (every camera frame, untouched),
<name>.mp4 (the screen) and <name>.csv (every number on the screen, per processed frame).
<name>_raw.csv has the time of each raw frame, and <name>.json the camera controls.

Run:  python scripts/deck/live_deck.py                       # camera
      python scripts/deck/live_deck.py --source FILE.mjpg    # a recorded or synthetic video
      add --offline to process every frame of a file without a window and write the recording
"""
import argparse
import csv
import json
import re
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from capture_stills import FPS, HEIGHT, WIDTH, find_camera, lock_controls, open_camera, read_controls  # noqa: E402
from record_video import script_version  # noqa: E402
from src.deck.live import Checker, LivePipeline, centre_view, csv_row, deck_view, side_by_side  # noqa: E402
from src.deck.variants import configs  # noqa: E402
from src.deck.target import CAMERA, default_target  # noqa: E402
from src.pose import load_camera  # noqa: E402

WINDOW = "live_deck"
CHECK_MAX_AGE_S = 0.5


def read_mjpeg(path):
    """JPEG bytes of each frame of a file written by record_video.py or by this script."""
    data, start = Path(path).read_bytes(), 0
    while start < len(data):
        end = data.find(b"\xff\xd9\xff\xd8", start)
        end = len(data) if end < 0 else end + 2
        yield np.frombuffer(data, np.uint8, end - start, start)
        start = end


class FileCamera:
    """Plays a file at the camera rate, so a slow program loses frames as it would live."""

    def __init__(self, path):
        self.frames, self.next_at = read_mjpeg(path), None

    def read(self):
        data = next(self.frames, None)
        now = time.monotonic()
        self.next_at = now if self.next_at is None else self.next_at + 1 / FPS
        time.sleep(max(self.next_at - now, 0))
        return data is not None, data

    def release(self):
        pass


class Grabber(threading.Thread):
    """Newest JPEG for the screen, and every JPEG to the raw file while recording."""

    def __init__(self, cap):
        super().__init__(daemon=True)
        self.cap, self.ready = cap, threading.Condition()
        self.data, self.stamp, self.count, self.running = None, 0.0, 0, True
        self.raw = self.times = self.first = None

    def run(self):
        while self.running:
            ok, data = self.cap.read()
            now = time.monotonic()
            with self.ready:
                if not ok:
                    self.running = False
                else:
                    self.data, self.stamp, self.count = data, now, self.count + 1
                    if self.raw is not None:
                        self.write_raw()
                self.ready.notify_all()

    def write_raw(self):
        if self.first is None:
            self.first, self.first_stamp = self.count, self.stamp
        self.raw.write(np.asarray(self.data).tobytes())
        self.times.write(f"{self.count - self.first},{self.stamp - self.first_stamp:.4f}\n")

    def start_raw(self, path):
        with self.ready:
            self.first = None
            self.raw = open(path, "wb")
            self.times = open(path.with_suffix(".csv"), "w", encoding="utf-8")
            self.times.write("frame,time_s\n")

    def stop_raw(self):
        with self.ready:
            if self.raw is not None:
                self.raw.close()
                self.times.close()
                self.raw = None

    def next_frame(self, last):
        with self.ready:
            self.ready.wait_for(lambda: self.count > last or not self.running, timeout=5)
            return None if self.count <= last else (self.data, self.stamp, self.count)


class CheckWorker(threading.Thread):
    """Compares the newest estimate with the reference of the same frame, skipping what it cannot keep up with."""

    def __init__(self, checker):
        super().__init__(daemon=True)
        self.checker, self.ready = checker, threading.Condition()
        self.job, self.result, self.stamp, self.running = None, None, 0.0, True

    def submit(self, *job):
        with self.ready:
            self.job = job
            self.ready.notify()

    def latest(self):
        return self.result if time.monotonic() - self.stamp < CHECK_MAX_AGE_S else None

    def run(self):
        while self.running:
            with self.ready:
                self.ready.wait_for(lambda: self.job is not None or not self.running, timeout=0.5)
                job, self.job = self.job, None
            if job is not None:
                result = self.checker(*job)
                if result is not None:
                    self.result, self.stamp = result, time.monotonic()


def next_name(folder):
    used = [int(m[1]) for p in folder.glob("deck_take*") if (m := re.match(r"deck_take(\d+)", p.name))]
    return folder / f"deck_take{max(used, default=0) + 1:02d}"


class Recording:
    """The files of one take. The MP4 repeats frames to keep the real time."""

    def __init__(self, base, size, info):
        self.base = base
        self.video = cv2.VideoWriter(f"{base}.mp4", cv2.VideoWriter_fourcc(*"mp4v"), FPS, size)
        if not self.video.isOpened():
            raise SystemExit(f"Could not write {base}.mp4")
        Path(f"{base}.json").write_text(json.dumps(info, indent=1, ensure_ascii=False), encoding="utf-8")
        self.table, self.writer = open(f"{base}.csv", "w", encoding="utf-8", newline=""), None
        self.start, self.written, self.rows, self.size = None, 0, 0, size

    def add(self, view, row, stamp):
        self.start = stamp if self.start is None else self.start
        row = {**row, "frame": self.rows, "mp4_frame": self.written, "time_s": f"{stamp - self.start:.4f}"}
        if self.writer is None:
            self.writer = csv.DictWriter(self.table, list(row))
            self.writer.writeheader()
        self.writer.writerow(row)
        self.rows += 1
        if (view.shape[1], view.shape[0]) != self.size:
            view = cv2.resize(view, self.size)
        due = max(int(round((stamp - self.start) * FPS)) + 1, self.written + 1)
        while self.written < due:
            self.video.write(view)
            self.written += 1

    def close(self):
        self.video.release()
        self.table.close()
        print(f"{self.base.name}: {self.rows} quadros processados, {self.written / FPS:.1f} s de vídeo")


def compose(gray_image, f, deck, centre, target, camera, check, gain, ms, rate, recording, both):
    right = deck_view(gray_image, f, deck, target, camera, check, gain, ms, rate, recording)
    return side_by_side(centre_view(gray_image, f, centre, camera, check, gain), right) if both else right


def run_live(cap, target, camera, folder, gain, both, info, record=False):
    grabber, worker, pipeline = Grabber(cap), CheckWorker(Checker(target, camera)), LivePipeline(target, camera, configs()["C"])
    grabber.start()
    worker.start()
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, *((1600, 600) if both else (WIDTH, HEIGHT)))
    count, take, rate, last, times, lost = 0, None, 0.0, None, [], 0
    try:
        while True:
            item = grabber.next_frame(count)
            if item is None:
                print("A câmera parou de enviar quadros.")
                break
            data, stamp, new = item
            lost += new - count - 1 if count else 0
            count = new
            image = cv2.imdecode(np.asarray(data).ravel(), cv2.IMREAD_COLOR)
            if image is None:
                continue
            started = time.perf_counter()
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            f, deck, centre = pipeline.step(gray, stamp)
            ms = 1000 * (time.perf_counter() - started)
            times.append(ms)
            worker.submit(count, gray, deck, centre)
            check = worker.latest()
            if last is not None:
                rate = 0.9 * rate + 0.1 / max(stamp - last, 1e-3) if rate else 1 / max(stamp - last, 1e-3)
            last = stamp
            view = compose(image, f, deck, centre, target, camera, check, gain, ms, rate, take is not None, both)
            cv2.imshow(WINDOW, view)
            key = cv2.waitKey(1) & 0xFF
            first = grabber.first if take is not None else None
            if first is not None and count >= first:         # only frames that are also in the raw video
                row = csv_row(0, count - first, 0, 0.0, f, deck, centre, target, check, ms, rate)
                if check is not None:                        # negative: checked just before the recording began
                    row["check_raw_frame"] = check.frame - first
                take.add(view, row, stamp)
            if key in (ord("q"), 27):
                break
            if key == ord("l") and take is None:
                both = not both
            if key == ord("r") or record:
                record = False
                if take is None:
                    base = next_name(folder)
                    take = Recording(base, (view.shape[1], view.shape[0]), info())
                    grabber.start_raw(Path(f"{base}_raw.mjpg"))
                else:
                    grabber.stop_raw()
                    take.close()
                    take = None
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        grabber.stop_raw()
        if take is not None:
            take.close()
        grabber.running = worker.running = False
        grabber.join(timeout=2)
        worker.join(timeout=2)
        cv2.destroyAllWindows()
    if times:
        print(f"{len(times)} quadros processados, {lost} perdidos; processamento mediana {np.median(times):.1f} ms, "
              f"percentil 95 {np.percentile(times, 95):.1f} ms")


def run_offline(source, target, camera, base, gain, both, info):
    """Every frame of a file, with the reference of the same frame: repeatable."""
    pipeline, checker, take = LivePipeline(target, camera, configs()["C"]), Checker(target, camera), None
    for k, data in enumerate(read_mjpeg(source)):
        image = cv2.imdecode(data, cv2.IMREAD_COLOR)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        started = time.perf_counter()
        f, deck, centre = pipeline.step(gray, k / FPS)
        ms = 1000 * (time.perf_counter() - started)
        check = checker(k, gray, deck, centre)
        view = compose(image, f, deck, centre, target, camera, check, gain, ms, float(FPS), False, both)
        take = take or Recording(base, (view.shape[1], view.shape[0]), info())
        take.add(view, csv_row(k, k, k, 0.0, f, deck, centre, target, check, ms, float(FPS)), k / FPS)
    if take is not None:
        take.close()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", type=Path, help="MJPEG file played in place of the camera")
    ap.add_argument("--offline", action="store_true", help="with --source: every frame, no window, writes the recording")
    ap.add_argument("--device", help="video device (default: first camera found)")
    ap.add_argument("--camera-yaml", type=Path, default=CAMERA if CAMERA.exists() else ROOT / "calib/camera.yaml")
    ap.add_argument("--out", type=Path, default=ROOT / "video")
    ap.add_argument("--exposure", type=int, default=40, help="exposure_time_absolute, in units of 100 us")
    ap.add_argument("--gain", type=int, default=8)
    ap.add_argument("--white-balance", type=int, default=4000, help="colour temperature (K)")
    ap.add_argument("--ellipse-gain", type=float, default=3.0, help="magnification of the ellipse, shown on screen")
    ap.add_argument("--single-view", action="store_true", help="start with the deck alone, without the baseline beside it")
    ap.add_argument("--record", action="store_true", help="start recording at once")
    a = ap.parse_args(argv)
    if a.offline and a.source is None:
        ap.error("--offline needs --source")

    target, camera = default_target(), load_camera(a.camera_yaml)
    if not target.measured:
        print("AVISO: alvo ainda não calibrado. Uso o desenho; erro e NEES só valem depois de calib/calibrate.py --alvo deck5.")
    a.out.mkdir(parents=True, exist_ok=True)
    info = {"source": str(a.source) if a.source else "camera", "target_measured": target.measured,
            "camera_yaml": a.camera_yaml.name, "ellipse_gain": a.ellipse_gain, "version": script_version()}
    if a.offline:
        run_offline(a.source, target, camera, next_name(a.out), a.ellipse_gain, not a.single_view, lambda: info)
        return
    if a.source is not None:
        run_live(FileCamera(a.source), target, camera, a.out, a.ellipse_gain, not a.single_view, lambda: info, a.record)
        return
    device = a.device or find_camera()
    print(f"Câmera: {device}")
    cap = open_camera(device, raw_jpeg=True)
    try:
        lock_controls(device, a.exposure, a.gain, a.white_balance)
        run_live(cap, target, camera, a.out, a.ellipse_gain, not a.single_view,
                 lambda: {**info, "controls": read_controls(device)}, a.record)
    finally:
        cap.release()


if __name__ == "__main__":
    main()
