"""Capture calibration stills from the webcam, with live quality checks.

Mode: 1280x960 MJPG with exposure, gain and white balance locked (the C270 has a
fixed-focus lens and exposes no focus control; a camera that has one gets it locked).

Live view: detected board, estimated tilt, and a 4x4 coverage map whose cells turn
green once a saved photo has corners there. A "Faca agora" line says what to do next:
the yellow cell to reach, or the tilt direction still missing. SPACE saves an
uncompressed PNG to data/raw/E0_stills/ only if the whole board is visible and the
image is sharp and still; otherwise the reason is shown. Q or ESC quits. Photos
already in the folder are counted on start and never overwritten.

The tilt shown uses a nominal K (--focal-px, principal point at the image centre),
because the real K is what these photos will produce. calib/relatorio.md gives the
final tilt of each photo.

Run: .venv/bin/python scripts/capture_stills.py
Then: .venv/bin/python calib/calibrate.py --fotos data/raw/E0_stills

For the target with 5 markers, add --alvo deck5 to both commands; the photos go to
data/raw/D_stills_2xA4. There the photos are taken by themselves: hold still for a moment in a
view that is still missing, and a shutter sound confirms each one.
"""
import argparse
import re
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from alvo.referencia import cantos_tabuleiro, carregar_geometria  # noqa: E402
from calib.calibrate import (  # noqa: E402
    MIN_NORMAL_CHANGE, SIDE_TILT_DEG, SIDES, board_sharpness, coverage_grid, tilt_and_normal, tilt_side)

WIDTH, HEIGHT, FPS = 1280, 960, 30
GRID = 4
TILT_TARGET_DEG = 30.0
PHOTO_TARGET = 25
TILTED_TARGET = 9
SIDE_TARGET = 4
REPEAT_MOVE_PX = 15.0
AUTO_FRAMES = 3              # good frames in a row before the automatic trigger
DARK_BOARD, BRIGHT_BOARD = 70, 225   # mean gray inside the board region
SIDE_LABEL = {"esquerda": "esquerdo", "direita": "direito", "topo": "de cima", "base": "de baixo"}
WINDOW = "capture_stills"
GREEN, RED, YELLOW = (0, 200, 0), (0, 0, 255), (0, 255, 255)


@dataclass
class Limits:
    min_sharpness: float = 60.0
    max_speed: float = 0.5   # px per frame at the nominal frame rate
    margin: int = 8          # min distance (px) from corners to the image edge


@dataclass
class Check:
    corners: np.ndarray | None = None
    tilt_deg: float | None = None
    sharpness: float | None = None
    speed: float | None = None
    normal: np.ndarray | None = None
    distance_mm: float | None = None
    light: str = ""
    problems: list = field(default_factory=list)

    @property
    def ok(self):
        return not self.problems


def nominal_camera(focal_px, size=(WIDTH, HEIGHT)):
    return np.array([[focal_px, 0, size[0] / 2], [0, focal_px, size[1] / 2], [0, 0, 1]])


def detect_board(gray, geo):
    """Corners of the chessboard, or of the target whose geometry brings its own detector."""
    return geo.get("detector", cantos_tabuleiro)(gray, geo)


def estimate_pose(corners, objp, K):
    """Tilt (deg), board normal and distance (mm) from a nominal K."""
    ok, rvec, tvec = cv2.solvePnP(objp, corners, K, None)
    if not ok:
        return None, None, None
    tilt, normal = tilt_and_normal(rvec)
    return tilt, normal, float(np.linalg.norm(tvec))


def light_hint(gray, corners):
    """Non-blocking advice about the exposure, from the brightness of the board region."""
    pts = corners.reshape(-1, 2)
    x0, y0 = np.floor(pts.min(0)).astype(int)
    x1, y1 = np.ceil(pts.max(0)).astype(int)
    level = float(gray[max(y0, 0):y1, max(x0, 0):x1].mean())
    if level < DARK_BOARD:
        return "alvo escuro: aumente --exposure ou a luz"
    if level > BRIGHT_BOARD:
        return "alvo estourado: reduza --exposure ou tire da luz direta"
    return ""


def evaluate(gray, geo, K, limits, previous=None, dt_s=None):
    """Check one frame. `previous` holds the corners of the frame before it."""
    check = Check(corners=detect_board(gray, geo))
    if check.corners is None:
        check.problems.append(geo["problem"]() if "problem" in geo else "tabuleiro incompleto")
        return check
    pts = check.corners.reshape(-1, 2)
    h, w = gray.shape[:2]
    if pts.min() < limits.margin or pts[:, 0].max() > w - 1 - limits.margin \
            or pts[:, 1].max() > h - 1 - limits.margin:
        check.problems.append("tabuleiro colado na borda")
    check.tilt_deg, check.normal, check.distance_mm = estimate_pose(check.corners, geo["objp_tabuleiro"], K)
    check.light = light_hint(gray, check.corners)
    check.sharpness = board_sharpness(gray, check.corners)
    if check.sharpness < limits.min_sharpness:
        check.problems.append("imagem borrada")
    if previous is None or not dt_s:
        check.problems.append("sem quadro anterior")
    else:
        shift = float(np.linalg.norm(check.corners - previous, axis=2).mean())
        check.speed = shift / (dt_s * FPS)
        if check.speed > limits.max_speed:
            check.problems.append("em movimento")
    return check


class Session:
    """Photos saved so far, restored from the folder on start."""
    photo_target, turned_target = PHOTO_TARGET, 0

    def __init__(self, folder, geo, K, size=(WIDTH, HEIGHT)):
        self.folder, self.size = Path(folder), size
        self.photo_target, self.turned_target = geo.get("photo_targets", (PHOTO_TARGET, 0))
        self.folder.mkdir(parents=True, exist_ok=True)
        self.photos, self.next_index = [], 1
        for path in sorted(self.folder.glob("still_*.png")):
            self.next_index = max(self.next_index, int(re.search(r"\d+", path.stem)[0]) + 1)
            gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            corners = None if gray is None else detect_board(gray, geo)
            if corners is None:
                print(f"Aviso: tabuleiro não detectado em {path.name}; ela não entra na contagem.")
                continue
            tilt, normal, _ = estimate_pose(corners, geo["objp_tabuleiro"], K)
            self.add(corners, tilt, normal)

    def add(self, corners, tilt_deg, normal):
        self.photos.append({"corners": corners, "tilt_deg": tilt_deg, "normal": normal})

    def save(self, frame, check):
        path = self.folder / f"still_{self.next_index:04d}.png"
        if not cv2.imwrite(str(path), frame, [cv2.IMWRITE_PNG_COMPRESSION, 0]):
            raise SystemExit(f"Could not write {path}")
        self.next_index += 1
        self.add(check.corners, check.tilt_deg, check.normal)
        return path

    @property
    def n_tilted(self):
        return sum(p["tilt_deg"] is not None and p["tilt_deg"] > TILT_TARGET_DEG for p in self.photos)

    @property
    def sides(self):
        """Photos per side of the board closest to the camera."""
        count = dict.fromkeys(SIDES, 0)
        for p in self.photos:
            if p["tilt_deg"] is not None and p["tilt_deg"] > SIDE_TILT_DEG:
                count[tilt_side(p["normal"])] += 1
        return count

    @property
    def turned(self):
        """Photos with the rows of the target closer to vertical in the image."""
        rows = (p["corners"].reshape(-1, 2)[1] - p["corners"].reshape(-1, 2)[0] for p in self.photos)
        return sum(abs(d[1]) > abs(d[0]) for d in rows)

    def wants(self, check):
        """True if the automatic trigger should take this view."""
        return not self.is_repeat(check) and len(self.photos) < self.photo_target

    def status(self, check):
        """Extra text lines of the live view."""
        return []

    def is_repeat(self, check, move_px=REPEAT_MOVE_PX, turn=MIN_NORMAL_CHANGE):
        """True if a saved photo already has about the same position and orientation."""
        for p in self.photos:
            moved = np.linalg.norm(p["corners"] - check.corners, axis=2).mean()
            if moved < move_px and p["normal"] is not None and check.normal is not None \
                    and np.linalg.norm(p["normal"][:2] - check.normal[:2]) < turn:
                return True
        return False

    def next_step(self):
        """What to do next, and the empty cell to reach (row, col) if that is the task."""
        grid = self.grid
        empty = [(r, c) for r in range(GRID) for c in range(GRID) if not grid[r, c]]
        if empty:
            centre = (GRID - 1) / 2
            cell = max(empty, key=lambda rc: (abs(rc[0] - centre) + abs(rc[1] - centre), -rc[0], -rc[1]))
            if not grid[-1].any():
                return "vire a placa de cabeca para baixo e leve o tabuleiro a celula amarela", cell
            return "leve o tabuleiro ate a celula amarela", cell
        sides = self.sides
        side = min(SIDES, key=lambda name: sides[name])
        if sides[side] < SIDE_TARGET:
            return f"incline com o lado {SIDE_LABEL[side]} mais perto da camera ({sides[side]}/{SIDE_TARGET})", None
        if self.n_tilted < TILTED_TARGET:
            return f"incline mais de {TILT_TARGET_DEG:.0f} graus ({self.n_tilted}/{TILTED_TARGET})", None
        if self.turned_target and self.turned < self.turned_target:
            return f"gire o alvo 90 graus, de pe na imagem ({self.turned}/{self.turned_target})", None
        if len(self.photos) < self.photo_target:
            return f"varie posicao e inclinacao ({len(self.photos)}/{self.photo_target} fotos)", None
        return "meta atingida: aperte Q para sair", None

    @property
    def grid(self):
        return coverage_grid(self.photos, self.size, cols=GRID, rows=GRID)

    @property
    def coverage(self):
        return float((self.grid > 0).mean())


def banner(view, lines):
    """Translucent text band, so the top of the image stays visible."""
    bar = view[:12 + 30 * len(lines)]
    bar[:] = (bar * 0.4).astype(np.uint8)
    for i, (text, color) in enumerate(lines):
        cv2.putText(view, text, (10, 28 + 30 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)


def draw(frame, check, session, pattern, message, auto=False):
    """Return an annotated copy; the frame itself stays clean for saving."""
    h, w = frame.shape[:2]
    view = frame.copy()
    tint = view.copy()
    step, target_cell = session.next_step()
    grid = session.grid
    xs = [w * i // GRID for i in range(GRID + 1)]
    ys = [h * i // GRID for i in range(GRID + 1)]
    for r in range(GRID):
        for c in range(GRID):
            if grid[r, c]:
                cv2.rectangle(tint, (xs[c], ys[r]), (xs[c + 1], ys[r + 1]), GREEN, -1)
    view = cv2.addWeighted(tint, 0.25, view, 0.75, 0)
    for x in xs[1:-1]:
        cv2.line(view, (x, 0), (x, h), (255, 255, 255), 1)
    for y in ys[1:-1]:
        cv2.line(view, (0, y), (w, y), (255, 255, 255), 1)
    if target_cell is not None:
        r, c = target_cell
        cv2.rectangle(view, (xs[c] + 3, ys[r] + 3), (xs[c + 1] - 3, ys[r + 1] - 3), YELLOW, 4)
    if check.corners is not None:
        cv2.drawChessboardCorners(view, pattern, check.corners, True)

    def fmt(value, spec):
        return "--" if value is None else format(value, spec)

    sides = session.sides
    lines = [
        (f"Fotos: {len(session.photos)}   >{TILT_TARGET_DEG:.0f} graus: {session.n_tilted}   "
         f"Cobertura: {session.coverage:.0%}   Lado perto: esq {sides['esquerda']} dir {sides['direita']} "
         f"cima {sides['topo']} baixo {sides['base']}", (255, 255, 255)),
        (f"Inclinacao: {fmt(check.tilt_deg, '.0f')} graus   Nitidez: {fmt(check.sharpness, '.0f')}   "
         f"Velocidade: {fmt(check.speed, '.2f')} px/quadro", (255, 255, 255)),
        (("PRONTO" if auto else "PRONTO: aperte espaco") if check.ok else "NAO SALVA: " + ", ".join(check.problems),
         GREEN if check.ok else RED),
        ("Faca agora: " + step, YELLOW),
    ]
    if check.corners is not None and session.is_repeat(check):
        lines.append(("Pose repetida: mude antes de salvar", YELLOW))
    lines += session.status(check)
    if auto:
        lines.append(("AUTOMATICO: segure parado que eu tiro a foto (A desliga)", GREEN))
    if check.light:
        lines.append((check.light, YELLOW))
    if message:
        lines.append((message, YELLOW))
    banner(view, lines)
    return view


class FrameGrabber(threading.Thread):
    """Keep only the newest frame, so slow detection never shows an old image."""

    def __init__(self, cap):
        super().__init__(daemon=True)
        self.cap, self.ready = cap, threading.Condition()
        self.frame, self.stamp, self.count, self.running = None, 0.0, 0, True

    def run(self):
        while self.running:
            ok, frame = self.cap.read()
            with self.ready:
                if not ok:
                    self.running = False
                else:
                    self.frame, self.stamp, self.count = frame, time.monotonic(), self.count + 1
                self.ready.notify_all()

    def next_frame(self, last_count):
        """Block until a frame newer than `last_count` arrives; None if the camera stops."""
        with self.ready:
            self.ready.wait_for(lambda: self.count > last_count or not self.running, timeout=5)
            if self.count <= last_count:
                return None
            return self.frame, self.stamp, self.count


def v4l2(device, *args):
    done = subprocess.run(["v4l2-ctl", "-d", device, *args], capture_output=True, text=True)
    if done.returncode:
        raise SystemExit(f"v4l2-ctl {' '.join(args)} failed: {done.stderr.strip()}")
    return done.stdout


def lock_controls(device, exposure, gain, white_balance):
    """Set manual controls and read them back; stop if one did not take effect."""
    available = v4l2(device, "--list-ctrls")
    wanted = {"auto_exposure": 1, "exposure_dynamic_framerate": 0, "exposure_time_absolute": exposure,
              "gain": gain, "white_balance_automatic": 0, "white_balance_temperature": white_balance}
    if "focus_automatic_continuous" in available:
        wanted["focus_automatic_continuous"] = 0
        print("Foco automático desligado.")
    else:
        print("Câmera sem controle de foco (lente de foco fixo).")
    for name, value in wanted.items():   # order matters: auto modes go off first
        if name in available:
            v4l2(device, "-c", f"{name}={value}")
    for name, value in wanted.items():
        if name in available:
            read = re.search(r":\s*(-?\d+)", v4l2(device, "-C", name))
            if read is None or int(read[1]) != value:
                raise SystemExit(f"Control {name} did not lock at {value}.")
    print(f"Travado: exposição {exposure}, ganho {gain}, balanço de branco {white_balance} K.")


def read_controls(device):
    """Every control the camera reports, read back from it: {name: value}."""
    return {m[1]: int(m[2]) for m in re.finditer(r"^\s*(\w+) 0x[0-9a-f]+ \(\w+\)\s*:.*?\bvalue=(-?\d+)",
                                                 v4l2(device, "--list-ctrls"), re.M)}


def find_camera():
    """The /dev/videoN number changes when the camera is plugged back in; the by-id link does not."""
    links = sorted(Path("/dev/v4l/by-id").glob("*-video-index0"))
    return str(links[0].resolve()) if links else "/dev/video0"


def open_camera(device, raw_jpeg=False):
    """Open the camera in the calibrated mode. With raw_jpeg, read() returns the JPEG bytes."""
    cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
    if not cap.isOpened():
        raise SystemExit(f"Could not open {device}")
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, FPS)
    size = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = int(cap.get(cv2.CAP_PROP_FOURCC)).to_bytes(4, "little").decode()
    if size != (WIDTH, HEIGHT) or fourcc != "MJPG":
        raise SystemExit(f"Camera mode is {size} {fourcc}, expected {WIDTH}x{HEIGHT} MJPG.")
    if raw_jpeg:
        cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)
    return cap


def play(name):
    """Short system sound, so the photos can be followed without looking at the screen."""
    path, player = Path(f"/usr/share/sounds/freedesktop/stereo/{name}.oga"), shutil.which("paplay")
    if path.exists() and player:
        subprocess.Popen([player, str(path)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def run(cap, session, geo, K, limits, auto=False):
    grabber = FrameGrabber(cap)
    grabber.start()
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, WIDTH, HEIGHT)
    previous, previous_stamp, count = None, None, 0
    message, message_until, steady, finished = "", 0.0, 0, False
    try:
        while True:
            item = grabber.next_frame(count)
            if item is None:
                print("A câmera parou de enviar quadros.")
                break
            frame, stamp, count = item
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            dt_s = None if previous_stamp is None else stamp - previous_stamp
            check = evaluate(gray, geo, K, limits, previous, dt_s)
            previous, previous_stamp = check.corners, stamp

            now = time.monotonic()
            cv2.imshow(WINDOW, draw(frame, check, session, geo["padrao"], message if now < message_until else "", auto))
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("a"):
                auto = not auto
            steady = steady + 1 if auto and check.ok and session.wants(check) else 0
            shoot = steady >= AUTO_FRAMES
            if key == ord(" ") or shoot:
                if check.ok:
                    steady = 0
                    path = session.save(frame, check)
                    message = f"Salva: {path.name}"
                    play("camera-shutter")
                    if len(session.photos) >= session.photo_target and not finished:
                        finished = True
                        play("complete")
                    print(f"{path.name}: inclinação {check.tilt_deg:.1f}°, nitidez {check.sharpness:.0f}, "
                          f"cobertura {session.coverage:.0%}")
                else:
                    message = "Nao salvou: " + ", ".join(check.problems)
                message_until = now + 2.0
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        grabber.running = False
        grabber.join(timeout=2)
        cv2.destroyAllWindows()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", help="video device (default: first camera found)")
    ap.add_argument("--alvo", choices=["tabuleiro", "deck5"], default="tabuleiro", help="which printed target")
    ap.add_argument("--out", type=Path, help="default: data/raw/E0_stills, or data/raw/D_stills_2xA4 for the deck")
    ap.add_argument("--exposure", type=int, default=150, help="exposure_time_absolute, in units of 100 us")
    ap.add_argument("--gain", type=int, default=8)
    ap.add_argument("--white-balance", type=int, default=4000, help="colour temperature (K)")
    ap.add_argument("--focal-px", type=float, default=1420, help="nominal focal length for the live tilt")
    ap.add_argument("--min-sharpness", type=float, default=Limits.min_sharpness,
                    help="min Laplacian variance inside the board region")
    ap.add_argument("--auto", action=argparse.BooleanOptionalAction, default=None,
                    help="take each useful photo without a key (default: on with --alvo deck5); A switches it")
    ap.add_argument("--max-speed", type=float, default=Limits.max_speed,
                    help="max mean corner speed against the previous frame (px/frame)")
    a = ap.parse_args(argv)

    K = nominal_camera(a.focal_px)
    if a.alvo == "deck5":
        from src.deck.guidance import DeckGuide
        geo = DeckGuide(K).geo()
    else:
        geo = carregar_geometria()
    if a.out is None and a.alvo == "deck5":
        from src.deck.target import LAYOUT
        a.out = ROOT / f"data/raw/D_stills_{LAYOUT}"       # photos of different targets must not mix
    a.out = a.out or ROOT / "data/raw/E0_stills"
    if a.alvo == "deck5":
        from deck.photo_session import DeckSession
        session = DeckSession(a.out, geo, K)
    else:
        session = Session(a.out, geo, K)
    print(f"{len(session.photos)} fotos já em {a.out}.")
    a.device = a.device or find_camera()
    print(f"Câmera: {a.device}")
    cap = open_camera(a.device)
    try:
        lock_controls(a.device, a.exposure, a.gain, a.white_balance)
        run(cap, session, geo, K, Limits(a.min_sharpness, a.max_speed),
            a.alvo == "deck5" if a.auto is None else a.auto)
    finally:
        cap.release()
    print(f"Total: {len(session.photos)} fotos, {session.n_tilted} acima de {TILT_TARGET_DEG:.0f}°, "
          f"cobertura {session.coverage:.0%}.")


if __name__ == "__main__":
    main()
