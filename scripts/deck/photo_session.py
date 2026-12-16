"""Which photos of the deck target are still missing, for scripts/capture_stills.py.

The plan is a table of 3 distances by 3 tilts with the same number of photos in each cell,
and a share of photos with the target turned by 90 degrees. The automatic trigger takes a
view only if its cell is not full and no saved photo looks like it.
"""
import numpy as np

from capture_stills import GREEN, SIDE_LABEL, SIDE_TILT_DEG, SIDES, YELLOW, Session, estimate_pose, tilt_side

DISTANCES = [(0.45, 0.9, "PERTO, 0.65 a 0.9 m"), (0.9, 1.5, "MEIO, 0.9 a 1.5 m"), (1.5, 2.6, "LONGE, 1.5 a 2.0 m")]
TILTS = [(0, 25, "quase de frente"), (25, 45, "inclinado 25 a 45 graus"), (45, 72, "inclinado 45 a 70 graus")]
MOVE_PX, TURN = 40.0, float(np.sin(np.radians(8)))     # closer than both to a saved photo is a repeat

LEAN = 0.08                                            # mean photo centre off the image centre, share of the side


def cell_of(distance_m, tilt_deg):
    for i, (a, b, _) in enumerate(DISTANCES):
        for j, (c, d, _) in enumerate(TILTS):
            if a <= distance_m < b and c <= tilt_deg < d:
                return i, j
    return None


def is_turned(corners):
    row = np.subtract(*corners.reshape(-1, 2)[[1, 0]])
    return abs(row[1]) > abs(row[0])


class DeckSession(Session):
    def __init__(self, folder, geo, K, **kw):
        self.geo, self.K, self.table, self.here = geo, K, np.zeros((3, 3), int), None
        super().__init__(folder, geo, K, **kw)

    @property
    def quota(self):
        return int(np.ceil(self.photo_target / self.table.size))

    def add(self, corners, tilt_deg, normal):
        super().add(corners, tilt_deg, normal)
        cell = cell_of(estimate_pose(corners, self.geo["objp_tabuleiro"], self.K)[2] / 1000, tilt_deg)
        if cell is not None:
            self.table[cell] += 1

    def wants(self, check):
        cell = cell_of(check.distance_mm / 1000, check.tilt_deg)
        if cell is None or self.table[cell] >= self.quota or len(self.photos) >= self.photo_target:
            return False
        upright_full = len(self.photos) - self.turned >= self.photo_target - self.turned_target
        if upright_full and not is_turned(check.corners):
            return False
        return not self.is_repeat(check, MOVE_PX, TURN)

    @property
    def empty_side(self):
        """Side of the image with too few photos, or "". The lens model needs all of it."""
        if len(self.photos) < 5:
            return ""
        x, y = np.mean([p["corners"].reshape(-1, 2).mean(0) for p in self.photos], axis=0) / self.size - 0.5
        if max(abs(x), abs(y)) < LEAN:
            return ""
        return ("CIMA" if y > 0 else "BAIXO") if abs(y) >= abs(x) else ("ESQUERDA" if x > 0 else "DIREITA")

    def next_step(self):
        """The missing cell nearest to the present view, which side to tilt, and when to turn."""
        if len(self.photos) >= self.photo_target:
            return "META ATINGIDA: aperte Q para sair", None
        missing = [(i, j) for i in range(3) for j in range(3) if self.table[i, j] < self.quota]
        if not missing:
            return "varie a posicao", None
        here = self.here or (0, 0)
        i, j = min(missing, key=lambda c: (abs(c[0] - here[0]), abs(c[1] - here[1]), c))
        move = DISTANCES[i][2]
        if self.here is not None:
            move = "DISTANCIA BOA" if i == here[0] else ("CHEGUE: " if i < here[0] else "AFASTE: ") + move
        words = f"{move}, {TILTS[j][2]} ({self.table[i, j]}/{self.quota})"
        if j:
            sides = self.sides
            words += f", lado {SIDE_LABEL[min(SIDES, key=lambda s: sides[s])]} para a camera"
        if self.turned * self.photo_target < self.turned_target * (len(self.photos) + 1) and len(self.photos) >= 10:
            words += ", alvo DE PE (girado 90)"
        if self.empty_side:
            words += f", mais para {self.empty_side} na tela"
        return words, None

    def status(self, check):
        rows = "   ".join(f"{name.split(',')[0]} {'/'.join(map(str, row))}" for (_, _, name), row in zip(DISTANCES, self.table))
        lines = [(f"Fotos por faixa (frente/media/forte), meta {self.quota} cada:  {rows}   De pe: {self.turned}/"
                  f"{self.turned_target}", (255, 255, 255))]
        if check.corners is None or check.distance_mm is None:
            return lines
        self.here = cell_of(check.distance_mm / 1000, check.tilt_deg) or self.here
        if not check.ok or len(self.photos) >= self.photo_target:
            return lines
        side = SIDE_LABEL[tilt_side(check.normal)] if check.tilt_deg > SIDE_TILT_DEG else None
        now = f"Agora {check.distance_mm / 1000:.2f} m, {check.tilt_deg:.0f} graus" + (f", lado {side} perto" if side else "")
        good = self.wants(check)
        return lines + [(now + (": boa, segure" if good else ": ja tenho essa, mude"), GREEN if good else YELLOW)]
