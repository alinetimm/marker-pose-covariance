"""On-screen guides for the recordings D0 to D9 (section 4 of revision/DECK5_PLANO.md).

Used by scripts/record_video.py. The rocking targets of D1 and D2 are the provisional
values of the plan (decision D9) and live in one place: SLOW and FAST.
"""
import json
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from capture_stills import FPS, GREEN, RED, YELLOW, estimate_pose, light_hint
from record_video import WHITE, Guide, Sample, tilt_side
from src.deck.guidance import MIN_REFERENCE, DeckGuide, glare_by_marker, washed_by_marker

N_MARKERS = 5
GLARE_SHARE = 0.03        # share of a marker saturated, or of its black cells washed, that counts as glare
SLOW = {"amplitude_deg": 10.0, "period_s": (4.0, 6.0)}
FAST = {"amplitude_deg": 20.0, "period_s": (1.0, 2.0)}


def deck_geometry(K):
    guide = DeckGuide(K)

    def observe(gray, geo, K, previous, dt):
        seen = guide.look(gray)
        sample = Sample(dt=dt or 0.0, board=seen.reference >= MIN_REFERENCE, marker=bool(seen.markers),
                        corners=seen.corners, visible=len(seen.markers))
        check = SimpleNamespace(corners=seen.corners, light="")
        if seen.corners is not None:
            tilt, normal, distance = estimate_pose(seen.corners, geo["objp_tabuleiro"], K)
            if tilt is not None:
                sample.tilt, sample.distance_m, sample.normal = tilt, distance / 1000, normal
                sample.side = tilt_side(normal)
            if previous is not None and dt:
                sample.speed = float(np.linalg.norm(seen.corners - previous, axis=2).mean()) / (dt * FPS)
            saturated = glare_by_marker(gray, seen.outlines)
            washed = washed_by_marker(gray, seen.outlines, guide.dictionary)
            sample.glared = sum(max(saturated.get(i, 0.0), washed.get(i, 0.0)) >= GLARE_SHARE for i in seen.outlines)
            check.light = light_hint(gray, np.clip(seen.corners, 0, [gray.shape[1] - 1, gray.shape[0] - 1]))
        return sample, check

    return {**guide.geo(), "observe": observe}


class DeckScene(Guide):
    """A deck recording: reference and marker rates on the first line."""
    needs_reference = True

    def rates(self):
        s = self.recent[-1] if self.recent else None
        return (f"Tempo: {self.elapsed:.0f}/{self.target_s:.0f} s   Referencia: {self.rate('board'):.0%}   "
                f"Marcadores: {0 if s is None else s.visible}/{N_MARKERS}", WHITE)

    def headline(self):
        if self.done:
            return "COMPLETO: aperte ESPACO", GREEN
        return self.lines()[-1] if self.recent else ("Comece", YELLOW)

    def common_lines(self):
        if self.needs_reference and self.recent and self.rate("board") < 0.8:
            return [("Referencia ChArUco falhando: aproxime, ilumine mais ou va mais devagar", YELLOW)]
        return []


class DeckStill(DeckScene):
    """D0: 5 s of slow frames in each of 12 ranges of distance and tilt, in any order.

    The reference gives the true pose of every frame, so nothing has to stay still: a hand
    tremor only has to be slow. The time adds up, and a fast moment does not reset it.
    """
    scene, title = "D0", "D0: devagar, pode segurar na mao. Qualquer ordem"
    distances = [(0.45, 1.05, "PERTO"), (1.05, 1.55, "MEIO"), (1.55, 2.1, "LONGE")]
    tilts = [(0, 15, "de frente"), (15, 30, "20 graus"), (30, 50, "40 graus"), (50, 72, "60 graus")]
    hold_s, max_speed = 5.0, 2.0              # max_speed: px per frame, about 1 px of blur at 15 ms

    def __init__(self):
        super().__init__()
        self.time = np.zeros((len(self.distances), len(self.tilts)))

    def carry(self, previous):
        self.time = previous.time.copy()

    def load(self, folder):
        path = Path(folder) / "D0_progress.json"
        if path.exists():
            self.time = np.array(json.loads(path.read_text())["seconds"], float)

    def save(self, folder):
        (Path(folder) / "D0_progress.json").write_text(json.dumps({"seconds": self.time.round(2).tolist()}))

    def cell(self, s):
        if s.distance_m is None or s.tilt is None:
            return None
        for i, (a, b, _) in enumerate(self.distances):
            for j, (c, d, _) in enumerate(self.tilts):
                if a <= s.distance_m < b and c <= s.tilt < d:
                    return i, j
        return None

    def observe(self, s):
        cell = self.cell(s)
        if cell and s.board and s.speed is not None and s.speed <= self.max_speed:
            self.time[cell] += s.dt

    @property
    def full(self):
        return self.time >= self.hold_s

    @property
    def done(self):
        return bool(self.full.all())

    def lines(self):
        out = [(f"{name}: " + "   ".join(f"{t[2]} {'OK' if v >= self.hold_s else f'{v:.0f}/{self.hold_s:.0f} s'}"
                                         for t, v in zip(self.tilts, row)), GREEN if row.min() >= self.hold_s else WHITE)
               for (_, _, name), row in zip(self.distances, self.time)]
        s = self.recent[-1] if self.recent else None
        if s is not None and s.distance_m is not None:
            out.append((f"Agora {s.distance_m:.2f} m, {s.tilt:.0f} graus, {s.visible}/{N_MARKERS} marcadores", WHITE))
        return out

    def headline(self):
        if self.done:
            return "COMPLETO: aperte ESPACO", GREEN
        s = self.recent[-1] if self.recent else None
        if s is None or not s.board or s.distance_m is None:
            return "NAO VEJO O ALVO INTEIRO", RED
        near, far = self.distances[0][0], self.distances[-1][1]
        if s.distance_m < near:
            return "PERTO DEMAIS: AFASTE", YELLOW
        if s.distance_m >= far:
            return "LONGE DEMAIS: APROXIME", YELLOW
        i = next(i for i, (a, b, _) in enumerate(self.distances) if s.distance_m < b)
        if self.full[i].all():
            j = min(np.flatnonzero(~self.full.all(1)), key=lambda j: abs(j - i))
            return f"{'APROXIME' if j < i else 'AFASTE'}: va para {self.distances[j][2]}", YELLOW
        here = self.cell(s)
        if here and not self.full[here]:
            if s.speed is not None and s.speed > self.max_speed:
                return "MAIS DEVAGAR", YELLOW
            return f"CONTANDO {self.time[here]:.0f}/{self.hold_s:.0f} s: segure assim", GREEN
        # The distance is fine: only the tilt changes. More tilt first, facing the camera last.
        missing = [j for j in range(len(self.tilts)) if not self.full[i, j]]
        steeper = [j for j in missing if self.tilts[j][0] > s.tilt]
        j = steeper[0] if steeper else missing[-1]
        goal = np.mean(self.tilts[j][:2]) if j else 0
        return f"NAO SAIA DAI. INCLINE {'MAIS' if goal > s.tilt else 'MENOS'}: {s.tilt:.0f} -> {goal:.0f} graus", YELLOW

    def summary(self):
        return f"{int(self.full.sum())}/{self.full.size} faixas completas em {self.elapsed:.0f} s"


class Rocking(DeckScene):
    """Amplitude and period of the last swings, measured on the normal of the target."""
    target = SLOW
    window_s = 12.0

    def __init__(self):
        super().__init__()
        self.track = deque()

    def observe(self, s):
        if s.normal is not None:
            self.track.append((self.elapsed, *np.degrees(np.arcsin(np.clip(s.normal[:2], -1, 1)))))
        while self.track and self.elapsed - self.track[0][0] > self.window_s:
            self.track.popleft()

    def swing(self):
        """(half amplitude in degrees, period in s) along the main axis; None while unknown."""
        if len(self.track) < 10:
            return None
        data = np.array(self.track)
        angles = data[:, 1:] - data[:, 1:].mean(0)
        x = angles @ np.linalg.svd(angles, full_matrices=False)[2][0]
        low, high = np.percentile(x, [5, 95])
        amplitude = (high - low) / 2
        if amplitude < 2.0:
            return amplitude, None
        state, ups = 0, []
        for t, v in zip(data[:, 0], x - (high + low) / 2):      # hysteresis: noise makes no crossings
            if v > 0.4 * amplitude and state <= 0:
                if state < 0:
                    ups.append(t)
                state = 1
            elif v < -0.4 * amplitude:
                state = -1
        return amplitude, float(np.mean(np.diff(ups))) if len(ups) > 1 else None

    def lines(self):
        out, goal, (short, long) = [self.rates()], self.target["amplitude_deg"], self.target["period_s"]
        swing = self.swing()
        if swing is None or swing[1] is None:
            return out + [(f"Balance +-{goal:.0f} graus, uma ida e volta em {short:.0f} a {long:.0f} s", YELLOW)]
        amplitude, period = swing
        out.append((f"Amplitude +-{amplitude:.0f} graus (meta {goal:.0f})   Periodo {period:.1f} s "
                    f"(meta {short:.0f} a {long:.0f})", WHITE))
        if period < short:
            return out + [("Rapido demais: mais devagar", RED)]
        if period > long:
            return out + [("Lento demais: mais rapido", RED)]
        if abs(amplitude - goal) > 0.4 * goal:
            return out + [("Incline " + ("mais" if amplitude < goal else "menos"), YELLOW)]
        return out + [("Bom ritmo. Alterne entre os lados e cima/baixo", GREEN)]

    def headline(self):
        """The order of the moment in large letters, with the time that is left."""
        warning = self.common_lines()
        if warning:
            return "APROXIME OU VA MAIS DEVAGAR", YELLOW
        if self.done:
            return "COMPLETO: aperte ESPACO", GREEN
        text, colour = self.lines()[-1]
        return f"{self.elapsed:.0f}/{self.target_s:.0f} s. {text}", colour

    def summary(self):
        swing = self.swing()
        if swing is None or swing[1] is None:
            return f"{self.elapsed:.0f} s, balanco nao medido"
        return f"{self.elapsed:.0f} s, no final +-{swing[0]:.0f} graus com periodo de {swing[1]:.1f} s"


class SlowRocking(Rocking):
    scene, title = "D1", "D1: balanco LENTO"


class FastRocking(Rocking):
    scene, title, target = "D2", "D2: balanco RAPIDO", FAST


class ExposureRocking(Rocking):
    scene, target = "D3", FAST
    title = "D3: igual ao D2. Grave uma tomada com --exposure 40 e outra com --exposure 150"


class PartialOcclusion(DeckScene):
    """D4: cover 1 to 4 markers, 10 times each, and show all five between occlusions."""
    scene, title = "D4", "D4: cubra alguns marcadores e descubra todos antes da proxima"
    each, min_s = 10, 0.5
    needs_reference = False

    def __init__(self):
        super().__init__()
        self.counts = dict.fromkeys(range(1, N_MARKERS), 0)
        self.dwell, self.armed = {}, False

    def observe(self, s):
        covered = N_MARKERS - s.visible
        if covered:
            self.dwell[covered] = self.dwell.get(covered, 0.0) + s.dt
            return
        if self.armed and self.dwell:
            held = max(self.dwell, key=self.dwell.get)
            if self.dwell[held] >= self.min_s and held in self.counts:
                self.counts[held] += 1
        self.dwell, self.armed = {}, True

    @property
    def done(self):
        return all(v >= self.each for v in self.counts.values())

    def lines(self):
        out = [self.rates(), ("Cobertos: " + "   ".join(f"{k}: {v}/{self.each}" for k, v in self.counts.items()), WHITE)]
        missing = [k for k, v in self.counts.items() if v < self.each]
        if not self.armed:
            return out + [("Mostre os 5 marcadores para comecar", YELLOW)]
        if not self.dwell:
            return out + ([(f"Agora cubra {missing[0]}", YELLOW)] if missing else [])
        held = max(self.dwell, key=self.dwell.get)
        if self.dwell[held] < self.min_s:
            return out + [(f"{held} coberto(s): segure", YELLOW)]
        return out + [(f"{held} coberto(s) ha {self.dwell[held]:.1f} s: pode descobrir", GREEN)]

    def summary(self):
        return "oclusoes " + ", ".join(f"{k} coberto(s): {v}" for k, v in self.counts.items())


class TotalOcclusion(DeckScene):
    """D5: cover the whole sheet for 0.5 to 3 s, 20 times."""
    scene, title = "D5", "D5: cubra a folha INTEIRA por 0.5 a 3 s, varias vezes"
    goal, min_s, max_s = 20, 0.5, 3.0
    needs_reference = False

    def __init__(self):
        super().__init__()
        self.durations, self.covered, self.seen = [], 0.0, False

    def observe(self, s):
        if s.visible == 0:
            self.covered += s.dt
            return
        if self.seen and self.min_s <= self.covered <= self.max_s:
            self.durations.append(self.covered)
        self.covered, self.seen = 0.0, True

    @property
    def done(self):
        return len(self.durations) >= self.goal

    def lines(self):
        out = [(f"Oclusoes boas: {len(self.durations)}/{self.goal}   Tempo: {self.elapsed:.0f} s", WHITE)]
        if self.covered == 0:
            return out + [("Cubra tudo. Varie a duracao entre 0.5 e 3 s, com o alvo em movimento lento", YELLOW)]
        if self.covered > self.max_s:
            return out + [(f"Coberto ha {self.covered:.1f} s: descubra agora", RED)]
        if self.covered < self.min_s:
            return out + [(f"Coberto: {self.covered:.1f} s, segure", YELLOW)]
        return out + [(f"Coberto: {self.covered:.1f} s: pode descobrir", GREEN)]

    def summary(self):
        if not self.durations:
            return "nenhuma oclusao total valida"
        return f"{len(self.durations)} oclusoes totais de {min(self.durations):.1f} a {max(self.durations):.1f} s"


class DeckGlare(DeckScene):
    """D6: glare on one marker, then on two."""
    scene, title = "D6", "D6: BRILHO da luminaria ou filme sobre 1 marcador, depois sobre 2"
    goal_s = 25.0

    def __init__(self):
        super().__init__()
        self.time = {1: 0.0, 2: 0.0}

    def observe(self, s):
        if s.glared in self.time:
            self.time[s.glared] += s.dt

    @property
    def done(self):
        return self.elapsed >= self.target_s and min(self.time.values()) >= self.goal_s

    def lines(self):
        out = [self.rates(), (f"Com brilho em 1 marcador: {self.time[1]:.0f}/{self.goal_s:.0f} s   "
                              f"em 2: {self.time[2]:.0f}/{self.goal_s:.0f} s", WHITE)]
        glared = self.recent[-1].glared if self.recent else 0
        if glared == 0:
            return out + [("Sem brilho sobre os marcadores: mova a luminaria", YELLOW)]
        if glared > 2:
            return out + [(f"Brilho em {glared} marcadores: reduza para 1 ou 2", RED)]
        return out + [(f"Brilho em {glared} marcador(es): continue devagar", GREEN)]

    def summary(self):
        return f"{self.elapsed:.0f} s, brilho em 1 marcador por {self.time[1]:.0f} s e em 2 por {self.time[2]:.0f} s"


class DistanceSweep(DeckScene):
    """D7: continuous approach from 3 m to 0.4 m."""
    scene, title = "D7", "D7: aproxime SEM PARAR de 3 m ate 0.4 m, e volte"
    edges = np.arange(0.4, 3.01, 0.2)
    each_s = 1.0
    needs_reference = False

    def __init__(self):
        super().__init__()
        self.time = np.zeros(len(self.edges) - 1)

    def observe(self, s):
        if s.distance_m is not None:
            k = np.searchsorted(self.edges, s.distance_m, side="right") - 1
            if 0 <= k < len(self.time):
                self.time[k] += s.dt

    @property
    def done(self):
        return self.elapsed >= self.target_s and (self.time >= self.each_s).all()

    def lines(self):
        s = self.recent[-1] if self.recent else None
        out = [self.rates()]
        if s is None or s.distance_m is None:
            return out + [("Alvo nao visivel", RED)]
        missing = np.flatnonzero(self.time < self.each_s)
        if not len(missing):
            return out + [(f"Agora a {s.distance_m:.2f} m. Todas as distancias cobertas", GREEN)]
        near = missing[np.argmin(np.abs(self.edges[missing] + 0.1 - s.distance_m))]
        return out + [(f"Agora a {s.distance_m:.2f} m. Faltam {len(missing)} faixas, a mais proxima em "
                       f"{self.edges[near] + 0.1:.1f} m", YELLOW)]

    def summary(self):
        return f"{self.elapsed:.0f} s, {(self.time >= self.each_s).sum()}/{len(self.time)} faixas de distancia"


class FrontalView(DeckScene):
    """D8: tilt below 10 degrees at 1.5 and 2.5 m, where a single marker flips."""
    scene, title = "D8", "D8: de FRENTE, abaixo de 10 graus, a 1.5 m e depois a 2.5 m"
    distances, tolerance_m, max_tilt, goal_s = (1.5, 2.5), 0.2, 10.0, 30.0
    needs_reference = False

    def __init__(self):
        super().__init__()
        self.time = dict.fromkeys(self.distances, 0.0)

    def observe(self, s):
        if s.tilt is not None and s.tilt < self.max_tilt:
            for d in self.distances:
                if abs(s.distance_m - d) <= self.tolerance_m:
                    self.time[d] += s.dt

    @property
    def done(self):
        return min(self.time.values()) >= self.goal_s

    def lines(self):
        s = self.recent[-1] if self.recent else None
        out = [self.rates(), ("   ".join(f"{d:.1f} m: {t:.0f}/{self.goal_s:.0f} s" for d, t in self.time.items()), WHITE)]
        missing = [d for d, t in self.time.items() if t < self.goal_s]
        if not missing:
            return out
        if s is None or s.tilt is None:
            return out + [("Alvo nao visivel", RED)]
        if abs(s.distance_m - missing[0]) > self.tolerance_m:
            return out + [(f"{'Aproxime' if s.distance_m > missing[0] else 'Afaste'}: agora {s.distance_m:.2f} m, "
                           f"meta {missing[0]:.1f} m", RED)]
        if s.tilt >= self.max_tilt:
            return out + [(f"{s.tilt:.0f} graus: fique mais de frente", RED)]
        return out + [(f"{s.tilt:.0f} graus: certo, balance pouco, sem passar de 10", GREEN)]

    def summary(self):
        return "frontal por " + ", ".join(f"{t:.0f} s a {d:.1f} m" for d, t in self.time.items())


class Descent(DeckScene):
    """D9: the camera comes down by hand on the target on the floor, from 1.8 m until it almost touches.

    A descent counts when the camera was high and then low. Low is a distance under low_m, or no
    marker in sight for 0.5 s after last_m. The distance is lost before the last marker is.
    """
    scene, title = "D9", "D9: alvo no CHAO. Desca devagar ate quase encostar, suba e repita"
    goal, high_m, last_m, low_m = 5, 1.6, 0.9, 0.12
    needs_reference = False

    def __init__(self):
        super().__init__()
        self.count, self.down, self.last, self.lost_s = 0, False, None, 0.0

    def observe(self, s):
        self.lost_s = 0.0 if s.visible else self.lost_s + s.dt
        if s.distance_m is not None:
            self.last = s.distance_m
        if self.last is None:
            return
        if not self.down and self.last >= self.high_m:
            self.down = True
        elif self.down and (self.last < self.low_m or (self.last < self.last_m and self.lost_s > 0.5)):
            self.down, self.count = False, self.count + 1

    @property
    def done(self):
        return self.count >= self.goal

    def lines(self):
        s = self.recent[-1] if self.recent else None
        out = [self.rates(), (f"Descidas: {self.count}/{self.goal}", WHITE)]
        at = "" if s is None or s.distance_m is None else f" (agora {s.distance_m:.2f} m)"
        if self.down:
            return out + [(f"DESCA devagar, ate quase encostar{at}", GREEN)]
        return out + [(f"SUBA ate {self.high_m:.1f} m ou mais{at}", YELLOW)]

    def summary(self):
        return f"{self.elapsed:.0f} s, {self.count} descidas"


DECK_SCENES = {c.scene: c for c in (DeckStill, SlowRocking, FastRocking, ExposureRocking, PartialOcclusion,
                                    TotalOcclusion, DeckGlare, DistanceSweep, FrontalView, Descent)}
