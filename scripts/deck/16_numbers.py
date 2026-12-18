"""Every number of paper/deck5.tex, as LaTeX macros in paper/numbers_deck.tex.

Section III comes from revision/numbers_old_new.csv and results/rev1/; the deck from results/deck5/ and calib/deck5/.
A macro that the paper does not use is harmless; a number typed by hand in the paper is not.
Run: .venv/bin/python scripts/deck/16_numbers.py
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import chi2

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.deck.evaluate import PROC, RESULTS, TEST_SCENES, inside_95  # noqa: E402
from src.deck.variants import gate_limits  # noqa: E402

REV = ROOT / "results/rev1"
SCENES = {"D0-D1": "Fit", "D2-D6": "Test", "D0": "Dzero", "D1": "Done", "D2": "Dtwo", "D3": "Dthree", "D4": "Dfour", "D5": "Dfive", "D6": "Dsix"}
RECORDINGS = {"E1": "Eone", "Far": "Efar", "E2": "Etwo", "E3": "Ethree", "E5": "Efive"}
WORD = {0: "Zero", 1: "One", 2: "Two", 3: "Three", 4: "Four", 5: "Five", 10: "Ten", 20: "Twenty"}
MACROS = {}


def put(name, value):
    if not re.fullmatch(r"[A-Za-z]+", name) or name in MACROS:
        raise ValueError(f"macro {name!r} invalid or repeated")
    MACROS[name] = value


def count(n):
    return f"{int(n):,}".replace(",", "{,}")


def percent(x, digits=1):
    """Percentages near 100 keep two digits, so that 99.97 does not read as 100."""
    x = 100 * float(x)
    if x == 100:
        return "100"
    return f"{x:.2f}" if x > 99 else f"{x:.{digits}f}"


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def nees(x):
    return f"{x:.0f}" if x >= 100 else f"{x:.1f}"


def one_marker():
    old = pd.read_csv(ROOT / "revision/numbers_old_new.csv", dtype=str, keep_default_na=False).set_index("key").new
    for r, tag in RECORDINGS.items():
        put(f"one{tag}Rot", f"{float(old[tag + 'Rot']):.2f}")
        put(f"one{tag}Trans", f"{float(old[tag + 'Trans']):.1f}")
        for model, short in (("fixed", "Fixed"), ("residual", "Residual"), ("effective", "Effective"), ("speed_likelihood", "Speed")):
            key = f"abl_{model}_{r}_"
            put(f"one{tag}{short}", nees(float(old[key + "median"])))
            put(f"one{tag}{short}Low", nees(float(old[key + "median_low"])))
            put(f"one{tag}{short}High", nees(float(old[key + "median_high"])))
            put(f"one{tag}{short}Anees", nees(float(old[key + "anees"])))
            put(f"one{tag}{short}Inside", percent(old[key + "inside_95"], 0))
    tests = [float(old[f"abl_speed_likelihood_{r}_{k}"]) for r in RECORDINGS if r != "E1" for k in ("median",)]
    inside = [float(old[f"abl_speed_likelihood_{r}_inside_95"]) for r in RECORDINGS if r != "E1"]
    fixed = [float(old[f"abl_fixed_{r}_median"]) for r in RECORDINGS]
    put("oneSpeedMin", nees(min(tests))), put("oneSpeedMax", nees(max(tests)))
    put("oneInsideMin", percent(min(inside), 0)), put("oneInsideMax", percent(max(inside), 0))
    put("oneFixedMin", nees(min(fixed))), put("oneFixedMax", nees(max(fixed)))
    put("oneFactor", f"{float(old['sigmaFactor']):.2f}")
    put("oneBase", f"{float(old['mlBase']):.2f}"), put("oneGain", f"{float(old['mlGain']):.2f}")
    put("oneRestScatter", nees(float(old["ppScatter"]))), put("oneRestBias", nees(float(old["ppBias"])))
    put("oneRestPoses", f"{float(old['ppPoses']):.0f}")
    put("onePseudoLow", old["bsFactorLow"]), put("onePseudoHigh", old["bsFactorHigh"])
    put("oneWrongFar", f"{float(old['amWrongFar']):.1f}"), put("oneWrongEone", f"{float(old['amWrongEone']):.1f}")
    cal = [float(old[f"cal_fixed_{r}_{e}"]) for r in RECORDINGS for e in ("min", "max")]
    put("oneCalMin", nees(min(cal))), put("oneCalMax", nees(max(cal)))
    tau = [float(old[f"rsTau{t}"]) for t in ("Eone", "Efar", "Etwo", "Ethree")]
    put("oneTauMin", f"{min(tau):.1f}"), put("oneTauMax", f"{max(tau):.1f}")
    for r, tag in (("E2", "Etwo"), ("E3", "Ethree")):
        put(f"one{tag}Shutter", nees(float(old[f"abl_speed_likelihood_shutter_all_rows_{r}_median"])))
    g = pd.read_csv(REV / "gates.csv")
    r = g[(g.gate == "residual 99%, speed, likelihood") & (g.recording == "E5")].iloc[0]
    put("oneGateAnees", nees(r["anees (speed, likelihood)"])), put("oneGateNear", percent(r.target_removed, 0))
    r = g[(g.gate == "ambiguity 3") & (g.recording == "Far")].iloc[0]
    put("oneRatioWrong", percent(r.target_removed, 0)), put("oneRatioRight", percent(r.other_removed, 0))
    s = load(REV / "selection.json")
    put("oneDropEone", percent(s["E1"]["fast_dropped"] / s["E1"]["fast_marker"], 0))
    put("oneDropFar", percent(s["Far"]["fast_dropped"] / s["Far"]["fast_marker"], 0))
    side = load(REV / "side.json")
    put("oneSideMin", f"{min(x['median_side_px'] for x in side.values()):.0f}"), put("oneSideMax", f"{max(x['median_side_px'] for x in side.values()):.0f}")
    v = pd.read_csv(REV / "survival.csv")
    for m, tag in (("ring", "Ring"), ("hold", "Hold")):
        d = v[v.limits.str.startswith("15 deg") & (v.method == m) & (v.group == "E2 and E3") & (v.survival < 0.5)]
        put(f"oneHalf{tag}", f"{d.k.min() / 30:.1f}"), put(f"oneHalf{tag}Frames", str(d.k.min()))
    k = load(RESULTS / "k3_baseline.json")
    put("oneFactorKthree", f"{k['k1 k2 k3']['model']['factor']:.2f}")
    put("oneKthreeEtwo", nees(k["k1 k2 k3"]["E2"]["speed"]["median"]))
    q = load(ROOT / "results/sigma.json")["groups"]
    put("oneNoiseMjpg", f"{q['mjpg']['sigma_marker_px']:.2f}"), put("oneNoiseVpeight", f"{q['vp8']['sigma_marker_px']:.2f}")


def calibration():
    c = yaml.safe_load((ROOT / "calib/deck5/camera.yaml").read_text(encoding="utf-8"))
    report = (ROOT / "calib/deck5/relatorio.md").read_text(encoding="utf-8")

    def find(pattern):
        m = re.search(pattern, report)
        if not m:
            raise ValueError(f"not in the calibration report: {pattern}")
        return m.groups()
    total, used = find(r"`, (\d+) na pasta, (\d+) usadas")
    put("calPhotos", total), put("calUsed", used)
    put("calRms", f"{c['rms_px']:.2f}")
    low, high = find(r"fora do ajuste: ([\d.]+) a ([\d.]+) px")
    put("calHeldLow", f"{float(low):.2f}"), put("calHeldHigh", f"{float(high):.2f}")
    near, far, tilt = find(r"Distância: (\d+) a (\d+) mm; inclinação até (\d+)")
    put("calNear", f"{int(near) / 1000:.2f}"), put("calFar", f"{int(far) / 1000:.2f}"), put("calTilt", tilt)
    bend, = find(r"melhor plano\): ([\d.]+) mm")
    put("calBend", f"{float(bend):.1f}")
    x, y, _ = find(r"\| Desvio \| ([-+\d.]+) \| ([-+\d.]+) \| ([-+\d.]+)")
    put("calSeam", f"{np.hypot(float(x), float(y)):.1f}")
    nominal, measured = find(r"mediana de ([\d.]+) px com o desenho e ([\d.]+) px")
    put("calNominal", f"{float(nominal):.2f}"), put("calMeasured", f"{float(measured):.2f}")


def recordings():
    q = pd.read_csv(RESULTS / "quality.csv")
    q = q[q.used]
    put("recTakes", str(len(q))), put("recFrames", count(q.frames.sum()))
    put("recReferenced", count((q.frames * q.reference).round().sum()))
    put("recMinutes", f"{q.seconds.sum() / 60:.0f}")
    test = q[~q["take"].str[:2].isin(["D0", "D1"])]
    put("recTestFrames", count(test.frames.sum()))
    put("recTestReference", percent((test.frames * test.reference).sum() / test.frames.sum(), 0))
    put("recNear", f"{q.distance_p5_mm.min() / 1000:.1f}"), put("recFar", f"{q.distance_p95_mm.max() / 1000:.1f}")
    for s, d in q.groupby(q["take"].str[:2]):
        put(f"rec{SCENES[s]}Seconds", f"{d.seconds.sum():.0f}"), put(f"rec{SCENES[s]}Frames", count(d.frames.sum()))
        put(f"rec{SCENES[s]}Reference", percent((d.frames * d.reference).sum() / d.frames.sum(), 0))
        put(f"rec{SCENES[s]}Exposure", f"{d.exposure_ms.iloc[0]:.0f}"), put(f"rec{SCENES[s]}Takes", str(len(d)))
    put("descExposure", f"{json.load(open(ROOT / 'data/raw/D9_take01.json'))['exposure_ms']:.0f}")      # log of the descent
    for band, tag in (("1-3", "Slow"), ("10-20", "Fast"), ("20+", "Faster")):
        n = q[f"n_{band}"]
        put(f"recRef{tag}", percent((n * q[f"ref_{band}"].fillna(0)).sum() / n.sum(), 0))


def ablation():
    t = pd.read_csv(RESULTS / "ablation.csv")
    for r in t.itertuples():
        base = f"ab{r.variant}{SCENES[r.scene]}"
        put(base + "Frames", count(r.frames)), put(base + "Offered", percent(r.offered)), put(base + "Usable", percent(r.usable))
        put(base + "Wrong", count(r.wrong_frames))
        put(base + "Rot", f"{r.deg:.2f}"), put(base + "RotHigh", f"{r.deg_p95:.2f}" if r.deg_p95 < 10 else f"{r.deg_p95:.1f}")
        put(base + "Trans", f"{r.mm:.2f}" if r.mm < 10 else f"{r.mm:.1f}"), put(base + "TransHigh", f"{r.mm_p95:.1f}")
        put(base + "Nees", f"{r.nees:.1f}"), put(base + "NeesLow", f"{r.nees_low:.1f}"), put(base + "NeesHigh", f"{r.nees_high:.1f}")
        put(base + "Anees", nees(r.anees)), put(base + "Inside", percent(r.inside))
    f = load(RESULTS / "fit.json")
    for k, tag in (("marker", "Marker"), ("centre", "Centre"), ("deck", "Deck")):
        put(f"fit{tag}Base", f"{f[k]['base_px']:.2f}"), put(f"fit{tag}Gain", f"{f[k]['gain']:.2f}")
    put("fitOnline", f"{f['online_scale']:.2f}")
    limits = gate_limits()
    put("gateResidual", f"{chi2.ppf(limits['residual_p'], 2):.1f}"), put("gateConsensus", f"{chi2.ppf(limits['consensus_p'], 6):.1f}")
    g = pd.read_csv(RESULTS / "gate_grid.csv")
    rule = g[np.isclose(g.residual_p, limits["residual_p"], rtol=0, atol=1e-12) & np.isclose(g.consensus_p, limits["consensus_p"], rtol=0, atol=1e-9)]
    put("gateGood", percent(rule[rule.shift_px == 0].good_rejected.iloc[0]))
    put("gateCaught", percent(rule[rule.shift_px == 5].shifted_rejected.iloc[0]))
    put("chiMedian", f"{chi2.median(6):.2f}"), put("chiLow", f"{chi2.ppf(.025, 6):.2f}"), put("chiHigh", f"{chi2.ppf(.975, 6):.2f}")


def tests():
    t, b = load(RESULTS / "tests.json"), load(RESULTS / "bias_time.json")
    g = t["real_gates"]
    put("gateMarkers", count(g["markers"])), put("gateRejected", count(g["rejected"]))
    worst = g["by_error_px"][-1]
    put("gateWrong", str(worst["markers"])), put("gateWrongRejected", str(worst["rejected"]))
    put("gateFlipped", count(g["wrong_first_solution"])), put("gateSolved", count(g["solved_by_consensus"]))
    put("gateBeyond", count(g["pose_beyond_limits"])), put("gateBeyondRejected", count(g["rejected_and_beyond"]))
    put("gatePrecision", percent(g["rejected_and_beyond"] / g["rejected"], 0)), put("gateRecall", percent(g["rejected_and_beyond"] / g["pose_beyond_limits"], 0))
    for r in t["shifted"]:
        base = f"shift{r['variant']}{WORD[r['shift']]}"
        put(base + "Rot", f"{r['deg']:.2f}"), put(base + "Trans", f"{r['mm']:.1f}"), put(base + "Nees", nees(r["nees"]))
        put(base + "Usable", percent(r["usable"])), put(base + "Caught", percent(r["caught"])), put(base + "Inside", percent(r["inside"], 0))
    put("shiftFrames", count(t["shifted"][0]["n"]))
    for r in t["subsets"]:
        base = f"sub{r['variant']}{WORD[r['markers']]}"
        put(base + "Rot", f"{r['deg']:.2f}"), put(base + "Trans", f"{r['mm']:.1f}"), put(base + "Offered", percent(r["offered"])), put(base + "Inside", percent(r["inside"], 0))
    put("subFrames", count(next(r["n"] for r in t["subsets"] if r["markers"] == 5)))
    for r in t["hidden"]:
        tag = {0.25: "Quarter", 0.5: "Half", 1.0: "Second", 1.5: "Long"}[r["length"]]
        put(f"lost{SCENES[r['scene']]}{tag}", percent(r["usable"], 0)), put(f"lost{SCENES[r['scene']]}{tag}N", str(r["n"]))
        put(f"lost{SCENES[r['scene']]}{tag}Inside", percent(r["inside"], 0))
    put("lostInsideMin", percent(min(r["inside"] for r in t["hidden"]), 0)), put("lostInsideMax", percent(max(r["inside"] for r in t["hidden"]), 0))
    c = pd.DataFrame(t["corners"])
    for kind in "LX":
        d = c[c.kind == kind]
        put(f"corner{kind}JitterMin", f"{d.jitter_px.min():.2f}"), put(f"corner{kind}JitterMax", f"{d.jitter_px.max():.2f}")
        put(f"corner{kind}StaticMin", f"{d.static_px.min():.2f}"), put(f"corner{kind}StaticMax", f"{d.static_px.max():.2f}")
    put("cornerCells", str(int(c[c.kind == "L"].static_px.notna().sum())))
    time = b["time"]
    for k, tag in (("detection", "Detect"), ("A", "One"), ("B", "Joint"), ("C", "Deck"), ("Ec", "Filter")):
        put(f"time{tag}", f"{time[k]['median_ms']:.1f}")
    put("timeTotal", f"{time['detection']['median_ms'] + time['C']['median_ms']:.1f}")
    edge = {r["take"]: [v for k, v in r.items() if k != "take"] for r in b["edge_px"]}
    put("edgeDarkMin", f"{min(edge['D3_take02']):.2f}"), put("edgeDarkMax", f"{max(edge['D3_take02']):.2f}")
    single = {r["id"]: r for r in b["single"]}
    best = max((single[i] for i in range(4)), key=lambda r: r["usable"])
    put("bestCornerUsable", percent(best["usable"])), put("bestCornerRot", f"{best['deg']:.2f}"), put("bestCornerTrans", f"{best['mm']:.1f}")


def by_speed():
    e = pd.read_parquet(PROC / "evaluation.parquet")
    e = e[e["take"].str[:2].isin(TEST_SCENES) & e.offered]
    for v in "AC":
        for low, high, tag in ((-1, 1, "Slow"), (5, 10, "Fast"), (10, 20, "Faster")):
            d = e[(e.variant == v) & (e.speed > low) & (e.speed <= high)]
            put(f"speed{v}{tag}Inside", percent(inside_95(d.nees), 0)), put(f"speed{v}{tag}Nees", f"{d.nees.median():.1f}")
            put(f"speed{v}{tag}N", count(len(d)))


def share(x):
    """Share of 200 landings: one digit always, because the next one is not there."""
    return "100" if x == 1 else f"{100 * x:.1f}"


def landing():
    """Numbers of paper/landing.tex: emulated distance, the recorded descents and the simulated landings."""
    e, d = load(RESULTS / "emulation.json"), load(RESULTS / "descent.json")["D9_take01"]
    names = {"(20, 25]": "Twenty", "(15, 20]": "Fifteen", "(12, 15]": "Twelve", "(10, 12]": "Ten", "(60, 100]": "Large"}
    for r in e["far"]:
        if r["variant"] in ("A", "C", "sheet") and r["band"] in names:
            base = f"far{ {'A': 'One', 'C': 'Deck', 'sheet': 'Outer'}[r['variant']]}{names[r['band']]}"
            put(base, percent(r["usable"]))
            if r["pose"]:
                put(base + "Rot", f"{r['deg']:.2f}")
    put("farFrames", count(sum(r["frames"] for r in e["far"] if r["variant"] == "C") / 8)), put("farDetectHalf", f"{e['detection']['half_px']:.0f}")
    focal = yaml.safe_load((ROOT / "calib/deck5/camera.yaml").read_text(encoding="utf-8"))["K"][0][0]
    put("reachBench", f"{focal * 0.07 / 20:.1f}"), put("reachPerMetre", f"{20 / focal * 1000:.0f}")
    for size, tag in ((1920, "Full"), (3840, "Four")):
        put(f"reachWide{tag}", f"{size / 2 / np.tan(np.radians(50)) * 0.07 / 20:.1f}")
    put("descFrames", count(d["frames"])), put("descSeconds", f"{d['seconds']:.0f}")
    put("descGapMin", f"{min(d['gaps_s']):.1f}"), put("descGapMax", f"{max(d['gaps_s']):.1f}"), put("descGaps", str(len(d["gaps_s"])))
    for b in d["bands"]:
        tag = {0: "Last", 200: "TwentyCm", 250: "QuarterM", 300: "ThirtyCm", 350: "ThirtyFiveCm", 400: "FortyCm", 500: "HalfM", 700: "SeventyCm", 1000: "OneM"}[int(b["low"])]
        for k in ("deck", "centre", "small"):
            put(f"desc{k.capitalize()}{tag}", percent(b[k], 0))
    put("descNearDeck", percent(d["near"]["deck"], 0)), put("descNearSmall", percent(d["near"]["small"], 0))
    t = pd.read_csv(RESULTS / "landing.csv")
    target = {"small": "Small", "large": "Large", "large x2": "Larger", "deck": "Deck", "deck x2": "Double", "nested": "Nested", "perfect": "True"}
    for r in t[(t.test == "targets") & ~t.cover].itertuples():
        put(f"land{target[r.target]}{r.sea.capitalize()}", share(r.good))
    put("landRuns", str(int(t.runs.iloc[0])))
    q = pd.read_csv(RESULTS / "requirements.csv")
    put("landTotal", count(t.runs.sum() + q.runs.sum()))
    put("landWorst", f"{100 * max((q.good_high - q.good_low) / 2):.0f}")
    angle = {0: "Zero", 3: "Three", 6: "Six", 9: "Nine", 12: "Twelve", 15: "Fifteen"}
    for r in q[q.test == "tilt"].itertuples():
        put(f"sway{'True' if r.target == 'perfect' else r.rule.capitalize()}{angle[int(r.amplitude)]}", share(r.good))
    late = {0.0: "Zero", 0.13: "One", 0.27: "Two", 0.4: "Three", 0.53: "Four", 0.8: "Six"}
    for r in q[q.test == "delay"].itertuples():
        put(f"delay{'With' if r.compensate else 'Without'}{late[round(r.delay, 2)]}", share(r.good))
    for r in q[q.test == "gain"].itertuples():
        put(f"gain{ {0.6: 'Slowest', 1.2: 'Slow'}[r.gain]}{late[round(r.delay, 2)]}", share(r.good))
    for r in q[q.test == "stamp"].itertuples():
        put(f"stamp{ {0.07: 'One', 0.13: 'Two', 0.2: 'Three', 0.27: 'Four'}[round(r.stamp, 2)]}", share(r.good))
    for r in q[(q.test == "outage") & (q.target == "deck")].itertuples():
        tag = f"loss{r.rule.capitalize()}{ {0.25: 'Quarter', 0.5: 'Half', 1.0: 'One', 2.0: 'Two', 4.0: 'Four'}[r.outage]}"
        put(tag + "Good", share(r.good)), put(tag + "Bad", share(r.bad)), put(tag + "None", share(getattr(r, "none")))
    for r in q[(q.test == "blind") & (q.sea == "moderate")].itertuples():
        put(f"blind{ {300: 'Three', 400: 'Four', 500: 'Five', 600: 'Six'}[int(r.blind)]}", share(r.good))
    rough = q[(q.test == "blind") & (q.sea == "rough")]
    put("blindRoughMin", share(rough.good.min())), put("blindRoughMax", share(rough.good.max()))
    for r in q[q.test == "camera"].itertuples():
        put(f"cam{ {'C270': 'Bench', 'wide 1080p': 'Full', 'wide 4K': 'Four'}[r.camera]}{target[r.target]}{ {5000: 'Five', 10000: 'Ten'}[r.height]}", share(r.good))
    for r in q[(q.test == "together") & (q.rule == "full")].itertuples():
        put(f"both{target[r.target]}{r.sea.capitalize()}", share(r.good))
    runs = pd.read_parquet(PROC / "landing_runs.parquet")
    rough = runs[(runs.test == "targets") & (runs.sea == "rough") & ~runs.cover]
    for k in ("deck", "perfect"):
        put(f"roughTilt{target[k]}", percent((rough[rough.target == k].tilt >= 8).mean(), 0))
    last = runs[(runs.test == "targets") & (runs.sea == "moderate") & ~runs.cover & (runs.target == "large x2")]
    put("landLargerBlind", f"{last.blind_s.median():.1f}")


def main():
    one_marker(), calibration(), recordings(), ablation(), tests(), by_speed(), landing()
    out = ROOT / "paper/numbers_deck.tex"
    lines = ["% Generated by scripts/deck/16_numbers.py. Do not edit."]
    lines += [rf"\newcommand{{\{k}}}{{{v}}}" for k, v in MACROS.items()]
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{out.relative_to(ROOT)}: {len(MACROS)} macros")


if __name__ == "__main__":
    main()
