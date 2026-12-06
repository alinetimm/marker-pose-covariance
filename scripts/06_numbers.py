r"""LaTeX macros. Reads results/*.json, calib/camera.yaml and alvo/geometria_alvo.json;
writes paper/numbers.tex, so the text never carries a typed value. When
results/checks.json exists (scripts/08_checks.py), its macros go to a separate
paper/numbers_checks.tex.

Use in the paper: \input{numbers} and \input{numbers_checks}.
Run: .venv/bin/python scripts/06_numbers.py
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.covariance import CHI2_6_HIGH, CHI2_6_LOW, CHI2_6_MEDIAN  # noqa: E402

PAPER = ROOT / "paper"
VIDEO_NAMES = {"E1": "Eone", "E1_far": "Efar", "E2": "Etwo", "E3": "Ethree", "E5": "Efive"}
SIGMA_MODELS = ("fixed", "residual", "effective", "speed")
# Each bin keeps its letter in every video, even when a video has no frames in a bin.
SPEED_BINS = dict(zip(["0-0.3", "0.3-1", "1-3", "3-10", "10-1e+06"], "ABCDE"))
TILT_BINS = dict(zip(["0-15", "15-30", "30-45", "45-60", "60-90"], "ABCDE"))
K_BINS = dict(zip(["1-5", "6-15", "16-30", "31-60", "61-1000"], "ABCDE"))


def macro(name, value, digits=2):
    """One \\newcommand; LaTeX macro names take letters only."""
    if not re.fullmatch(r"[A-Za-z]+", name):
        raise ValueError(f"Invalid macro name: {name}")
    if isinstance(value, (float, np.floating)):
        text = f"{value:.{digits}f}"
    else:
        text = str(value)
    return f"\\newcommand{{\\{name}}}{{{text}}}"


def setup_macros(camera, geometry):
    board = geometry["tabuleiro"]
    marker = geometry["marcador"]
    return [macro("chiMedian", CHI2_6_MEDIAN, 2), macro("chiLow", CHI2_6_LOW, 2), macro("chiHigh", CHI2_6_HIGH, 2),
            macro("camWidth", camera["image_width"]), macro("camHeight", camera["image_height"]),
            macro("geoCornersX", board["cantos_internos"][0]), macro("geoCornersY", board["cantos_internos"][1]),
            macro("geoCorners", board["cantos_internos"][0] * board["cantos_internos"][1]),
            macro("geoSquare", float(board["quadrado_mm"]), 0), macro("geoMarker", float(marker["lado_mm"]), 0),
            macro("geoDictionary", marker["dicionario"].replace("_", r"\_"))]


def camera_macros(camera):
    K = camera["K"]
    v, t = camera["validation"], camera["target"]
    sd = camera["stability_sd_fx_fy_cx_cy_px"]
    return [macro("calibRMS", camera["rms_px"], 2), macro("calibFrames", camera["n_frames"]),
            macro("calibPhotos", camera["candidates"]),
            macro("calibFx", K[0][0], 1), macro("calibFy", K[1][1], 1), macro("calibCx", K[0][2], 1),
            macro("calibCy", K[1][2], 1), macro("calibKone", camera["dist_k1_k2_p1_p2_k3"][0], 3),
            macro("calibKtwo", camera["dist_k1_k2_p1_p2_k3"][1], 3),
            macro("calibSdFocal", max(sd[:2]), 1), macro("calibSdCentre", max(sd[2:]), 1),
            macro("calibHeldLow", v["held_out_rms_px"][0], 2), macro("calibHeldHigh", v["held_out_rms_px"][1], 2),
            macro("calibMarkerNominal", v["marker_nominal_rms_px"], 2),
            macro("calibMarkerMeasured", v["marker_measured_rms_px"], 2),
            macro("calibBend", t["max_bend_mm"], 1),
            macro("calibShiftLow", min(t["marker_shift_mm"]), 1), macro("calibShiftHigh", max(t["marker_shift_mm"]), 1),
            macro("calibSideLow", t["marker_side_mm"][0], 1), macro("calibSideHigh", t["marker_side_mm"][1], 1)]


def sigma_macros(sigma, nees):
    out = []
    for group, name in (("mjpg", "Mjpg"), ("vp8", "Vpeight")):
        out.append(macro(f"sigmaMarker{name}", sigma["groups"][group]["sigma_marker_px"], 2))
        out.append(macro(f"sigmaBoard{name}", sigma["groups"][group]["sigma_board_px"], 2))
    model = nees["speed_model"]
    return out + [macro("sigmaEffective", nees["effective"]["sigma_marker_px"], 2),
                  macro("sigmaFactor", nees["sigma_factor"], 1),
                  macro("speedBase", model["base_px"], 2), macro("speedGain", model["gain"], 2)]


def video_macros(nees):
    out = []
    for video, name in VIDEO_NAMES.items():
        entry = nees["videos"][video]
        out += [macro(f"{name}Frames", entry["detection"]["frames"]),
                macro(f"{name}Both", 100 * entry["detection"]["both"], 1),
                macro(f"{name}Rot", entry["error"]["median_rot_deg"], 2),
                macro(f"{name}Trans", entry["error"]["median_trans_mm"], 1),
                macro(f"{name}Distance", entry["error"]["median_distance_mm"] / 1000, 2),
                macro(f"{name}MaxTilt", entry["error"]["max_tilt_deg"], 0),
                macro(f"{name}Wrong", 100 * entry["error"]["second_closer"], 1)]
        for model in SIGMA_MODELS:
            label = model.capitalize()
            out += [macro(f"{name}Anees{label}", entry[model]["anees"], 1),
                    macro(f"{name}Median{label}", entry[model]["median"], 1),
                    macro(f"{name}Inside{label}", 100 * entry[model]["inside_95"], 0)]
        for key, part in entry["by_speed"].items():
            letter = SPEED_BINS[key]
            for model in ("fixed", "effective", "speed"):
                out.append(macro(f"{name}Speed{letter}{model.capitalize()}", part[model]["median"], 1))
            out.append(macro(f"{name}Speed{letter}Inside", 100 * part["speed"]["inside_95"], 0))
        for key, part in entry["by_tilt"].items():
            letter = TILT_BINS[key]
            out += [macro(f"{name}Tilt{letter}Rot", part["median_rot_deg"], 2),
                    macro(f"{name}Tilt{letter}Wrong", 100 * part["second_closer"], 1),
                    macro(f"{name}Tilt{letter}Frames", part["frames"])]
    return out


def occlusion_macros(occlusion):
    out = [macro("occWindows", occlusion["counts"]["synthetic_windows"]),
           macro("occReal", occlusion["counts"]["real_occlusions"])]
    for method in ("hold", "corners", "ring"):
        for group, name in (("E2_test", "Etwo"), ("E3", "Ethree"), ("E5", "Efive")):
            data = occlusion["methods"][method]["sets"][group]
            prefix = f"occ{method.capitalize()}{name}"
            whole = data["all"]
            out.append(macro(f"{prefix}Lost", 100 * whole["lost"], 0))
            if "median_rot_deg" in whole:
                out += [macro(f"{prefix}Rot", whole["median_rot_deg"], 2),
                        macro(f"{prefix}Trans", whole["median_trans_mm"], 1)]
            for key, part in data["by_k"].items():
                letter = K_BINS[key]
                out.append(macro(f"{prefix}K{letter}Lost", 100 * part["lost"], 0))
                if "nees_median" in part:
                    out += [macro(f"{prefix}K{letter}Rot", part["median_rot_deg"], 2),
                            macro(f"{prefix}K{letter}RotHigh", part["p95_rot_deg"], 1),
                            macro(f"{prefix}K{letter}Trans", part["median_trans_mm"], 1),
                            macro(f"{prefix}K{letter}TransHigh", part["p95_trans_mm"], 1),
                            macro(f"{prefix}K{letter}Nees", part["nees_median"], 1),
                            macro(f"{prefix}K{letter}Inside", 100 * part["inside_95"], 0)]
    return out


CHECK_COMPONENTS = {"e_rot_x_deg": "RotX", "e_rot_y_deg": "RotY", "e_rot_z_deg": "RotZ",
                    "e_t_x_mm": "TransX", "e_t_y_mm": "TransY", "e_t_z_mm": "TransZ"}
DISCOUNTS = {"velocity": "Vel", "velocity_times_rows": "Rows", "own_video_ceiling": "Own"}


def checks_macros(checks):
    """Macros of results/checks.json (scripts/08_checks.py), all prefixed chk."""
    out = [macro("chkFramePeriod", 1000 * checks["frame_period_s"], 1),
           macro("chkLineBound", checks["line_time_bound_us"], 1)]
    for video, name in VIDEO_NAMES.items():
        rs = checks["rolling_shutter"][video]
        line, partial, blur = rs["line_time"], rs["partial_poses"], rs["blur"]
        out += [macro(f"chkTau{name}", line["tau_us"], 1), macro(f"chkTauFrames{name}", line["frames"]),
                macro(f"chkTauSse{name}", 100 * line["sse_reduction"], 0),
                macro(f"chkPartialTauX{name}", partial["x"]["slope"], 1),
                macro(f"chkPartialTauY{name}", partial["y"]["slope"], 1),
                macro(f"chkPartialRot{name}", partial["median_rot_deg"], 2),
                macro(f"chkBlurRho{name}", blur["spearman_rms_speed"], 2)]
        for key, part in blur["by_speed"].items():
            letter = SPEED_BINS[key]
            out += [macro(f"chkBlur{name}{letter}", part["median_rms_px"], 2),
                    macro(f"chkBlurUndone{name}{letter}", part["median_rms_undone_px"], 2)]
        marker = checks["marker"][video]
        out += [macro(f"chkLagX{name}", marker["residual_x_on_vx"]["slope"], 1),
                macro(f"chkLagY{name}", marker["residual_y_on_vy"]["slope"], 1),
                macro(f"chkLagRsqX{name}", marker["residual_x_on_vx"]["r2"], 2),
                macro(f"chkLagRsqY{name}", marker["residual_y_on_vy"]["r2"], 2),
                macro(f"chkRowGap{name}", marker["median_d_row"], 0)]
        for component, label in CHECK_COMPONENTS.items():
            out.append(macro(f"chkErrRsq{label}{name}", marker["errors"]["per_px_frame"][component]["r2"], 2))
        discount = checks["discount"][video]
        out.append(macro(f"chkDiscBefore{name}", discount["before"]["median"], 1))
        for key, label in DISCOUNTS.items():
            out += [macro(f"chkDisc{label}{name}", discount[key]["median"], 1),
                    macro(f"chkDisc{label}Inside{name}", 100 * discount[key]["inside_95"], 0)]
    for video, part in checks["tails"].items():
        name = VIDEO_NAMES[video]
        out += [macro(f"chkTailAbove{name}", 100 * part["above_high"], 1),
                macro(f"chkTailBelow{name}", 100 * part["below_low"], 1),
                macro(f"chkTailTopShare{name}", 100 * part["top_share"], 0),
                macro(f"chkTailTopFrames{name}", part["top_frames"])]
    near = checks["tails"]["E5"]["near_loss"]
    out += [macro("chkNearLossWindow", near["within_frames"]), macro("chkNearLossTop", near["top_near_loss"]),
            macro("chkNearLossAll", 100 * near["all_near_loss"], 0)]
    far = checks["far"]
    out += [macro("chkFarSpeed", far["median_speed_px_frame"], 2), macro("chkFarStill", 100 * far["still_share"], 0),
            macro("chkFarHigh", far["high_frames"]), macro("chkFarHighWrong", 100 * far["high_second_closer"], 0),
            macro("chkFarWrong", 100 * far["all_second_closer"], 0)]
    return out


def main():
    nees = json.loads((ROOT / "results/nees.json").read_text(encoding="utf-8"))
    sigma = json.loads((ROOT / "results/sigma.json").read_text(encoding="utf-8"))
    occlusion = json.loads((ROOT / "results/occlusion.json").read_text(encoding="utf-8"))
    camera = yaml.safe_load((ROOT / "calib/camera.yaml").read_text(encoding="utf-8"))
    geometry = json.loads((ROOT / "alvo/geometria_alvo.json").read_text(encoding="utf-8"))
    header = "% Generated by scripts/06_numbers.py. Do not edit.\n"
    macros = (setup_macros(camera, geometry) + camera_macros(camera) + sigma_macros(sigma, nees)
              + video_macros(nees) + occlusion_macros(occlusion))
    (PAPER / "numbers.tex").write_text(header + "\n".join(macros) + "\n", encoding="utf-8")
    print(f"{len(macros)} macros")
    checks_path = ROOT / "results/checks.json"
    if checks_path.exists():
        checks = checks_macros(json.loads(checks_path.read_text(encoding="utf-8")))
        (PAPER / "numbers_checks.tex").write_text(header + "\n".join(checks) + "\n", encoding="utf-8")
        print(f"{len(checks)} check macros")


if __name__ == "__main__":
    main()
