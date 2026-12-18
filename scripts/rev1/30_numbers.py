"""revision/numbers_old_new.csv: published number, number of the revision and its source.

Numbers that depend on decision D1 keep the published model here.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.rev1.core import *  # noqa: E402,F403

SUFFIX = {"Eone": "E1", "Efar": "Far", "Etwo": "E2", "Ethree": "E3", "Efive": "E5"}
GROUPS = {"pp": "still poses", "pl": "marker placement", "bs": "pseudo-marker", "bc": "both sigmas", "ec": "correlated corners",
          "rf": "residual reference", "ml": "maximum likelihood", "ef": "losses in E5", "am": "planar ambiguity",
          "cr": "corner refinement", "rs": "rolling shutter"}


def recording(key):
    return next((r for s, r in SUFFIX.items() if s in key), "E1" if key.startswith(("pp", "pl", "ml", "sigma", "speed")) else "all")


def main():
    rep = pd.read_csv(OUT / "reproduction.csv", dtype=str)
    new = {r.key: (r.published, r.rewritten, "scripts/rev1/12_reproduce.py", "main: " + GROUPS.get(r.key[:2], "Table I and speed bins"))
           for r in rep.itertuples()}
    abl = pd.read_csv(OUT / "ablation.csv").set_index(["model", "recording"])
    for key in list(new):
        if key.startswith("bt"):
            model = "effective" if "Effective" in key else "speed, bins"
            value = abl.loc[(model, recording(key)), "median_low" if key.endswith("Low") else "median_high"]
            new[key] = (new[key][0], f"{value:.1f}", "scripts/rev1/23_models.py", "stats.interval")
    models, static = json.loads((OUT / "models.json").read_text()), json.loads((OUT / "static.json").read_text())
    ref = models["residual_reference"]
    for key, field in (("rfMedian", "median"), ("rfLow", "low"), ("rfHigh", "high")):
        new[key] = (new[key][0], f"{ref['E2'][field]:.2f}", "scripts/rev1/23_models.py", "stats.residual_reference")
    new["rfInsideEtwo"] = (new["rfInsideEtwo"][0], f"{100 * ref['E2']['inside']:.0f}", "scripts/rev1/23_models.py", "stats.residual_reference")
    fair = static["pseudo_marker"]["left (as in the paper)"]
    for n, s in (("E1", "Eone"), ("E2", "Etwo"), ("E3", "Ethree")):
        new[f"bsMed{s}"] = (new[f"bsMed{s}"][0], f"{fair[n]['fair']['median_nees']:.1f}", "scripts/rev1/21_static.py", "main: A")
    old = {}
    import re
    for f in ("numbers.tex", "numbers_checks.tex"):
        old |= dict(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}", (ROOT / "revision/original" / f).read_text()))
    every = [fair[n]["fair"]["inflation"] for n in ("E1", "E2", "E3")]
    new |= {"bsFactorLow": (old["bsFactorLow"], f"{min(every):.1f}", "scripts/rev1/21_static.py", "main: A"),
            "bsFactorHigh": (old["bsFactorHigh"], f"{max(every):.1f}", "scripts/rev1/21_static.py", "main: A")}
    occ = json.loads((OUT / "occlusion.json").read_text())["methods"]
    for m, tag in (("hold", "Hold"), ("corners", "Corners"), ("ring", "Ring")):
        for n, s in (("E2_test", "Etwo"), ("E3", "Ethree"), ("E5", "Efive")):
            for b, t in (("all", ""), ("1-5", "KA"), ("6-15", "KB"), ("16-30", "KC"), ("31-60", "KD"), ("61-1000", "KE")):
                x = occ[m][n].get(b)
                for field, name, scale, digits in (("lost", "Lost", 100, 0), ("rot_deg", "Rot", 1, 2), ("trans_mm", "Trans", 1, 1)):
                    key = f"occ{tag}{s}{t}{name}"
                    if x and key in old and x[field] is not None and x[field] == x[field]:
                        new[key] = (old[key], f"{scale * x[field]:.{digits}f}", "scripts/rev1/25_occlusion.py", "main")
    for label, r in json.loads((OUT / "calibration.json").read_text())["range"].items():
        for k in ("rot_deg", "trans_mm", "fixed", "effective_published", "speed_published"):
            for i, end in enumerate(("min", "max")):
                new[f"cal_{k}_{NAMES[label]}_{end}"] = ("", f"{r[k][i]:.2f}", "scripts/rev1/20_calibration.py", "evaluate")
    for (model, rec), r in abl.iterrows():
        tag = model.replace(" ", "_").replace(",", "").replace(":", "")
        for k in ("median", "median_low", "median_high", "anees", "inside_95"):
            new[f"abl_{tag}_{rec}_{k}"] = ("", f"{r[k]:.4g}", "scripts/rev1/23_models.py", "main")
    survival = pd.read_csv(OUT / "survival.csv")
    for (limits, method, group), d in survival[survival.limits.str.startswith("15 deg")].groupby(["limits", "method", "group"]):
        half = d[d.survival < 0.5].k
        tag = "E5" if group == "E5" else "E2_E3"
        new[f"usable_{method}_{tag}_frames_to_half"] = ("", str(half.min()) if len(half) else f">{d.k.max()}", "scripts/rev1/25_occlusion.py", f"survival, {limits}")
    rows = [(k, *v, recording(k) if not k.startswith(("cal_", "abl_")) else next(x for x in NAMES.values() if f"_{x}_" in k)) for k, v in new.items()]
    pd.DataFrame(rows, columns=["key", "old", "new", "script", "function", "recording"]).to_csv(ROOT / "revision/numbers_old_new.csv", index=False)
    t = pd.DataFrame(rows, columns=["key", "old", "new", "script", "function", "recording"])
    t = t[t.old != ""]
    a, b = t.old.str.replace("{,}", "", regex=False).astype(float), t.new.astype(float)
    print(len(rows), "rows; with an old value", len(t))
    print(t[(a - b).abs() > 0.05 * a.abs().clip(lower=0.05)][["key", "old", "new"]].to_string(index=False))


if __name__ == "__main__":
    main()
