"""The estimators compared in phase D, with the noise and the limits fitted on D0 and D1."""
import json

import pandas as pd

from src.deck.estimator import COMBINED, FIXED, ONLINE, Config, DeckEstimator, centre_only
from src.deck.evaluate import RESULTS
from src.deck.flexible import FlexibleConfig, FlexibleEstimator
from src.deck.tracker import DeckTracker

SHIFT_PX, MIN_CAUGHT = 5, 0.98           # rule for the limits: catch this share of 5 px shifts,
                                         # and among those limits reject the fewest good markers
NAMES = {"A": "centre marker", "Ag": "centre marker, gates of Section III", "Af": "Ag + filter",
         "B": "5 markers, joint PnP", "C": "B + consensus and gates", "D": "C, online covariance",
         "Dc": "C, combined covariance", "Ec": "C + filter", "E": "D + filter", "F": "C, curvature estimated"}


def fitted():
    return json.loads((RESULTS / "fit.json").read_text(encoding="utf-8"))


def gate_limits():
    g = pd.read_csv(RESULTS / "gate_grid.csv")
    wide = g.pivot(index=["residual_p", "consensus_p"], columns="shift_px")
    ok = wide[wide["shifted_rejected"][SHIFT_PX] >= MIN_CAUGHT]
    residual, consensus = ok["good_rejected"][0].idxmin()
    return {"residual_p": float(residual), "consensus_p": float(consensus)}


def configs():
    f, limits = fitted(), gate_limits()
    centre = {"base_px": f["centre"]["base_px"], "gain": f["centre"]["gain"], "covariance": FIXED}
    deck = {"base_px": f["marker"]["base_px"], "gain": f["marker"]["gain"], "pose_base_px": f["deck"]["base_px"],
            "pose_gain": f["deck"]["gain"], "online_scale": f["online_scale"], **limits}
    return {"A": Config(**centre, gates=False, consensus=False),
            "Ag": Config(**centre, residual_p=0.99, ambiguity_ratio=3.0),
            "B": Config(**{**deck, "covariance": FIXED}, gates=False, consensus=False),
            "C": Config(**deck, covariance=FIXED), "D": Config(**deck, covariance=ONLINE),
            "Dc": Config(**deck, covariance=COMBINED), "F": FlexibleConfig(**deck, covariance=FIXED)}


BASE = {"Af": "Ag", "E": "D", "Ec": "C"}                 # the filtered variants and what they filter


def estimator(name, target, camera):
    config = configs()[BASE.get(name, name)]
    return (FlexibleEstimator if name == "F" else DeckEstimator)(target, camera, config)


def tracker(name, target, camera, filter_config=None):
    out = DeckTracker(target, camera, configs()[BASE[name]], filter_config, centre_only if name == "Af" else None)
    return out
