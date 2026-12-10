"""Rule-based, cautious interpretation of the growth-rate results.

Observations (what the numbers show) are kept separate from hypotheses
(possible biological explanations). No statistical test is performed because
every construct was measured in a single well per clone.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import CONTROLS, CONSTRUCTS, strain_info


def _pct(a, b):
    return (a - b) / b * 100.0


def _fmt(mu):
    return f"{mu:.3f} h⁻¹"


def build_interpretation(results: pd.DataFrame, excluded: set, settings) -> dict:
    r = results.copy()
    r["used"] = r["mu_max"].notna() & ~r["well"].isin(excluded)
    u = r[r["used"]]
    cons = u[u["strain"].isin(CONSTRUCTS)].copy()
    ctrl = u[u["strain"].isin(CONTROLS)]
    obs, hyp, lim = [], [], []

    if cons.empty:
        return {"observations": ["No construct well has a valid μmax – no interpretation possible."],
                "hypotheses": [], "limitations": [], "variability_pct": np.nan}

    cons["promoter"] = cons["strain"].map(lambda s: strain_info(s)["promoter"])
    cons["reporter"] = cons["strain"].map(lambda s: strain_info(s)["reporter"])

    # ---- reference variability: spread between replicate wells / clones -------
    spreads = []
    for st, g in u.groupby("strain"):
        if len(g) >= 2:
            spreads.append((f"the two {st} wells", abs(_pct(g["mu_max"].max(), g["mu_max"].min()))))
    c1 = u[u["strain"].isin(["G4 #1-1", "G4 #1-2"])]
    if len(c1) == 2:
        spreads.append(("the two clones of construct #1 (G4 #1-1 vs #1-2)",
                        abs(_pct(c1["mu_max"].max(), c1["mu_max"].min()))))
    var_ref = max((s for _, s in spreads), default=np.nan)
    if spreads:
        obs.append("Reference variability: μmax differed by " + "; ".join(
            f"{s:.1f} % between {name}" for name, s in spreads) +
            ". Differences of similar size between constructs cannot be distinguished from "
            "well-to-well or clone-to-clone variation in this dataset.")

    # ---- highest / lowest -------------------------------------------------------
    allw = u.sort_values("mu_max", ascending=False)
    top, bot = allw.iloc[0], allw.iloc[-1]
    obs.append(f"Highest observed μmax across all analysed wells: {top['strain']} (well {top['well']}, "
               f"{_fmt(top['mu_max'])}, doubling time {top['doubling_time_h']:.2f} h). Lowest: "
               f"{bot['strain']} (well {bot['well']}, {_fmt(bot['mu_max'])}, doubling time "
               f"{bot['doubling_time_h']:.2f} h). The full range is "
               f"{_pct(top['mu_max'], bot['mu_max']):.1f} % of the lowest value.")
    ct = cons.sort_values("mu_max", ascending=False)
    obs.append(f"Among the constructs, the highest observed μmax is {ct.iloc[0]['strain']} "
               f"({_fmt(ct.iloc[0]['mu_max'])}) and the lowest is {ct.iloc[-1]['strain']} "
               f"({_fmt(ct.iloc[-1]['mu_max'])}).")

    def compare(col, a, b):
        ga, gb = cons[cons[col] == a], cons[cons[col] == b]
        if ga.empty or gb.empty:
            return
        ma, mb = ga["mu_max"].mean(), gb["mu_max"].mean()
        d = _pct(ma, mb)
        within = (np.isfinite(var_ref) and abs(d) <= var_ref)
        obs.append(f"{a} constructs (n = {len(ga)} well(s): {', '.join(ga['strain'])}) had a mean μmax of "
                   f"{_fmt(ma)} vs {_fmt(mb)} for {b} constructs (n = {len(gb)}: {', '.join(gb['strain'])}), "
                   f"a difference of {d:+.1f} %. " +
                   ("This is within the reference variability above, so no difference in growth behaviour "
                    "can be claimed." if within else
                    "This exceeds the reference variability above, but that reference is itself based on a "
                    "single pair of wells/clones and n = 1 per construct, so it is an observation, not a "
                    "demonstrated effect."))

    compare("reporter", "GFP", "RFP")
    compare("promoter", "Synthetic", "TEF")

    # ---- vs controls (each separately) -----------------------------------------
    for c in CONTROLS:
        g = ctrl[ctrl["strain"] == c]
        all_c = r[r["strain"] == c]
        if g.empty:
            obs.append(f"{c}: no valid μmax in wells {', '.join(all_c['well'])} – no comparison possible.")
            continue
        mu_c = g["mu_max"].mean()
        diffs = ", ".join(f"{x['strain']} {_pct(x['mu_max'], mu_c):+.1f} %" for _, x in cons.iterrows())
        note = ""
        missing = all_c[~all_c["well"].isin(g["well"])]
        if len(missing):
            note = (f" Only {len(g)} of {len(all_c)} {c} wells were usable "
                    f"({', '.join(missing['well'])} not used: "
                    f"{'; '.join(missing['quality'].str.lower())}), so this control mean rests on a single well.")
        n_slower = int((cons["mu_max"] < mu_c).sum())
        obs.append(f"Compared with {c} (mean μmax {_fmt(mu_c)}, n = {len(g)} well(s)): {diffs}. "
                   f"{n_slower} of {len(cons)} construct wells grew more slowly than this control.{note}")

    # ---- fitness cost ------------------------------------------------------------
    mu_ctrl_all = ctrl["mu_max"]
    if len(mu_ctrl_all):
        lower_than_all = cons[cons["mu_max"] < mu_ctrl_all.min()]
        if lower_than_all.empty:
            obs.append("No construct grew more slowly than every control well. The data therefore provide "
                       "no evidence of a growth-rate (fitness) cost of reporter expression under these "
                       "conditions; equally, they cannot exclude a small cost below the detection limit "
                       "set by well-to-well variability.")
        else:
            obs.append("Construct(s) with μmax below every control well: " +
                       ", ".join(f"{x['strain']} ({_fmt(x['mu_max'])})" for _, x in lower_than_all.iterrows()) +
                       ". This is consistent with, but does not demonstrate, a fitness cost.")

    hyp += [
        "If a construct does grow more slowly, a possible explanation is the diversion of cellular "
        "resources (ribosomes, amino acids, energy) to heterologous protein synthesis ('protein burden'). "
        "This is a hypothesis: these OD600 data contain no measure of reporter expression level.",
        "Differences between promoter types can only be linked to promoter strength if expression is "
        "measured (e.g. GFP/RFP fluorescence normalised to OD600 in the same wells). Without such data, "
        "differences may equally reflect clone-specific effects (integration site, copy number, "
        "secondary mutations) or plate position effects.",
        "GFP and RFP differ in maturation, stability and possible toxicity; any reporter-dependent "
        "difference would require replicated measurements to separate from noise.",
        "BY4741 and YDK901-1 are distinct genetic backgrounds and may have intrinsically different growth "
        "rates; constructs should be compared with the background they were derived from.",
    ]

    lim += [
        "Each construct is represented by a single well of a single clone (construct #1: two clones, one "
        "well each). Standard deviations, confidence intervals across replicates and significance tests "
        "are therefore not possible for constructs; regression CIs describe only fit precision within one "
        "curve, not biological variability.",
        "YDK901-1 is represented by a single well (B6 was a medium-only blank); BY4741 by two wells; whether these are technical or biological "
        "replicates should be checked against the lab notes.",
        "μmax depends on the analysis choices (window length, R² threshold and especially blank "
        "correction). The applied settings are listed in the report; changing them changes absolute "
        "values but should be applied identically to all wells.",
        "Single plate, single experiment: plate-position effects (e.g. edge wells, evaporation, oxygen "
        "transfer in 24-well format) cannot be separated from strain effects.",
        "OD600 in a plate reader is not linear with cell density at high OD; μmax is estimated in the "
        "early-to-mid exponential phase, where this effect is smaller.",
    ]
    if settings.blank_mode == "none":
        lim.insert(0, "No blank (medium-only) value was subtracted. Raw OD600 includes the absorbance of the "
                      "plate and medium; because this offset is constant, ln(raw OD) rises more slowly than "
                      "ln(cell OD) and μmax is UNDERESTIMATED, most strongly at low OD. Relative comparisons "
                      "between wells fitted in a similar OD range are less affected than absolute values.")
    else:
        lim.insert(0, f"A blank of {settings.blank_value:.4f} OD was subtracted from all wells. "
                      "The accuracy of μmax depends on this value being the true medium/plate background.")
    return {"observations": obs, "hypotheses": hyp, "limitations": lim, "variability_pct": var_ref}
