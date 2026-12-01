import pandas as pd
import numpy as np
from pathlib import Path
from scipy import stats
import statsmodels.formula.api as smf

import sys
sys.path.append(r"E:\NFL-Big-Data-Bowl-2027\src")
from ol_deep_analysis import ol_pp, meta, wave_df, rbi_cols

# 1. Within-cohort z-score for RBI
w = wave_df.merge(meta[["nfl_id", "draft_year"]], on="nfl_id").dropna(subset=rbi_cols).copy()
for c in rbi_cols:
    w[f"cz_{c}"] = w.groupby("draft_year")[c].transform(lambda s: (s - s.mean()) / s.std())
w["RBI_cohort"] = (w["cz_wave_trough_avec"] + w["cz_wave_braking"] + w["cz_wave_mean_reaccel"] - w["cz_wave_trough_dwell"]) / 4.0
w["RBI_cz"] = w.groupby("draft_year")["RBI_cohort"].transform(lambda s: (s - s.mean()) / s.std())

# 2. Test on All-Seasons (n_snaps >= 50) AND Rookie-Season (season == draft_year, n_snaps >= 25)
ol_all = ol_pp.groupby("nfl_id").agg(
    n_snaps=("pa", "size"),
    press_rate=("pa", "mean"),
    peak_prob=("ppp", "mean"),
    pa_oe=("pa_oe", "mean"),
    ppp_oe=("ppp_oe", "mean"),
).reset_index()

ol_pp_meta = ol_pp.merge(meta[["nfl_id", "draft_year"]], on="nfl_id")
ol_rook = ol_pp_meta[ol_pp_meta["season"] == ol_pp_meta["draft_year"]].groupby("nfl_id").agg(
    n_snaps=("pa", "size"),
    press_rate=("pa", "mean"),
    peak_prob=("ppp", "mean"),
    pa_oe=("pa_oe", "mean"),
    ppp_oe=("ppp_oe", "mean"),
).reset_index()

for label, agg_df, min_snaps in [("ALL SEASONS", ol_all, 50), ("ROOKIE SEASON", ol_rook, 25)]:
    m = agg_df[agg_df["n_snaps"] >= min_snaps].merge(meta, on="nfl_id").merge(w[["nfl_id", "RBI_cz"] + [f"cz_{c}" for c in rbi_cols]], on="nfl_id")
    m["is_tackle"] = (m["nfl_position"] == "T").astype(int)
    print(f"\n================ {label} (n={len(m)}, min_snaps={min_snaps}) ================")
    for y in ["ppp_oe", "pa_oe", "peak_prob", "press_rate"]:
        base = smf.ols(f"{y} ~ C(draft_year) + is_tackle + combine_weight + arm_length + ngs_athleticism_score", data=m).fit()
        full = smf.ols(f"{y} ~ C(draft_year) + is_tackle + combine_weight + arm_length + ngs_athleticism_score + RBI_cz", data=m).fit()
        print(f"  {y:12s}: Base R2={base.rsquared:.3f} -> Full R2={full.rsquared:.3f} | RBI_cz coef={full.params['RBI_cz']:+.5f}, t={full.tvalues['RBI_cz']:+.2f}, p={full.pvalues['RBI_cz']:.5f}")
    
    print("  By draft_year (ppp_oe / pa_oe):")
    for dy, sub in m.groupby("draft_year"):
        r1, p1 = stats.pearsonr(sub["RBI_cz"], sub["ppp_oe"])
        r2, p2 = stats.pearsonr(sub["RBI_cz"], sub["pa_oe"])
        print(f"    {dy} (n={len(sub):2d}): ppp_oe r={r1:+.3f} (p={p1:.3f}) | pa_oe r={r2:+.3f} (p={p2:.3f})")

    # Leave-one-draft-year-out CV
    oof_b, oof_f, yt = [], [], []
    for dy in sorted(m["draft_year"].unique()):
        tr, te = m[m["draft_year"] != dy], m[m["draft_year"] == dy]
        mb = smf.ols("ppp_oe ~ is_tackle + combine_weight + arm_length + ngs_athleticism_score", data=tr).fit()
        mf = smf.ols("ppp_oe ~ is_tackle + combine_weight + arm_length + ngs_athleticism_score + RBI_cz", data=tr).fit()
        oof_b.extend(mb.predict(te))
        oof_f.extend(mf.predict(te))
        yt.extend(te["ppp_oe"])
    rb, pb = stats.pearsonr(yt, oof_b)
    rf, pf = stats.pearsonr(yt, oof_f)
    print(f"  LOYO-CV ppp_oe: Base r={rb:+.3f} (p={pb:.4f}) -> Full (+RBI_cz) r={rf:+.3f} (p={pf:.4f})")
