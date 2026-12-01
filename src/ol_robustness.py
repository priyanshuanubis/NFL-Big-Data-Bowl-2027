import pandas as pd
import numpy as np
from pathlib import Path
from scipy import stats
import statsmodels.formula.api as smf
from sklearn.model_selection import KFold

import sys
sys.path.append(r"E:\NFL-Big-Data-Bowl-2027\src")
from ol_deep_analysis import ol_pp, meta, wave_df, rbi_cols

# Within-cohort z-score for RBI
w = wave_df.merge(meta[["nfl_id", "draft_year"]], on="nfl_id").dropna(subset=rbi_cols).copy()
for c in rbi_cols:
    w[f"cz_{c}"] = w.groupby("draft_year")[c].transform(lambda s: (s - s.mean()) / s.std())
w["RBI_cohort"] = (w["cz_wave_trough_avec"] + w["cz_wave_braking"] + w["cz_wave_mean_reaccel"] - w["cz_wave_trough_dwell"]) / 4.0
w["RBI_cz"] = w.groupby("draft_year")["RBI_cohort"].transform(lambda s: (s - s.mean()) / s.std())

ol_all = ol_pp.groupby("nfl_id").agg(
    n_snaps=("pa", "size"),
    press_rate=("pa", "mean"),
    peak_prob=("ppp", "mean"),
    pa_oe=("pa_oe", "mean"),
    ppp_oe=("ppp_oe", "mean"),
    sack_rate=("sack_num", "mean"),
).reset_index()

df = ol_all[ol_all["n_snaps"] >= 50].merge(meta, on="nfl_id").merge(w, on=["nfl_id", "draft_year"])
df["is_tackle"] = (df["nfl_position"] == "T").astype(int)

# 1. Snap-level clustered regression (56,694 snaps!)
snaps = ol_pp.merge(df[["nfl_id", "draft_year", "is_tackle", "combine_weight", "arm_length", "ngs_athleticism_score", "RBI_cz"]], on="nfl_id", how="inner")
print(f"Snap-level dataset: {len(snaps)} snaps across {snaps['nfl_id'].nunique()} OL")

for y in ["ppp", "pa"]:
    mod_base = smf.ols(
        f"{y} ~ dropback_duration + pass_rushers_encountered + C(lined_up_position) + C(season) + C(draft_year) + is_tackle + combine_weight + arm_length + ngs_athleticism_score",
        data=snaps,
    ).fit(cov_type="cluster", cov_kwds={"groups": snaps["nfl_id"]})
    mod_full = smf.ols(
        f"{y} ~ dropback_duration + pass_rushers_encountered + C(lined_up_position) + C(season) + C(draft_year) + is_tackle + combine_weight + arm_length + ngs_athleticism_score + RBI_cz",
        data=snaps,
    ).fit(cov_type="cluster", cov_kwds={"groups": snaps["nfl_id"]})
    print(f"Clustered Snap-Level {y}: RBI_cz coef={mod_full.params['RBI_cz']:+.5f}, cluster-SE={mod_full.bse['RBI_cz']:.5f}, z={mod_full.tvalues['RBI_cz']:+.2f}, p={mod_full.pvalues['RBI_cz']:.4f}")

# 2. Tackle vs Interior within-cohort
print("\n=== Tackle vs Interior (controlling for draft_year + weight + arm + ngs_ath) ===")
for grp_name, sub in [("Tackles (T)", df[df["is_tackle"] == 1]), ("Interior (G/C)", df[df["is_tackle"] == 0])]:
    m1 = smf.ols("ppp_oe ~ C(draft_year) + combine_weight + arm_length + ngs_athleticism_score + RBI_cz", data=sub).fit()
    m2 = smf.ols("pa_oe ~ C(draft_year) + combine_weight + arm_length + ngs_athleticism_score + RBI_cz", data=sub).fit()
    print(f"  {grp_name:15s} (n={len(sub):2d}): ppp_oe t={m1.tvalues['RBI_cz']:+.2f} (p={m1.pvalues['RBI_cz']:.4f}) | pa_oe t={m2.tvalues['RBI_cz']:+.2f} (p={m2.pvalues['RBI_cz']:.4f})")

# 3. 5-Fold Stratified CV (by draft_year) predicting ppp_oe & pa_oe
kf = KFold(n_splits=5, shuffle=True, random_state=42)
for y in ["ppp_oe", "pa_oe"]:
    oof_b, oof_f = np.zeros(len(df)), np.zeros(len(df))
    for tr_idx, te_idx in kf.split(df):
        tr, te = df.iloc[tr_idx], df.iloc[te_idx]
        mb = smf.ols(f"{y} ~ C(draft_year) + is_tackle + combine_weight + arm_length + ngs_athleticism_score", data=tr).fit()
        mf = smf.ols(f"{y} ~ C(draft_year) + is_tackle + combine_weight + arm_length + ngs_athleticism_score + RBI_cz", data=tr).fit()
        oof_b[te_idx] = mb.predict(te)
        oof_f[te_idx] = mf.predict(te)
    rb, pb = stats.pearsonr(df[y], oof_b)
    rf, pf = stats.pearsonr(df[y], oof_f)
    rmse_b = np.sqrt(np.mean((df[y] - oof_b)**2))
    rmse_f = np.sqrt(np.mean((df[y] - oof_f)**2))
    print(f"5-Fold CV {y:6s}: Base r={rb:+.3f} (p={pb:.4f}, RMSE={rmse_b:.5f}) -> +RBI_cz r={rf:+.3f} (p={pf:.4f}, RMSE={rmse_f:.5f})")

# 4. Within-cohort Quartiles
df["RBI_cq"] = pd.qcut(df["RBI_cz"], 4, labels=["Q1 (Low)", "Q2", "Q3", "Q4 (Elite)"])
print("\n=== Within-Cohort Quartiles ===")
print(df.groupby("RBI_cq", observed=False)[["press_rate", "peak_prob", "pa_oe", "ppp_oe", "ngs_athleticism_score"]].mean().round(4))

# 5. Top/Bottom 10 by RBI_cz (cohort-normalized!)
cols_show = ["display_name", "nfl_position", "draft_year", "draft_round", "draft_overall_pick", "ngs_athleticism_score", "RBI_cz", "n_snaps", "press_rate", "pa_oe", "ppp_oe"]
print("\nTOP 12 RBI_cz (Cohort-Normalized):")
print(df.sort_values("RBI_cz", ascending=False)[cols_show].head(12).round(3).to_string(index=False))
print("\nBOTTOM 12 RBI_cz (Cohort-Normalized):")
print(df.sort_values("RBI_cz", ascending=True)[cols_show].head(12).round(3).to_string(index=False))
