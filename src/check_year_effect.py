import pandas as pd
import numpy as np
from pathlib import Path
from scipy import stats
import statsmodels.formula.api as smf

# Reuse ol_deep_analysis logic cleanly
import sys
sys.path.append(r"E:\NFL-Big-Data-Bowl-2027\src")
from ol_deep_analysis import df, rbi_cols

print("=== Mean of RBI components & NFL outcomes by draft_year ===")
print(df.groupby("draft_year")[rbi_cols + ["RBI_z", "ppp_oe", "pa_oe", "press_rate", "peak_prob"]].mean().round(4))

print("\n=== OLS controlling for C(draft_year) + is_tackle + combine_weight + arm_length + ngs_athleticism_score ===")
for y in ["ppp_oe", "pa_oe", "peak_prob", "press_rate"]:
    base = smf.ols(f"{y} ~ C(draft_year) + is_tackle + combine_weight + arm_length + ngs_athleticism_score", data=df).fit()
    full = smf.ols(f"{y} ~ C(draft_year) + is_tackle + combine_weight + arm_length + ngs_athleticism_score + RBI_z", data=df).fit()
    print(f"  {y:12s}: Base R2={base.rsquared:.3f} -> Full R2={full.rsquared:.3f} | RBI_z coef={full.params['RBI_z']:+.5f}, t={full.tvalues['RBI_z']:+.2f}, p={full.pvalues['RBI_z']:.5f}")

print("\n=== Within each draft_year individually ===")
for dy, sub in df.groupby("draft_year"):
    r_ppp, p_ppp = stats.pearsonr(sub["RBI_z"], sub["ppp_oe"])
    r_pa, p_pa = stats.pearsonr(sub["RBI_z"], sub["pa_oe"])
    print(f"  {dy} (n={len(sub):2d}): ppp_oe r={r_ppp:+.3f} (p={p_ppp:.4f}) | pa_oe r={r_pa:+.3f} (p={p_pa:.4f})")

print("\n=== Individual Wave features controlling for C(draft_year) + is_tackle + weight + arm + ngs_ath ===")
for f in ["wave_mean_s", "wave_peak_s", "wave_trough_avec", "wave_braking", "wave_mean_reaccel", "wave_trough_dwell", "finish_peak_s"]:
    m = smf.ols(f"ppp_oe ~ C(draft_year) + is_tackle + combine_weight + arm_length + ngs_athleticism_score + {f}", data=df).fit()
    m2 = smf.ols(f"pa_oe ~ C(draft_year) + is_tackle + combine_weight + arm_length + ngs_athleticism_score + {f}", data=df).fit()
    print(f"  {f:20s}: ppp_oe t={m.tvalues[f]:+.2f} (p={m.pvalues[f]:.4f}) | pa_oe t={m2.tvalues[f]:+.2f} (p={m2.pvalues[f]:.4f})")
