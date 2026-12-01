import pandas as pd
import numpy as np
from pathlib import Path
from scipy import stats
from scipy.signal import find_peaks
import statsmodels.formula.api as smf
from sklearn.model_selection import KFold
from sklearn.linear_model import RidgeCV

BASE = Path(r"E:\NFL-Big-Data-Bowl-2027\data\nfl-big-data-bowl-2027")
cr = pd.read_csv(BASE / "combine_results.csv")
pl = pd.read_csv(BASE / "players.csv")
cs = pd.read_csv(BASE / "player_career_successes.csv")
pp = pd.read_csv(BASE / "player_play.csv", low_memory=False)
games = pd.read_csv(BASE / "games.csv")
ct = pd.read_csv(BASE / "combine_tracking.csv")

ol_ct = ct[(ct["entity_type"] == "PLAYER") & (ct["drill_type"] == "SKILL_DRILLS_OL")].copy()

def extract_wave_features(df_wave):
    rows = []
    for (nfl_id, ev_id), g in df_wave.sort_values("time").groupby(["nfl_id", "event_id"]):
        g = g.reset_index(drop=True)
        s = g["s"].values
        x = g["x"].values
        rad = np.deg2rad(g["dir"].values)
        vx = s * np.sin(rad)
        vy = s * np.cos(rad)
        dvx = np.gradient(vx) * 10.0
        dvy = np.gradient(vy) * 10.0
        a_vec = np.sqrt(dvx**2 + dvy**2)
        ds = np.gradient(s) * 10.0

        start_idx = np.argmax(s > 1.0) if np.any(s > 1.0) else 0
        sprint_mask = (np.arange(len(g)) > start_idx + 20) & (x < 42.0)
        end_wave_idx = np.argmax(sprint_mask) if np.any(sprint_mask) else len(g)

        w_s = s[start_idx:end_wave_idx]
        w_avec = a_vec[start_idx:end_wave_idx]
        w_ds = ds[start_idx:end_wave_idx]
        if len(w_s) < 20:
            continue

        troughs, _ = find_peaks(-w_s, distance=12, prominence=0.8)
        reaccels, decels, dwells, trough_avec = [], [], [], []
        for t in troughs:
            pre = w_ds[max(0, t - 6):t + 1]
            post = w_ds[t:min(len(w_ds), t + 8)]
            if len(pre) > 0:
                decels.append(np.min(pre))
            if len(post) > 0:
                reaccels.append(np.max(post))
            lo, hi = max(0, t - 5), min(len(w_s), t + 6)
            dwells.append(np.sum(w_s[lo:hi] < 1.8) * 0.1)
            trough_avec.append(np.max(w_avec[max(0, t - 3):min(len(w_avec), t + 4)]))

        finish_s = s[end_wave_idx:] if end_wave_idx < len(s) - 3 else np.array([np.nan])
        rows.append({
            "nfl_id": nfl_id,
            "n_troughs": len(troughs),
            "wave_dur": len(w_s) * 0.1,
            "wave_mean_s": np.mean(w_s),
            "wave_peak_s": np.max(w_s),
            "wave_p90_avec": np.percentile(w_avec, 90),
            "wave_max_avec": np.max(w_avec),
            "wave_mean_reaccel": np.mean(reaccels) if reaccels else np.nan,
            "wave_braking": -np.mean(decels) if decels else np.nan,  # positive = stronger braking
            "wave_trough_dwell": np.mean(dwells) if dwells else np.nan,
            "wave_trough_avec": np.mean(trough_avec) if trough_avec else np.nan,
            "finish_peak_s": np.nanmax(finish_s),
        })
    return pd.DataFrame(rows).groupby("nfl_id").mean(numeric_only=True).reset_index()

wave_df = extract_wave_features(ol_ct[ol_ct["drill_name"] == "FIVE_YARD_WAVE_DRILL_SLIDE_AND_SHUFFLE"])

# Snap-level NFL pass protection
ol_pp = pp[pp["pass_rushers_encountered"].notna()].copy()
ol_pp = ol_pp.merge(games[["game_id", "season"]], on="game_id", how="left")
ol_pp["pa"] = pd.to_numeric(ol_pp["pressure_allowed"], errors="coerce").astype(float)
ol_pp["ppp"] = pd.to_numeric(ol_pp["peak_pressure_probability_allowed"], errors="coerce").astype(float)
ol_pp["sack_num"] = pd.to_numeric(ol_pp["sack_allowed"], errors="coerce").astype(float)
ol_pp["qp"] = pd.to_numeric(ol_pp["quick_pressure"], errors="coerce").astype(float)
ol_pp = ol_pp.dropna(subset=["pa", "ppp", "dropback_duration", "pass_rushers_encountered", "lined_up_position"])

exp_pa = smf.ols("pa ~ dropback_duration + pass_rushers_encountered + C(lined_up_position) + C(season)", data=ol_pp).fit()
exp_ppp = smf.ols("ppp ~ dropback_duration + pass_rushers_encountered + C(lined_up_position) + C(season)", data=ol_pp).fit()
ol_pp["pa_oe"] = ol_pp["pa"] - exp_pa.fittedvalues
ol_pp["ppp_oe"] = ol_pp["ppp"] - exp_ppp.fittedvalues

ol_agg = ol_pp.groupby("nfl_id").agg(
    n_snaps=("pa", "size"),
    press_rate=("pa", "mean"),
    peak_prob=("ppp", "mean"),
    pa_oe=("pa_oe", "mean"),
    ppp_oe=("ppp_oe", "mean"),
    sack_rate=("sack_num", "mean"),
    quick_press=("qp", "mean"),
).reset_index()

meta = cr.merge(pl[["nfl_id", "display_name", "nfl_position", "draft_round", "draft_overall_pick"]], on="nfl_id")
meta = meta.merge(cs[["nfl_id", "career_offensive_snaps", "career_games_started"]], on="nfl_id")
df = ol_agg[ol_agg["n_snaps"] >= 50].merge(meta, on="nfl_id").merge(wave_df, on="nfl_id")
df["is_tackle"] = (df["nfl_position"] == "T").astype(int)

# Construct Redirect Burst Index (RBI): equally-weighted z-score of 4 core plant-redirect traits
rbi_cols = ["wave_trough_avec", "wave_braking", "wave_mean_reaccel", "wave_trough_dwell"]
df = df.dropna(subset=rbi_cols).copy()
for c in rbi_cols:
    df[f"z_{c}"] = (df[c] - df[c].mean()) / df[c].std()
df["RBI"] = (df["z_wave_trough_avec"] + df["z_wave_braking"] + df["z_wave_mean_reaccel"] - df["z_wave_trough_dwell"]) / 4.0
df["RBI_z"] = (df["RBI"] - df["RBI"].mean()) / df["RBI"].std()

print(f"Final analytical sample: n={len(df)} OL ({df['is_tackle'].sum()} T, {(1-df['is_tackle']).sum()} IOL), {df['n_snaps'].sum()} snaps")
print("RBI correlations with traditional Combine metrics:")
for c in ["combine_weight", "arm_length", "forty", "short_shuttle", "three_cone", "ngs_athleticism_score", "draft_overall_pick"]:
    sub = df[["RBI_z", c]].dropna()
    r, p = stats.pearsonr(sub["RBI_z"], sub[c])
    print(f"  {c:22s}: r={r:+.3f} (p={p:.4f}, n={len(sub)})")

print("\n=== RBI_z -> NFL Pass Protection (OLS controlling for is_tackle, weight, arm_length, ngs_athleticism_score) ===")
for y in ["ppp_oe", "pa_oe", "peak_prob", "press_rate"]:
    base = smf.ols(f"{y} ~ is_tackle + combine_weight + arm_length + ngs_athleticism_score", data=df).fit()
    full = smf.ols(f"{y} ~ is_tackle + combine_weight + arm_length + ngs_athleticism_score + RBI_z", data=df).fit()
    print(f"  {y:12s}: Base R2={base.rsquared:.3f} -> Full R2={full.rsquared:.3f} | RBI_z coef={full.params['RBI_z']:+.5f}, t={full.tvalues['RBI_z']:+.2f}, p={full.pvalues['RBI_z']:.5f}")

print("\n=== Subgroup check: Tackles vs Interior OL ===")
for grp_name, sub in [("Tackles (T)", df[df["is_tackle"] == 1]), ("Interior (G/C)", df[df["is_tackle"] == 0])]:
    r_ppp, p_ppp = stats.pearsonr(sub["RBI_z"], sub["ppp_oe"])
    r_pa, p_pa = stats.pearsonr(sub["RBI_z"], sub["pa_oe"])
    print(f"  {grp_name:15s} (n={len(sub):2d}): ppp_oe r={r_ppp:+.3f} (p={p_ppp:.4f}) | pa_oe r={r_pa:+.3f} (p={p_pa:.4f})")

print("\n=== Quartile Comparison (Q1 Bottom vs Q4 Top RBI_z) ===")
df["RBI_q"] = pd.qcut(df["RBI_z"], 4, labels=["Q1 (Low)", "Q2", "Q3", "Q4 (Elite)"])
q_tbl = df.groupby("RBI_q", observed=False).agg(
    n=("nfl_id", "size"),
    press_rate=("press_rate", "mean"),
    peak_prob=("peak_prob", "mean"),
    pa_oe=("pa_oe", "mean"),
    ppp_oe=("ppp_oe", "mean"),
    ngs_ath=("ngs_athleticism_score", "mean"),
)
print(q_tbl.round(4))

print("\n=== Leave-One-Draft-Year-Out Cross-Validation (predicting ppp_oe) ===")
oof_base, oof_full, y_true = [], [], []
for dy in sorted(df["draft_year"].unique()):
    tr = df[df["draft_year"] != dy]
    te = df[df["draft_year"] == dy]
    mb = smf.ols("ppp_oe ~ is_tackle + combine_weight + arm_length + ngs_athleticism_score", data=tr).fit()
    mf = smf.ols("ppp_oe ~ is_tackle + combine_weight + arm_length + ngs_athleticism_score + RBI_z", data=tr).fit()
    oof_base.extend(mb.predict(te))
    oof_full.extend(mf.predict(te))
    y_true.extend(te["ppp_oe"])
r_base, p_base = stats.pearsonr(y_true, oof_base)
r_full, p_full = stats.pearsonr(y_true, oof_full)
rmse_base = np.sqrt(np.mean((np.array(y_true) - np.array(oof_base))**2))
rmse_full = np.sqrt(np.mean((np.array(y_true) - np.array(oof_full))**2))
print(f"  Base OOF: r={r_base:+.3f} (p={p_base:.4f}), RMSE={rmse_base:.5f}")
print(f"  Full OOF: r={r_full:+.3f} (p={p_full:.4f}), RMSE={rmse_full:.5f}")

print("\n=== Top 10 & Bottom 10 RBI Players (with draft pick & NFL pa_oe / ppp_oe) ===")
cols_show = ["display_name", "nfl_position", "draft_year", "draft_round", "draft_overall_pick", "ngs_athleticism_score", "RBI_z", "n_snaps", "press_rate", "pa_oe", "ppp_oe"]
print("TOP 10 RBI:")
print(df.sort_values("RBI_z", ascending=False)[cols_show].head(10).round(3).to_string(index=False))
print("\nBOTTOM 10 RBI:")
print(df.sort_values("RBI_z", ascending=True)[cols_show].head(10).round(3).to_string(index=False))
