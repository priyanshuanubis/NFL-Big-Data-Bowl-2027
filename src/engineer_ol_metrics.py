import pandas as pd
import numpy as np
from pathlib import Path
from scipy.signal import find_peaks
import statsmodels.formula.api as smf

BASE = Path(r"E:\NFL-Big-Data-Bowl-2027\data\nfl-big-data-bowl-2027")
cr = pd.read_csv(BASE / "combine_results.csv")
pl = pd.read_csv(BASE / "players.csv")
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
        y = g["y"].values
        a_sensor = g["a"].values
        rad = np.deg2rad(g["dir"].values)
        vx = s * np.sin(rad)
        vy = s * np.cos(rad)
        
        # Vector acceleration components (10 Hz -> *10)
        dvx = np.gradient(vx) * 10.0
        dvy = np.gradient(vy) * 10.0
        a_vec = np.sqrt(dvx**2 + dvy**2)
        ds = np.gradient(s) * 10.0  # signed tangential accel
        jerk = np.abs(np.gradient(a_vec) * 10.0)
        
        # Start of drill: first frame where s > 1.0
        start_idx = np.argmax(s > 1.0) if np.any(s > 1.0) else 0
        # End of wave phase: last frame before x drops below 42.0 (finish sprint)
        sprint_mask = (np.arange(len(g)) > start_idx + 20) & (x < 42.0)
        end_wave_idx = np.argmax(sprint_mask) if np.any(sprint_mask) else len(g)
        
        w_s = s[start_idx:end_wave_idx]
        w_a = a_sensor[start_idx:end_wave_idx]
        w_avec = a_vec[start_idx:end_wave_idx]
        w_ds = ds[start_idx:end_wave_idx]
        w_jerk = jerk[start_idx:end_wave_idx]
        
        if len(w_s) < 20:
            continue
            
        # Find speed troughs (plants/direction changes) in wave phase
        troughs, _ = find_peaks(-w_s, distance=12, prominence=0.8)
        
        reaccels = []
        decels = []
        dwells = []
        trough_avec = []
        for t in troughs:
            pre = w_ds[max(0, t-6):t+1]
            post = w_ds[t:min(len(w_ds), t+8)]
            if len(pre) > 0:
                decels.append(np.min(pre))
            if len(post) > 0:
                reaccels.append(np.max(post))
            # Dwell: frames around trough with s < 1.8 yd/s
            lo = max(0, t - 5)
            hi = min(len(w_s), t + 6)
            dwells.append(np.sum(w_s[lo:hi] < 1.8) * 0.1)
            trough_avec.append(np.max(w_avec[max(0, t-3):min(len(w_avec), t+4)]))
            
        finish_s = s[end_wave_idx:] if end_wave_idx < len(s) - 3 else np.array([np.nan])
        
        rows.append({
            "nfl_id": nfl_id,
            "event_id": ev_id,
            "n_troughs": len(troughs),
            "wave_dur": len(w_s) * 0.1,
            "wave_mean_s": np.mean(w_s),
            "wave_peak_s": np.max(w_s),
            "wave_p90_avec": np.percentile(w_avec, 90),
            "wave_max_avec": np.max(w_avec),
            "wave_max_reaccel": np.max(w_ds),
            "wave_mean_reaccel": np.mean(reaccels) if reaccels else np.nan,
            "wave_mean_decel": np.mean(decels) if decels else np.nan,
            "wave_trough_dwell": np.mean(dwells) if dwells else np.nan,
            "wave_trough_avec": np.mean(trough_avec) if trough_avec else np.nan,
            "wave_mean_jerk": np.mean(w_jerk),
            "finish_peak_s": np.nanmax(finish_s),
        })
    return pd.DataFrame(rows).groupby("nfl_id").mean(numeric_only=True).reset_index()

def extract_drop_features(df_drop):
    rows = []
    for (nfl_id, ev_id), g in df_drop.sort_values("time").groupby(["nfl_id", "event_id"]):
        g = g.reset_index(drop=True)
        s = g["s"].values
        x = g["x"].values
        dis = g["dis"].values
        start_idx = np.argmax(s > 1.0) if np.any(s > 1.0) else 0
        d_s = s[start_idx:]
        d_x = x[start_idx:]
        if len(d_s) < 10:
            continue
        ds = np.gradient(d_s) * 10.0
        # First 1.0s (10 frames) depth & speed
        depth_1s = d_x[0] - d_x[min(10, len(d_x)-1)]
        s_1s = d_s[min(10, len(d_s)-1)]
        rows.append({
            "nfl_id": nfl_id,
            "drop_peak_s": np.max(d_s),
            "drop_peak_accel": np.max(ds),
            "drop_1s_depth": depth_1s,
            "drop_1s_speed": s_1s,
        })
    return pd.DataFrame(rows).groupby("nfl_id").mean(numeric_only=True).reset_index()

wave_df = extract_wave_features(ol_ct[ol_ct["drill_name"] == "FIVE_YARD_WAVE_DRILL_SLIDE_AND_SHUFFLE"])
drop_df = extract_drop_features(ol_ct[ol_ct["drill_name"] == "PASS_RUSH_DROP"])

# Build snap-adjusted OL NFL outcomes
ol_pp = pp[pp["pass_rushers_encountered"].notna()].copy()
ol_pp = ol_pp.merge(games[["game_id", "season"]], on="game_id", how="left")
ol_pp["pa"] = pd.to_numeric(ol_pp["pressure_allowed"], errors="coerce").astype(float)
ol_pp["ppp"] = pd.to_numeric(ol_pp["peak_pressure_probability_allowed"], errors="coerce").astype(float)
ol_pp["qp"] = pd.to_numeric(ol_pp["quick_pressure"], errors="coerce").astype(float)
ol_pp = ol_pp.dropna(subset=["pa", "ppp", "dropback_duration", "pass_rushers_encountered", "lined_up_position"])

# Snap-level expected pressure & expected peak prob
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
    quick_press=("qp", "mean"),
).reset_index()

meta = cr.merge(pl[["nfl_id", "nfl_position", "draft_overall_pick"]], on="nfl_id")
ol_m = ol_agg[ol_agg["n_snaps"] >= 50].merge(meta, on="nfl_id").merge(wave_df, on="nfl_id").merge(drop_df, on="nfl_id")
ol_m["is_tackle"] = (ol_m["nfl_position"] == "T").astype(int)

print(f"OL sample size (n_snaps >= 50): {len(ol_m)} players, {ol_m['n_snaps'].sum()} total snaps")
print("\n=== Single-feature regressions controlling for is_tackle + combine_weight + ngs_athleticism_score ===")
feats = [
    "forty", "ten_yd_split", "short_shuttle", "three_cone", "arm_length", "draft_overall_pick",
    "wave_mean_s", "wave_peak_s", "wave_p90_avec", "wave_max_avec",
    "wave_max_reaccel", "wave_mean_reaccel", "wave_mean_decel",
    "wave_trough_dwell", "wave_trough_avec", "wave_mean_jerk", "finish_peak_s",
    "drop_peak_s", "drop_peak_accel", "drop_1s_depth", "drop_1s_speed"
]
for target in ["ppp_oe", "pa_oe", "peak_prob", "press_rate"]:
    print(f"\n--- Target: {target} ---")
    for f in feats:
        sub = ol_m[[target, "is_tackle", "combine_weight", "ngs_athleticism_score", f]].dropna()
        if len(sub) < 30:
            continue
        m = smf.ols(f"{target} ~ is_tackle + combine_weight + ngs_athleticism_score + {f}", data=sub).fit()
        p = m.pvalues[f]
        if p < 0.15 or f in ["forty", "short_shuttle", "three_cone", "draft_overall_pick"]:
            print(f"  {f:20s} (n={len(sub):3d}): coef={m.params[f]:+.5f}, t={m.tvalues[f]:+.2f}, p={p:.4f}, R2={m.rsquared:.3f}")
