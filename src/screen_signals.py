import pandas as pd
import numpy as np
from pathlib import Path
from scipy import stats

BASE = Path(r"E:\NFL-Big-Data-Bowl-2027\data\nfl-big-data-bowl-2027")
cr = pd.read_csv(BASE / "combine_results.csv")
pl = pd.read_csv(BASE / "players.csv")
pp = pd.read_csv(BASE / "player_play.csv", low_memory=False)
ct = pd.read_csv(BASE / "combine_tracking.csv")
ct_p = ct[ct["entity_type"] == "PLAYER"].copy()

def compute_kinematics(df):
    df = df.sort_values(["nfl_id", "event_id", "time"]).copy()
    # Angular change in direction (deg/s)
    rad = np.deg2rad(df["dir"].values)
    df["vx"] = df["s"] * np.sin(rad)
    df["vy"] = df["s"] * np.cos(rad)
    
    # Finite differences per event
    g = df.groupby(["nfl_id", "event_id"])
    dvx = g["vx"].diff() * 10.0
    dvy = g["vy"].diff() * 10.0
    ds = g["s"].diff() * 10.0
    df["a_signed"] = ds
    df["a_vec"] = np.sqrt(dvx**2 + dvy**2)
    
    # Curvature / turning rate: |d(dir)/dt| wrapped to [-180, 180]
    ddir = g["dir"].diff()
    ddir = ((ddir + 180) % 360) - 180
    df["turn_rate"] = ddir.abs() * 10.0  # deg/sec
    
    # Centripetal / lateral acceleration: s * turn_rate(rad/s)
    df["a_lat"] = df["s"] * np.deg2rad(df["turn_rate"])
    
    agg = g.agg(
        max_s=("s", "max"),
        p90_s=("s", lambda x: np.percentile(x, 90)),
        max_a=("a", "max"),
        min_a_signed=("a_signed", "min"),   # peak deceleration
        max_a_signed=("a_signed", "max"),   # peak forward accel
        max_a_lat=("a_lat", "max"),         # peak lateral/centripetal accel
        mean_a_lat_hi=("a_lat", lambda x: np.mean(x[x > np.percentile(x, 80)]) if len(x) > 5 else np.nan),
        max_turn_rate=("turn_rate", "max"),
        total_dis=("dis", "sum"),
        dur=("x", lambda x: len(x) / 10.0),
    ).reset_index()
    return agg.groupby("nfl_id").mean(numeric_only=True).reset_index()

print("team_coverage_man_zone:", pp["team_coverage_man_zone"].value_counts(dropna=False).to_dict())
print("pressure_allowed dtype & values:", pp["pressure_allowed"].dtype, pp["pressure_allowed"].value_counts(dropna=False).head(5).to_dict())

# 1. WR screening
wr_pp = pp[pp["route_ran"].notna()].copy()
man_mask = wr_pp["team_coverage_man_zone"].astype(str).str.upper().str.contains("MAN")
wr_agg = wr_pp.groupby("nfl_id").agg(
    n_routes=("route_ran", "size"),
    sep_mean=("separation_at_pass_forward", "mean"),
    sep_man=("separation_at_pass_forward", lambda x: x[man_mask.loc[x.index]].mean()),
    sep_break=("separation_at_pass_forward", lambda x: x[wr_pp.loc[x.index, "route_ran"].isin(["IN", "OUT", "HITCH", "SLANT", "CROSS"])].mean()),
    yac_oe=("yards_after_catch", lambda x: (x - wr_pp.loc[x.index, "expected_yards_after_catch"]).mean()),
    tgt_rate=("target", "mean"),
).reset_index()
wr_agg = wr_agg[wr_agg["n_routes"] >= 50].merge(cr, on="nfl_id")

for dn in ["DAGGER_ROUTE_LEFT", "CURL_ROUTE_RIGHT", "SLANT_ROUTE_LEFT"]:
    sub = ct_p[(ct_p["drill_type"] == "SKILL_DRILLS_WR") & (ct_p["drill_name"] == dn)]
    kin = compute_kinematics(sub)
    m = wr_agg.merge(kin, on="nfl_id")
    print(f"\n=== WR {dn} (n={len(m)}) ===")
    for target_col in ["sep_mean", "sep_man", "sep_break", "tgt_rate"]:
        corrs = {}
        for feat in ["forty", "ten_yd_split", "ngs_athleticism_score", "max_s", "min_a_signed", "max_a_signed", "max_a_lat", "mean_a_lat_hi", "dur"]:
            valid = m[[target_col, feat]].dropna()
            if len(valid) > 20:
                r, p = stats.pearsonr(valid[target_col], valid[feat])
                if abs(r) > 0.15 or feat in ["forty", "ngs_athleticism_score"]:
                    corrs[feat] = f"{r:+.3f} (p={p:.3f})"
        print(f"  {target_col}: {corrs}")

# 2. OL screening
ol_pp = pp[pp["pass_rushers_encountered"].notna()].copy()
ol_pp["pressure_allowed_num"] = pd.to_numeric(ol_pp["pressure_allowed"], errors="coerce")
ol_pp["quick_pressure_num"] = pd.to_numeric(ol_pp["quick_pressure"], errors="coerce")
ol_pp["peak_prob_num"] = pd.to_numeric(ol_pp["peak_pressure_probability_allowed"], errors="coerce")
ol_agg = ol_pp.groupby("nfl_id").agg(
    n_snaps=("pressure_allowed_num", "size"),
    press_rate=("pressure_allowed_num", "mean"),
    peak_prob=("peak_prob_num", "mean"),
    quick_press=("quick_pressure_num", "mean"),
).reset_index()
ol_agg = ol_agg[ol_agg["n_snaps"] >= 50].merge(cr, on="nfl_id")

for dn in ["PASS_RUSH_DROP", "FIVE_YARD_WAVE_DRILL_SLIDE_AND_SHUFFLE"]:
    sub = ct_p[(ct_p["drill_type"] == "SKILL_DRILLS_OL") & (ct_p["drill_name"] == dn)]
    kin = compute_kinematics(sub)
    m = ol_agg.merge(kin, on="nfl_id")
    print(f"\n=== OL {dn} (n={len(m)}) ===")
    for target_col in ["press_rate", "peak_prob", "quick_press"]:
        corrs = {}
        for feat in ["forty", "ten_yd_split", "ngs_athleticism_score", "max_s", "min_a_signed", "max_a_signed", "max_a_lat", "dur"]:
            valid = m[[target_col, feat]].dropna()
            if len(valid) > 20:
                r, p = stats.pearsonr(valid[target_col], valid[feat])
                if abs(r) > 0.15 or feat in ["forty", "ngs_athleticism_score"]:
                    corrs[feat] = f"{r:+.3f} (p={p:.3f})"
        print(f"  {target_col}: {corrs}")

# 3. DL screening
dl_pp = pp[pp["player_get_off"].notna()].copy()
dl_agg = dl_pp.groupby("nfl_id").agg(
    n_snaps=("player_get_off", "size"),
    get_off=("player_get_off", "mean"),
    press_rate=("time_to_pressure", lambda x: x.notna().mean()),
    hurry_rate=("time_to_qb_hurry", lambda x: x.notna().mean()),
).reset_index()
dl_agg = dl_agg[dl_agg["n_snaps"] >= 50].merge(cr, on="nfl_id")

for dn in ["PASS_RUSH_DRILL", "RUN_THE_HOOP_DRILL"]:
    sub = ct_p[(ct_p["drill_type"] == "SKILL_DRILLS_DL") & (ct_p["drill_name"] == dn)]
    kin = compute_kinematics(sub)
    m = dl_agg.merge(kin, on="nfl_id")
    print(f"\n=== DL {dn} (n={len(m)}) ===")
    for target_col in ["get_off", "press_rate", "hurry_rate"]:
        corrs = {}
        for feat in ["forty", "ten_yd_split", "ngs_athleticism_score", "max_s", "min_a_signed", "max_a_signed", "max_a_lat", "dur"]:
            valid = m[[target_col, feat]].dropna()
            if len(valid) > 20:
                r, p = stats.pearsonr(valid[target_col], valid[feat])
                if abs(r) > 0.15 or feat in ["forty", "ngs_athleticism_score"]:
                    corrs[feat] = f"{r:+.3f} (p={p:.3f})"
        print(f"  {target_col}: {corrs}")
