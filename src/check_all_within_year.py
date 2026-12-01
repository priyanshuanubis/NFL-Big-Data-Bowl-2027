import pandas as pd
import numpy as np
from pathlib import Path
import statsmodels.formula.api as smf

BASE = Path(r"E:\NFL-Big-Data-Bowl-2027\data\nfl-big-data-bowl-2027")
cr = pd.read_csv(BASE / "combine_results.csv")
pl = pd.read_csv(BASE / "players.csv")
pp = pd.read_csv(BASE / "player_play.csv", low_memory=False)
ct = pd.read_csv(BASE / "combine_tracking.csv")
ct_p = ct[ct["entity_type"] == "PLAYER"].copy()
meta = cr.merge(pl[["nfl_id", "nfl_position"]], on="nfl_id")

def quick_kin(df):
    df = df.sort_values(["nfl_id", "event_id", "time"]).copy()
    rad = np.deg2rad(df["dir"].values)
    df["vx"] = df["s"] * np.sin(rad)
    df["vy"] = df["s"] * np.cos(rad)
    g = df.groupby(["nfl_id", "event_id"])
    df["a_signed"] = g["s"].diff() * 10.0
    df["a_vec"] = np.sqrt((g["vx"].diff()*10)**2 + (g["vy"].diff()*10)**2)
    ddir = ((g["dir"].diff() + 180) % 360) - 180
    df["a_lat"] = df["s"] * np.deg2rad(ddir.abs() * 10.0)
    agg = g.agg(
        max_s=("s", "max"),
        mean_s=("s", "mean"),
        max_avec=("a_vec", "max"),
        p90_avec=("a_vec", lambda x: np.nanpercentile(x, 90)),
        min_as=("a_signed", "min"),
        max_as=("a_signed", "max"),
        max_alat=("a_lat", "max"),
        dur=("x", lambda x: len(x) / 10.0),
    ).reset_index()
    return agg.groupby("nfl_id").mean(numeric_only=True).reset_index()

# 1. WR
wr_pp = pp[pp["route_ran"].notna()].copy()
wr_pp["yac_oe"] = wr_pp["yards_after_catch"] - wr_pp["expected_yards_after_catch"]
wr_agg = wr_pp.groupby("nfl_id").agg(
    n=("route_ran", "size"),
    sep=("separation_at_pass_forward", "mean"),
    tgt=("target", "mean"),
    yac_oe=("yac_oe", "mean"),
).reset_index()
wr_agg = wr_agg[wr_agg["n"] >= 50].merge(meta, on="nfl_id")
for dn in ["DAGGER_ROUTE_LEFT", "CURL_ROUTE_RIGHT", "SLANT_ROUTE_LEFT"]:
    kin = quick_kin(ct_p[(ct_p["drill_type"] == "SKILL_DRILLS_WR") & (ct_p["drill_name"] == dn)])
    m = wr_agg.merge(kin, on="nfl_id")
    print(f"\n=== WR {dn} (n={len(m)}) [controlling for draft_year + weight + ngs_ath] ===")
    for y in ["sep", "tgt", "yac_oe"]:
        for f in ["max_s", "mean_s", "max_avec", "p90_avec", "min_as", "max_as", "max_alat", "dur"]:
            mod = smf.ols(f"{y} ~ C(draft_year) + combine_weight + ngs_athleticism_score + {f}", data=m).fit()
            if mod.pvalues[f] < 0.05:
                print(f"  {y:7s} ~ {f:10s}: t={mod.tvalues[f]:+.2f}, p={mod.pvalues[f]:.4f}")

# 2. DL
dl_pp = pp[pp["player_get_off"].notna()].copy()
dl_agg = dl_pp.groupby("nfl_id").agg(
    n=("player_get_off", "size"),
    get_off=("player_get_off", "mean"),
    press=("time_to_pressure", lambda x: x.notna().mean()),
).reset_index()
dl_agg = dl_agg[dl_agg["n"] >= 50].merge(meta, on="nfl_id")
dl_agg["is_edge"] = dl_agg["nfl_position"].isin(["DE", "OLB"]).astype(int)
for dn in ["PASS_RUSH_DRILL", "RUN_THE_HOOP_DRILL"]:
    kin = quick_kin(ct_p[(ct_p["drill_type"] == "SKILL_DRILLS_DL") & (ct_p["drill_name"] == dn)])
    m = dl_agg.merge(kin, on="nfl_id")
    print(f"\n=== DL {dn} (n={len(m)}) [controlling for draft_year + is_edge + weight + ngs_ath] ===")
    for y in ["get_off", "press"]:
        for f in ["max_s", "mean_s", "max_avec", "p90_avec", "min_as", "max_as", "max_alat", "dur"]:
            mod = smf.ols(f"{y} ~ C(draft_year) + is_edge + combine_weight + ngs_athleticism_score + {f}", data=m).fit()
            if mod.pvalues[f] < 0.05:
                print(f"  {y:7s} ~ {f:10s}: t={mod.tvalues[f]:+.2f}, p={mod.pvalues[f]:.4f}")
