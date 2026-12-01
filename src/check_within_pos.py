import pandas as pd
import numpy as np
from pathlib import Path
import statsmodels.api as sm
import statsmodels.formula.api as smf

BASE = Path(r"E:\NFL-Big-Data-Bowl-2027\data\nfl-big-data-bowl-2027")
cr = pd.read_csv(BASE / "combine_results.csv")
pl = pd.read_csv(BASE / "players.csv")
pp = pd.read_csv(BASE / "player_play.csv", low_memory=False)
ct = pd.read_csv(BASE / "combine_tracking.csv")
ct_p = ct[ct["entity_type"] == "PLAYER"].copy()

def compute_kinematics(df):
    df = df.sort_values(["nfl_id", "event_id", "time"]).copy()
    rad = np.deg2rad(df["dir"].values)
    df["vx"] = df["s"] * np.sin(rad)
    df["vy"] = df["s"] * np.cos(rad)
    g = df.groupby(["nfl_id", "event_id"])
    df["a_signed"] = g["s"].diff() * 10.0
    ddir = g["dir"].diff()
    ddir = ((ddir + 180) % 360) - 180
    df["turn_rate"] = ddir.abs() * 10.0
    df["a_lat"] = df["s"] * np.deg2rad(df["turn_rate"])
    agg = g.agg(
        max_s=("s", "max"),
        mean_s=("s", "mean"),
        max_a=("a", "max"),
        min_a_signed=("a_signed", "min"),
        max_a_signed=("a_signed", "max"),
        max_a_lat=("a_lat", "max"),
        p90_a_lat=("a_lat", lambda x: np.nanpercentile(x, 90)),
        dur=("x", lambda x: len(x) / 10.0),
    ).reset_index()
    return agg.groupby("nfl_id").mean(numeric_only=True).reset_index()

meta = cr.merge(pl[["nfl_id", "nfl_position", "draft_overall_pick"]], on=["nfl_id"])

# 1. OL within-position (T vs IOL)
ol_pp = pp[pp["pass_rushers_encountered"].notna()].copy()
ol_pp["pa"] = pd.to_numeric(ol_pp["pressure_allowed"], errors="coerce")
ol_pp["ppp"] = pd.to_numeric(ol_pp["peak_pressure_probability_allowed"], errors="coerce")
ol_agg = ol_pp.groupby("nfl_id").agg(n=("pa", "size"), press_rate=("pa", "mean"), peak_prob=("ppp", "mean")).reset_index()
ol_agg = ol_agg[ol_agg["n"] >= 50].merge(meta, on="nfl_id")
ol_kin = compute_kinematics(ct_p[(ct_p["drill_type"] == "SKILL_DRILLS_OL") & (ct_p["drill_name"] == "FIVE_YARD_WAVE_DRILL_SLIDE_AND_SHUFFLE")])
ol_m = ol_agg.merge(ol_kin, on="nfl_id")
ol_m["is_tackle"] = (ol_m["nfl_position"] == "T").astype(int)

print("=== OL FIVE_YARD_WAVE (n=%d) ===" % len(ol_m))
for y in ["press_rate", "peak_prob"]:
    base_mod = smf.ols(f"{y} ~ is_tackle + combine_weight + ngs_athleticism_score", data=ol_m).fit()
    full_mod = smf.ols(f"{y} ~ is_tackle + combine_weight + ngs_athleticism_score + max_s + max_a_signed + min_a_signed + max_a_lat", data=ol_m).fit()
    print(f"  {y}: Base R2={base_mod.rsquared:.3f}, Full R2={full_mod.rsquared:.3f}, F-test p={full_mod.compare_f_test(base_mod)[1]:.4f}")
    for feat in ["max_s", "max_a_signed", "min_a_signed", "max_a_lat"]:
        m1 = smf.ols(f"{y} ~ is_tackle + combine_weight + ngs_athleticism_score + {feat}", data=ol_m).fit()
        print(f"    +{feat}: coef={m1.params[feat]:+.5f}, p={m1.pvalues[feat]:.4f}, R2={m1.rsquared:.3f}")

# 2. DL within-position (EDGE vs IDL)
dl_pp = pp[pp["player_get_off"].notna()].copy()
dl_agg = dl_pp.groupby("nfl_id").agg(
    n=("player_get_off", "size"),
    get_off=("player_get_off", "mean"),
    press_rate=("time_to_pressure", lambda x: x.notna().mean()),
    hurry_rate=("time_to_qb_hurry", lambda x: x.notna().mean()),
).reset_index()
dl_agg = dl_agg[dl_agg["n"] >= 50].merge(meta, on="nfl_id")
dl_kin = compute_kinematics(ct_p[(ct_p["drill_type"] == "SKILL_DRILLS_DL") & (ct_p["drill_name"] == "RUN_THE_HOOP_DRILL")])
dl_m = dl_agg.merge(dl_kin, on="nfl_id")
dl_m["is_edge"] = dl_m["nfl_position"].isin(["DE", "OLB"]).astype(int)

print("\n=== DL RUN_THE_HOOP (n=%d) ===" % len(dl_m))
for y in ["get_off", "press_rate", "hurry_rate"]:
    base_mod = smf.ols(f"{y} ~ is_edge + combine_weight + ngs_athleticism_score", data=dl_m).fit()
    full_mod = smf.ols(f"{y} ~ is_edge + combine_weight + ngs_athleticism_score + max_s + max_a_signed + min_a_signed + max_a_lat + dur", data=dl_m).fit()
    print(f"  {y}: Base R2={base_mod.rsquared:.3f}, Full R2={full_mod.rsquared:.3f}, F-test p={full_mod.compare_f_test(base_mod)[1]:.4f}")
    for feat in ["max_s", "max_a_signed", "min_a_signed", "max_a_lat", "dur"]:
        m1 = smf.ols(f"{y} ~ is_edge + combine_weight + ngs_athleticism_score + {feat}", data=dl_m).fit()
        print(f"    +{feat}: coef={m1.params[feat]:+.5f}, p={m1.pvalues[feat]:.4f}, R2={m1.rsquared:.3f}")

# 3. WR within-position
wr_pp = pp[pp["route_ran"].notna()].copy()
wr_agg = wr_pp.groupby("nfl_id").agg(
    n=("route_ran", "size"),
    sep_mean=("separation_at_pass_forward", "mean"),
    tgt_rate=("target", "mean"),
).reset_index()
wr_agg = wr_agg[wr_agg["n"] >= 50].merge(meta, on="nfl_id")
wr_kin = compute_kinematics(ct_p[(ct_p["drill_type"] == "SKILL_DRILLS_WR") & (ct_p["drill_name"] == "CURL_ROUTE_RIGHT")])
wr_m = wr_agg.merge(wr_kin, on="nfl_id")

print("\n=== WR CURL_ROUTE_RIGHT (n=%d) ===" % len(wr_m))
for y in ["sep_mean", "tgt_rate"]:
    base_mod = smf.ols(f"{y} ~ combine_weight + ngs_athleticism_score", data=wr_m).fit()
    full_mod = smf.ols(f"{y} ~ combine_weight + ngs_athleticism_score + max_s + max_a_signed + min_a_signed + max_a_lat", data=wr_m).fit()
    print(f"  {y}: Base R2={base_mod.rsquared:.3f}, Full R2={full_mod.rsquared:.3f}, F-test p={full_mod.compare_f_test(base_mod)[1]:.4f}")
    for feat in ["max_s", "max_a_signed", "min_a_signed", "max_a_lat"]:
        m1 = smf.ols(f"{y} ~ combine_weight + ngs_athleticism_score + {feat}", data=wr_m).fit()
        print(f"    +{feat}: coef={m1.params[feat]:+.5f}, p={m1.pvalues[feat]:.4f}, R2={m1.rsquared:.3f}")
