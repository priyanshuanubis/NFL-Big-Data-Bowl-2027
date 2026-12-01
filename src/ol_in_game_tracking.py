import pandas as pd
import numpy as np
from pathlib import Path
from scipy import stats
import statsmodels.formula.api as smf

BASE = Path(r"E:\NFL-Big-Data-Bowl-2027\data\nfl-big-data-bowl-2027")

import sys
sys.path.append(r"E:\NFL-Big-Data-Bowl-2027\src")
from ol_robustness import df, ol_pp

ol_ids = set(df["nfl_id"].unique())
valid_plays = set(zip(ol_pp["game_id"], ol_pp["play_id"]))

# Process game_tracking_2024.csv first as a fast proof-of-concept (or all 3 years)
# To keep it fast (<30s), we filter by nfl_id in ol_ids and compute per-(nfl_id, game_id, play_id) 2D accel in pass pro
records = []
for yr in [2023, 2024, 2025]:
    fpath = BASE / f"game_tracking_{yr}.csv"
    print(f"Streaming {fpath.name}...")
    chunks = pd.read_csv(
        fpath,
        usecols=["game_id", "play_id", "nfl_id", "time", "s", "a", "dir", "event"],
        chunksize=500_000,
    )
    sub_list = []
    for ch in chunks:
        m = ch[ch["nfl_id"].isin(ol_ids)]
        if len(m) > 0:
            sub_list.append(m)
    gt = pd.concat(sub_list, ignore_index=True)
    # Filter to pass-protection plays in ol_pp
    gt = gt.merge(
        ol_pp[["game_id", "play_id", "nfl_id", "pa", "ppp", "dropback_duration"]].drop_duplicates(),
        on=["game_id", "play_id", "nfl_id"],
        how="inner",
    )
    gt = gt.sort_values(["game_id", "play_id", "nfl_id", "time"])
    
    # Keep frames from ball_snap through +2.5s (25 frames)
    snap_idx = gt["event"].eq("ball_snap")
    gt["is_snap"] = snap_idx.astype(int)
    # Use cumulative sum of is_snap within play to keep post-snap frames
    gt["post_snap"] = gt.groupby(["game_id", "play_id", "nfl_id"])["is_snap"].cumsum()
    gt = gt[gt["post_snap"] >= 1].copy()
    gt["frame_after_snap"] = gt.groupby(["game_id", "play_id", "nfl_id"]).cumcount()
    gt = gt[gt["frame_after_snap"] <= 25].copy()
    
    rad = np.deg2rad(gt["dir"].values)
    gt["vx"] = gt["s"] * np.sin(rad)
    gt["vy"] = gt["s"] * np.cos(rad)
    g = gt.groupby(["game_id", "play_id", "nfl_id"])
    gt["a_vec"] = np.sqrt((g["vx"].diff() * 10.0)**2 + (g["vy"].diff() * 10.0)**2)
    
    play_agg = g.agg(
        game_p90_avec=("a_vec", lambda x: np.nanpercentile(x.dropna(), 90) if len(x.dropna()) >= 5 else np.nan),
        game_max_avec=("a_vec", "max"),
        game_mean_s=("s", "mean"),
    ).reset_index()
    records.append(play_agg)

all_gt = pd.concat(records, ignore_index=True)
player_gt = all_gt.groupby("nfl_id").agg(
    n_gt_plays=("game_p90_avec", "count"),
    game_p90_avec=("game_p90_avec", "mean"),
    game_max_avec=("game_max_avec", "mean"),
    game_mean_s=("game_mean_s", "mean"),
).reset_index()

merged = df.merge(player_gt, on="nfl_id", how="inner")
print(f"\nMatched {len(merged)} OL with in-game 10 Hz tracking ({merged['n_gt_plays'].sum()} pass-block plays)")

for col in ["game_p90_avec", "game_max_avec", "game_mean_s"]:
    m = smf.ols(f"{col} ~ C(draft_year) + is_tackle + combine_weight + arm_length + ngs_athleticism_score + RBI_cz", data=merged).fit()
    print(f"  Combine RBI_cz -> {col:14s}: coef={m.params['RBI_cz']:+.4f}, t={m.tvalues['RBI_cz']:+.2f}, p={m.pvalues['RBI_cz']:.4f}")
    m_ppp = smf.ols(f"ppp_oe ~ C(draft_year) + is_tackle + combine_weight + arm_length + {col}", data=merged).fit()
    print(f"  In-game {col:14s} -> ppp_oe: coef={m_ppp.params[col]:+.4f}, t={m_ppp.tvalues[col]:+.2f}, p={m_ppp.pvalues[col]:.4f}")
