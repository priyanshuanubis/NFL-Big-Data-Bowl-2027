import pandas as pd
import numpy as np
from pathlib import Path

BASE = Path(r"E:\NFL-Big-Data-Bowl-2027\data\nfl-big-data-bowl-2027")
cr = pd.read_csv(BASE / "combine_results.csv")
ct = pd.read_csv(BASE / "combine_tracking.csv")

print("=== Missingness in combine_results by position ===")
cols = ["ten_yd_split", "forty", "vertical", "broad_jump", "three_cone", "short_shuttle", "ngs_athleticism_score"]
print(cr.groupby("combine_position")[cols].apply(lambda g: g.isna().mean().round(2)))

print("\n=== Sample trajectory stats for key drills ===")
drills = [
    ("SKILL_DRILLS_WR", "DAGGER_ROUTE_LEFT"),
    ("SKILL_DRILLS_WR", "CURL_ROUTE_RIGHT"),
    ("SKILL_DRILLS_WR", "SLANT_ROUTE_LEFT"),
    ("SKILL_DRILLS_OL", "PASS_RUSH_DROP"),
    ("SKILL_DRILLS_OL", "FIVE_YARD_WAVE_DRILL_SLIDE_AND_SHUFFLE"),
    ("SKILL_DRILLS_DL", "PASS_RUSH_DRILL"),
    ("SKILL_DRILLS_DL", "RUN_THE_HOOP_DRILL"),
]
ct_p = ct[ct["entity_type"] == "PLAYER"].copy()
for dt, dn in drills:
    sub = ct_p[(ct_p["drill_type"] == dt) & (ct_p["drill_name"] == dn)]
    ev_stats = sub.groupby("event_id").agg(
        n_frames=("x", "size"),
        max_s=("s", "max"),
        min_s=("s", "min"),
        max_a=("a", "max"),
        dx=("x", lambda s: s.max() - s.min()),
        dy=("y", lambda s: s.max() - s.min()),
    )
    print(f"\n{dt} / {dn} (events={len(ev_stats)}, players={sub['nfl_id'].nunique()}):")
    print(ev_stats.describe().loc[["mean", "min", "50%", "max"]].round(2))
