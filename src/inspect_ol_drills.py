import pandas as pd
import numpy as np
from pathlib import Path

BASE = Path(r"E:\NFL-Big-Data-Bowl-2027\data\nfl-big-data-bowl-2027")
ct = pd.read_csv(BASE / "combine_tracking.csv")
ol_ct = ct[(ct["entity_type"] == "PLAYER") & (ct["drill_type"] == "SKILL_DRILLS_OL")].copy()

for dn in ["FIVE_YARD_WAVE_DRILL_SLIDE_AND_SHUFFLE", "PASS_RUSH_DROP"]:
    sub = ol_ct[ol_ct["drill_name"] == dn].sort_values(["nfl_id", "event_id", "time"])
    first_ev = sub["event_id"].iloc[0]
    ev = sub[sub["event_id"] == first_ev].reset_index(drop=True)
    print(f"\n=== {dn} (sample event {first_ev}, nfl_id={ev['nfl_id'].iloc[0]}, frames={len(ev)}) ===")
    print(ev[["x", "y", "s", "a", "dis", "dir"]].iloc[::5].round(2).to_string())
    
    # Summary of start/end coordinates across all events
    ends = sub.groupby("event_id").agg(
        x0=("x", "first"), x1=("x", "last"),
        y0=("y", "first"), y1=("y", "last"),
        xmin=("x", "min"), xmax=("x", "max"),
        ymin=("y", "min"), ymax=("y", "max"),
    )
    print("Coordinate summary across all events:")
    print(ends.mean().round(2).to_dict())
