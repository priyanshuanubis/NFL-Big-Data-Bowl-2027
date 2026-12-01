import pandas as pd
from pathlib import Path

BASE = Path(r"E:\NFL-Big-Data-Bowl-2027\data\nfl-big-data-bowl-2027")

cr = pd.read_csv(BASE / "combine_results.csv")
pl = pd.read_csv(BASE / "players.csv")
cs = pd.read_csv(BASE / "player_career_successes.csv")
games = pd.read_csv(BASE / "games.csv")
pp = pd.read_csv(BASE / "player_play.csv", low_memory=False)
ct = pd.read_csv(BASE / "combine_tracking.csv")

pp = pp.merge(games[["game_id", "season"]], on="game_id", how="left")
pp_sub = pp.merge(cr[["nfl_id", "combine_position", "draft_year"]], on="nfl_id", how="inner")

print("Total player_play rows:", len(pp), "Matched to combine:", len(pp_sub))
print("Matched unique players by combine_position:")
print(pp_sub.groupby("combine_position")["nfl_id"].nunique())

print("\nMatched unique players by combine_position & draft_year:")
print(pp_sub.groupby(["combine_position", "draft_year"])["nfl_id"].nunique())

print("\nPlays & key metrics by combine_position:")
for pos, g in pp_sub.groupby("combine_position"):
    n_pl = g["nfl_id"].nunique()
    print(f"\n=== {pos} (players={n_pl}, plays={len(g)}) ===")
    if pos in ["WR", "TE"]:
        routes = g["route_ran"].notna().sum()
        sep = g["separation_at_pass_forward"].notna().sum()
        tgt = (g["target"] == 1).sum()
        print(f"  routes={routes}, targets={tgt}, sep_nonnull={sep}")
        print("  top routes:", g["route_ran"].value_counts().head(10).to_dict())
    elif pos == "OL":
        pr = g["pass_rushers_encountered"].notna().sum()
        pa = g["pressure_allowed"].notna().sum()
        ppp = g["peak_pressure_probability_allowed"].notna().sum()
        print(f"  pass_rushers_enc={pr}, pressure_allowed={pa}, peak_prob={ppp}")
    elif pos == "DL":
        go = g["player_get_off"].notna().sum()
        ttp = g["time_to_pressure"].notna().sum()
        tth = g["time_to_qb_hurry"].notna().sum()
        print(f"  get_off={go}, time_to_pressure={ttp}, time_to_hurry={tth}")
    elif pos == "DB":
        cov = g["coverage_assignment"].notna().sum()
        sep = g["separation_at_pass_forward"].notna().sum()
        print(f"  cov_assign={cov}, sep_nonnull={sep}")
        print("  top cov_assign:", g["coverage_assignment"].value_counts().head(8).to_dict())

print("\n--- Combine Tracking Summary ---")
ct_p = ct[ct["entity_type"] == "PLAYER"]
print("Player tracking rows:", len(ct_p))
print("Nulls in ct_p:", ct_p[["x", "y", "s", "a", "dis", "dir"]].isna().sum().to_dict())
print("Top drills by player count & avg frames per attempt:")
drill_stats = (
    ct_p.groupby(["drill_type", "drill_name"])
    .agg(
        players=("nfl_id", "nunique"),
        events=("event_id", "nunique"),
        rows=("x", "size"),
    )
    .reset_index()
)
drill_stats["rows_per_event"] = (drill_stats["rows"] / drill_stats["events"]).round(1)
print(drill_stats.sort_values("players", ascending=False).head(30).to_string(index=False))
