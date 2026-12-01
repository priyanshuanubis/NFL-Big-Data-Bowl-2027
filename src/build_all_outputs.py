import pandas as pd
import numpy as np
from pathlib import Path
from scipy import stats
from scipy.signal import find_peaks
import statsmodels.formula.api as smf
from sklearn.model_selection import KFold
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# Styling
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "axes.edgecolor": "#CCCCCC",
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

BASE = Path(r"E:\NFL-Big-Data-Bowl-2027\data\nfl-big-data-bowl-2027")
OUT_FIG = Path(r"E:\NFL-Big-Data-Bowl-2027\figures")
OUT_FIG.mkdir(exist_ok=True)

cr = pd.read_csv(BASE / "combine_results.csv")
pl = pd.read_csv(BASE / "players.csv")
pp = pd.read_csv(BASE / "player_play.csv", low_memory=False)
games = pd.read_csv(BASE / "games.csv")
ct = pd.read_csv(BASE / "combine_tracking.csv")

ol_ct = ct[(ct["entity_type"] == "PLAYER") & (ct["drill_type"] == "SKILL_DRILLS_OL")].copy()
wave_raw = ol_ct[ol_ct["drill_name"] == "FIVE_YARD_WAVE_DRILL_SLIDE_AND_SHUFFLE"].copy()

def extract_wave_event(g):
    g = g.sort_values("time").reset_index(drop=True)
    s = g["s"].values
    x = g["x"].values
    y = g["y"].values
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
    troughs, _ = find_peaks(-w_s, distance=12, prominence=0.8) if len(w_s) >= 20 else ([], {})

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
    g["a_vec"] = a_vec
    g["ds"] = ds
    g["t_rel"] = np.arange(len(g)) * 0.1
    return g, start_idx, end_wave_idx, troughs, {
        "nfl_id": g["nfl_id"].iloc[0],
        "n_troughs": len(troughs),
        "wave_dur": len(w_s) * 0.1,
        "wave_mean_s": np.mean(w_s) if len(w_s) else np.nan,
        "wave_peak_s": np.max(w_s) if len(w_s) else np.nan,
        "wave_p90_avec": np.percentile(w_avec, 90) if len(w_avec) else np.nan,
        "wave_mean_reaccel": np.mean(reaccels) if reaccels else np.nan,
        "wave_braking": -np.mean(decels) if decels else np.nan,
        "wave_trough_dwell": np.mean(dwells) if dwells else np.nan,
        "wave_trough_avec": np.mean(trough_avec) if trough_avec else np.nan,
        "finish_peak_s": np.nanmax(finish_s),
    }

rows = []
for (nfl_id, ev_id), grp in wave_raw.groupby(["nfl_id", "event_id"]):
    _, _, _, _, feat = extract_wave_event(grp)
    rows.append(feat)
wave_df = pd.DataFrame(rows).groupby("nfl_id").mean(numeric_only=True).reset_index()

# Snap-level NFL pass protection
ol_pp = pp[pp["pass_rushers_encountered"].notna()].copy()
ol_pp = ol_pp.merge(games[["game_id", "season"]], on="game_id", how="left")
ol_pp["pa"] = pd.to_numeric(ol_pp["pressure_allowed"], errors="coerce").astype(float)
ol_pp["ppp"] = pd.to_numeric(ol_pp["peak_pressure_probability_allowed"], errors="coerce").astype(float)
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
).reset_index()

meta = cr.merge(pl[["nfl_id", "display_name", "nfl_position", "draft_round", "draft_overall_pick"]], on="nfl_id")
rbi_cols = ["wave_trough_avec", "wave_braking", "wave_mean_reaccel", "wave_trough_dwell"]
w = wave_df.merge(meta[["nfl_id", "draft_year"]], on="nfl_id").dropna(subset=rbi_cols).copy()
for c in rbi_cols + ["wave_mean_s", "finish_peak_s"]:
    w[f"cz_{c}"] = w.groupby("draft_year")[c].transform(lambda s: (s - s.mean()) / s.std())
w["RBI_cohort"] = (w["cz_wave_trough_avec"] + w["cz_wave_braking"] + w["cz_wave_mean_reaccel"] - w["cz_wave_trough_dwell"]) / 4.0
w["RBI_cz"] = w.groupby("draft_year")["RBI_cohort"].transform(lambda s: (s - s.mean()) / s.std())

df = ol_agg[ol_agg["n_snaps"] >= 50].merge(meta, on="nfl_id").merge(w, on=["nfl_id", "draft_year"])
df["is_tackle"] = (df["nfl_position"] == "T").astype(int)
df.to_csv(r"E:\NFL-Big-Data-Bowl-2027\data\ol_rbi_final.csv", index=False)

# ================= FIGURE 1: Wave Drill Biomechanics (Trapilo vs Latham) =================
id_hi = df.loc[df["display_name"] == "Ozzy Trapilo", "nfl_id"].iloc[0]
id_lo = df.loc[df["display_name"] == "J.C. Latham", "nfl_id"].iloc[0]
g_hi, s_hi, e_hi, tr_hi, _ = extract_wave_event(wave_raw[wave_raw["nfl_id"] == id_hi])
g_lo, s_lo, e_lo, tr_lo, _ = extract_wave_event(wave_raw[wave_raw["nfl_id"] == id_lo])

fig = plt.figure(figsize=(13, 5.4), dpi=300)
gs = gridspec.GridSpec(2, 2, width_ratios=[1.1, 1.3], hspace=0.35, wspace=0.25)

ax_traj = fig.add_subplot(gs[:, 0])
sc1 = ax_traj.scatter(g_hi["x"], g_hi["y"], c=g_hi["a_vec"], cmap="viridis", s=28, vmin=0, vmax=8, label="Ozzy Trapilo (RBI_cz = +2.18)", zorder=3)
ax_traj.plot(g_hi["x"], g_hi["y"], color="#1f77b4", alpha=0.4, lw=1.2, zorder=2)
ax_traj.scatter(g_lo["x"], g_lo["y"] - 0.5, c=g_lo["a_vec"], cmap="viridis", marker="^", s=28, vmin=0, vmax=8, alpha=0.85, label="J.C. Latham (RBI_cz = -1.87)", zorder=3)
ax_traj.plot(g_lo["x"], g_lo["y"] - 0.5, color="#d62728", alpha=0.35, lw=1.2, ls="--", zorder=2)
ax_traj.axvline(42.0, color="#555555", ls=":", lw=1.3)
ax_traj.text(42.3, 23.6, "Wave / Mirror Phase\n(4 Plants & Redirects)", fontsize=8.2, fontweight="bold", color="#333333")
ax_traj.text(30.2, 27.6, "Finish\nSprint", fontsize=8.5, fontweight="bold", color="#555555")
cbar = plt.colorbar(sc1, ax=ax_traj, fraction=0.046, pad=0.04)
cbar.set_label("2D Vector Acceleration |a_vec| (yd/s²)", fontsize=8.5)
ax_traj.set_xlabel("Field X (yards)", fontsize=9.5)
ax_traj.set_ylabel("Field Y (yards)", fontsize=9.5)
ax_traj.set_title("A. 10 Hz Spatial Trajectory: Wave Phase vs. Finish Sprint", fontsize=10.5, fontweight="bold", loc="left")
ax_traj.legend(loc="lower left", fontsize=8, frameon=True)

for idx, (g_sub, s_i, e_i, tr_i, title, col) in enumerate([
    (g_hi, s_hi, e_hi, tr_hi, "B. Elite Redirect: Ozzy Trapilo (2025 Rd 2, NFL ppp_oe = -0.038)", "#1b7837"),
    (g_lo, s_lo, e_lo, tr_lo, "C. Sluggish Redirect: J.C. Latham (2024 Rd 1 #7, NFL ppp_oe = +0.021)", "#b2182b"),
]):
    ax = fig.add_subplot(gs[idx, 1])
    t = g_sub["t_rel"].values
    ax.plot(t, g_sub["s"], color="#222222", lw=1.8, label="Speed s (yd/s)")
    ax.plot(t, g_sub["a_vec"], color=col, lw=1.5, alpha=0.85, label="2D Accel |a_vec| (yd/s²)")
    ax.axvspan(t[s_i], t[e_i-1], color="#f0f0f0", alpha=0.8, zorder=0)
    for pt in tr_i:
        ax.axvline(t[s_i + pt], color=col, ls=":", alpha=0.6, lw=1.0)
    ax.axhline(1.8, color="#888888", ls="--", lw=0.8, alpha=0.6)
    ax.set_ylabel("yd/s or yd/s²", fontsize=8.5)
    ax.set_title(title, fontsize=9.5, fontweight="bold", loc="left", color=col)
    ax.set_ylim(0, 9.5)
    if idx == 1:
        ax.set_xlabel("Drill Time (seconds)", fontsize=9.5)
    ax.legend(loc="upper left", fontsize=7.5, frameon=True, ncol=2)

fig.suptitle("Deconstructing the 5-Yard Wave Drill: Plant-and-Redirect Kinematics at 10 Hz", fontsize=12.5, fontweight="bold", y=0.99)
fig.savefig(OUT_FIG / "fig1_wave_biomechanics.png", bbox_inches="tight", dpi=300)
plt.close(fig)

# ================= FIGURE 2: Combine Blind Spot & Cohort Shift =================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=300)

metrics_test = [
    ("40-Yard Dash", "forty"),
    ("Short Shuttle (47% skip)", "short_shuttle"),
    ("3-Cone Drill (50% skip)", "three_cone"),
    ("Draft Pick", "draft_overall_pick"),
    ("Wave RBI (Cohort-Z)", "RBI_cz"),
]
t_ppp, t_pa = [], []
labels = []
for lbl, col in metrics_test:
    sub = df[["ppp_oe", "pa_oe", "draft_year", "is_tackle", "combine_weight", "arm_length", "ngs_athleticism_score", col]].dropna()
    m1 = smf.ols(f"ppp_oe ~ C(draft_year) + is_tackle + combine_weight + arm_length + ngs_athleticism_score + {col}", data=sub).fit()
    m2 = smf.ols(f"pa_oe ~ C(draft_year) + is_tackle + combine_weight + arm_length + ngs_athleticism_score + {col}", data=sub).fit()
    t_ppp.append(abs(m1.tvalues[col]))
    t_pa.append(abs(m2.tvalues[col]))
    labels.append(lbl)

y_pos = np.arange(len(labels))
h = 0.35
ax1.barh(y_pos + h/2, t_ppp, height=h, color="#1f77b4", label="Peak Pressure Prob. OE (ppp_oe)")
ax1.barh(y_pos - h/2, t_pa, height=h, color="#ff7f0e", label="Pressure Allowed OE (pa_oe)")
ax1.axvline(1.98, color="#d62728", ls="--", lw=1.2, label="p = 0.05 threshold (|t| ≈ 1.98)")
ax1.set_yticks(y_pos)
ax1.set_yticklabels(labels, fontsize=9)
ax1.set_xlabel("|t-statistic| Controlling for Draft Year, Pos, Weight, Arm, NGS Ath.", fontsize=9)
ax1.set_title("A. Traditional Combine Drills Miss Pass-Protection Signal", fontsize=10.5, fontweight="bold", loc="left")
ax1.legend(loc="lower right", fontsize=8)

# Panel B: Cohort calibration shift
years = [2023, 2024, 2025]
data_yr = [df.loc[df["draft_year"] == y, "wave_trough_avec"].values for y in years]
bp = ax2.boxplot(data_yr, tick_labels=[f"{y}\n(n={len(d)})" for y, d in zip(years, data_yr)], patch_artist=True, widths=0.45)
for patch, c in zip(bp["boxes"], ["#4c72b0", "#55a868", "#c44e52"]):
    patch.set_facecolor(c)
    patch.set_alpha(0.75)
ax2.set_ylabel("Raw Trough Vector Accel |a_vec| (yd/s²)", fontsize=9.5)
ax2.set_title("B. Cross-Year Tracking Shift Requires Cohort Z-Scoring", fontsize=10.5, fontweight="bold", loc="left")
ax2.text(0.04, 0.06, "Raw means drop 5.54 -> 5.15 -> 4.41 yd/s²\nfrom 2023 to 2025; z-scoring within\ndraft_year removes calibration drift.",
         transform=ax2.transAxes, fontsize=8.5, bbox=dict(boxstyle="round,pad=0.4", facecolor="#f8f9fa", edgecolor="#cccccc"))

fig.suptitle("Why Standard Combine Testing Fails OL Evaluation — And How 10 Hz Cohort Normalization Fixes It", fontsize=12, fontweight="bold", y=1.01)
fig.savefig(OUT_FIG / "fig2_combine_blindspot.png", bbox_inches="tight", dpi=300)
plt.close(fig)

# ================= FIGURE 3: NFL Translation & Quartiles =================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.9), dpi=300)

for pos_lbl, is_t, col, mk in [("Tackles (T, n=44)", 1, "#1f77b4", "o"), ("Interior OL (G/C, n=57)", 0, "#2ca02c", "s")]:
    sub = df[df["is_tackle"] == is_t]
    ax1.scatter(sub["RBI_cz"], sub["ppp_oe"] * 100, color=col, marker=mk, alpha=0.72, s=42, label=pos_lbl)
    z = np.polyfit(sub["RBI_cz"], sub["ppp_oe"] * 100, 1)
    xs = np.linspace(sub["RBI_cz"].min(), sub["RBI_cz"].max(), 50)
    ax1.plot(xs, np.polyval(z, xs), color=col, lw=1.8)

ax1.axhline(0, color="#888888", ls="--", lw=1.0)
ax1.set_xlabel("Combine Redirect Burst Index (RBI_cz, within-cohort SD)", fontsize=9.5)
ax1.set_ylabel("Peak Pressure Prob. Allowed Over Expected (pp)", fontsize=9.5)
ax1.set_title("A. Higher Combine RBI Predicts Lower NFL Pressure Threat", fontsize=10.5, fontweight="bold", loc="left")
ax1.legend(loc="upper right", fontsize=8.5)
ax1.text(0.03, 0.05, "Controlled OLS (n=101, 56,694 snaps):\nppp_oe: t = -2.42, p = 0.0176\npa_oe: t = -2.21, p = 0.0295",
         transform=ax1.transAxes, fontsize=8.5, bbox=dict(boxstyle="round,pad=0.4", facecolor="#f8f9fa", edgecolor="#cccccc"))

df["RBI_cq"] = pd.qcut(df["RBI_cz"], 4, labels=["Q1\n(Low)", "Q2", "Q3", "Q4\n(Elite)"])
q_df = df.groupby("RBI_cq", observed=False)[["press_rate", "ppp_oe"]].mean()
x_q = np.arange(4)
bars = ax2.bar(x_q, q_df["press_rate"] * 100, width=0.55, color=["#d73027", "#fc8d59", "#91bfdb", "#4575b4"], edgecolor="#333333", lw=0.7)
for b, pr, ppp_v in zip(bars, q_df["press_rate"] * 100, q_df["ppp_oe"] * 100):
    ax2.text(b.get_x() + b.get_width()/2, pr + 0.18, f"{pr:.2f}%\n({ppp_v:+.2f} pp)", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
ax2.set_xticks(x_q)
ax2.set_xticklabels(q_df.index, fontsize=9)
ax2.set_ylim(0, 11.2)
ax2.set_ylabel("Actual NFL Pressure Allowed Rate (%)", fontsize=9.5)
ax2.set_title("B. NFL Pressure Rate & ppp_oe by Combine RBI Quartile", fontsize=10.5, fontweight="bold", loc="left")

fig.suptitle("10 Hz Combine Redirect Burst Translates Directly to Regular-Season Pass Protection", fontsize=12, fontweight="bold", y=1.01)
fig.savefig(OUT_FIG / "fig3_nfl_translation.png", bbox_inches="tight", dpi=300)
plt.close(fig)

# ================= FIGURE 4: Component Breakdown & Position Split =================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.6), dpi=300)

comp_feats = [
    ("Braking Power (-decel)", "cz_wave_braking"),
    ("Re-Accel Out of Cut", "cz_wave_mean_reaccel"),
    ("Trough 2D Vector Accel", "cz_wave_trough_avec"),
    ("Wave Mean Speed", "cz_wave_mean_s"),
    ("Finish Sprint Peak Speed", "cz_finish_peak_s"),
    ("Trough Dwell Time (<1.8)", "cz_wave_trough_dwell"),
]
c_lbls, t_vals_ppp, t_vals_pa = [], [], []
for lbl, col in comp_feats:
    m1 = smf.ols(f"ppp_oe ~ C(draft_year) + is_tackle + combine_weight + arm_length + ngs_athleticism_score + {col}", data=df).fit()
    m2 = smf.ols(f"pa_oe ~ C(draft_year) + is_tackle + combine_weight + arm_length + ngs_athleticism_score + {col}", data=df).fit()
    c_lbls.append(lbl)
    t_vals_ppp.append(m1.tvalues[col])
    t_vals_pa.append(m2.tvalues[col])

y_c = np.arange(len(c_lbls))
ax1.barh(y_c + 0.17, t_vals_ppp, height=0.32, color="#1f77b4", label="ppp_oe t-stat")
ax1.barh(y_c - 0.17, t_vals_pa, height=0.32, color="#ff7f0e", label="pa_oe t-stat")
ax1.axvline(-1.98, color="#d62728", ls="--", lw=1.1, label="p = 0.05")
ax1.axvline(1.98, color="#d62728", ls="--", lw=1.1)
ax1.axvline(0, color="#333333", lw=0.8)
ax1.set_yticks(y_c)
ax1.set_yticklabels(c_lbls, fontsize=9)
ax1.set_xlabel("Controlled OLS t-statistic (negative = reduces pressure)", fontsize=9)
ax1.set_title("A. Braking & Re-Acceleration Drive the Signal", fontsize=10.5, fontweight="bold", loc="left")
ax1.legend(loc="lower right", fontsize=8)

# Panel B: Tackle vs Interior controlled t-stats
t_sub = df[df["is_tackle"] == 1]
i_sub = df[df["is_tackle"] == 0]
m_t_pa = smf.ols("pa_oe ~ C(draft_year) + combine_weight + arm_length + ngs_athleticism_score + RBI_cz", data=t_sub).fit()
m_i_pa = smf.ols("pa_oe ~ C(draft_year) + combine_weight + arm_length + ngs_athleticism_score + RBI_cz", data=i_sub).fit()
m_t_pp = smf.ols("ppp_oe ~ C(draft_year) + combine_weight + arm_length + ngs_athleticism_score + RBI_cz", data=t_sub).fit()
m_i_pp = smf.ols("ppp_oe ~ C(draft_year) + combine_weight + arm_length + ngs_athleticism_score + RBI_cz", data=i_sub).fit()

grp_labels = ["Tackles (T, n=44)", "Interior (G/C, n=57)"]
x_g = np.arange(2)
ax2.bar(x_g - 0.18, [abs(m_t_pa.tvalues["RBI_cz"]), abs(m_i_pa.tvalues["RBI_cz"])], width=0.34, color="#ff7f0e", label="Actual Pressure OE (pa_oe)")
ax2.bar(x_g + 0.18, [abs(m_t_pp.tvalues["RBI_cz"]), abs(m_i_pp.tvalues["RBI_cz"])], width=0.34, color="#1f77b4", label="Peak Pressure Prob OE (ppp_oe)")
ax2.axhline(2.02, color="#d62728", ls="--", lw=1.1, label="p = 0.05")
ax2.set_xticks(x_g)
ax2.set_xticklabels(grp_labels, fontsize=9.5)
ax2.set_ylabel("|t-statistic| of RBI_cz", fontsize=9.5)
ax2.set_ylim(0, 3.1)
ax2.set_title("B. Tackles on the Island Show Strongest Pressure Reduction", fontsize=10.5, fontweight="bold", loc="left")
ax2.legend(loc="upper right", fontsize=8)

fig.suptitle("Biomechanical Decomposition & Positional Context", fontsize=12, fontweight="bold", y=1.01)
fig.savefig(OUT_FIG / "fig4_component_breakdown.png", bbox_inches="tight", dpi=300)
plt.close(fig)

# ================= FIGURE 5: Scouting Draft Board Quadrant =================
fig, ax = plt.subplots(figsize=(10.5, 6.0), dpi=300)
sc = ax.scatter(
    df["ngs_athleticism_score"], df["RBI_cz"],
    c=df["ppp_oe"] * 100, cmap="RdBu_r", vmin=-3.5, vmax=3.5,
    s=np.clip(df["n_snaps"] / 12, 25, 160), edgecolors="#333333", lw=0.6, alpha=0.88
)
cbar = plt.colorbar(sc, ax=ax, pad=0.02)
cbar.set_label("NFL Peak Pressure Prob. Over Expected (pp; Blue = Better)", fontsize=9)

ax.axhline(0, color="#555555", ls="--", lw=1.0)
ax.axvline(75, color="#555555", ls="--", lw=1.0)
ax.set_ylim(-2.4, 2.65)
ax.set_xlim(49, 101)

ax.text(50.2, 2.35, "HIDDEN GEMS\n(Modest NGS Ath, Elite 10 Hz RBI)", fontsize=8.2, fontweight="bold", color="#1b7837")
ax.text(76.2, 2.35, "BLUE-CHIP ATHLETES\n(Elite NGS Ath & Elite 10 Hz RBI)", fontsize=8.2, fontweight="bold", color="#2166ac")
ax.text(50.2, -2.28, "HIGH-RISK PROSPECTS\n(Low NGS Ath & Sluggish RBI)", fontsize=8.2, fontweight="bold", color="#b2182b")
ax.text(76.2, -2.28, "WORKOUT WARRIORS\n(High NGS Ath, Sluggish RBI)", fontsize=8.2, fontweight="bold", color="#d6604d")

callouts = [
    ("T.J. Bass", (5, 7)),
    ("Ozzy Trapilo", (-28, -14)),
    ("Dominick Puni", (-18, -14)),
    ("Zach Frazier", (6, 6)),
    ("J.C. Latham", (6, 4)),
    ("Wyatt Milum", (6, -6)),
    ("Roger Rosengarten", (6, -6)),
    ("Cooper Beebe", (-25, -14)),
]
for name, (dx, dy) in callouts:
    r = df[df["display_name"] == name].iloc[0]
    lbl = f"{name} ({r['nfl_position']}, {'UDFA' if pd.isna(r['draft_round']) else 'Rd ' + str(int(r['draft_round']))})"
    ax.annotate(lbl, (r["ngs_athleticism_score"], r["RBI_cz"]),
                xytext=(dx, dy), textcoords="offset points", fontsize=7.8, fontweight="bold",
                arrowprops=dict(arrowstyle="-", color="#555555", lw=0.6))

ax.set_xlabel("Traditional NGS Athleticism Score", fontsize=10)
ax.set_ylabel("Combine 10 Hz Redirect Burst Index (RBI_cz)", fontsize=10)
ax.set_title("Actionable Draft Board: Uncovering Hidden Gems & Flagging Busts Beyond NGS Athleticism", fontsize=11.5, fontweight="bold", loc="left", pad=12)
fig.savefig(OUT_FIG / "fig5_scouting_quadrant.png", bbox_inches="tight", dpi=300)
plt.close(fig)

print("All 5 figures saved to", OUT_FIG)
