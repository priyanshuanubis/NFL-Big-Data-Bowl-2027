# NFL Big Data Bowl 2027 — Beyond the Stopwatch: OL Redirect Burst at 10 Hz

An analytical framework linking **10 Hz NFL Scouting Combine tracking data** (`FIVE_YARD_WAVE_DRILL_SLIDE_AND_SHUFFLE`) to **regular-season NFL pass-protection performance** across **101 offensive linemen and 56,694 pass-block snaps** (2023–2025 seasons).

---

## Key Findings

- **The Combine Blind Spot:** 47% of Combine offensive linemen skip the Short Shuttle and ~50% skip the 3-Cone Drill. Even among testers, `forty` ($p = 0.99$), `short_shuttle` ($p = 0.65$), and `ngs_athleticism_score` ($p = 0.43\text{–}0.91$) show no significant relationship with snap-adjusted pass protection. Meanwhile, **120 of 121 OL (99.2%)** run the 5-Yard Wave Drill at 10 Hz.
- **Redirect Burst Index ($\text{RBI}_{cz}$):** Segmenting each Wave Drill rep into its **Wave/Mirror Phase** vs. **Finish Sprint**, we extract four plant-and-redirect traits (`wave_braking`, `wave_trough_avec`, `wave_mean_reaccel`, and `-wave_trough_dwell`) and z-score them within `draft_year` to remove a cross-year tracking calibration shift (`5.54 -> 5.15 -> 4.41 yd/s²` from 2023 to 2025).
- **NFL Pass-Protection Linkage:** Controlling for `draft_year`, `is_tackle`, `combine_weight`, `arm_length`, and `ngs_athleticism_score`:
  - **Peak Pressure Probability Allowed Over Expected (`ppp_oe`):** $R^2$ rises from $0.145 \to 0.196$ ($t = -2.42, p = 0.0176$); 5-fold CV out-of-sample correlation improves from $r = +0.181$ ($p = 0.0703$) to $r = +0.247$ ($p = 0.0128$).
  - **Pressure Allowed Over Expected (`pa_oe`):** $R^2$ rises from $0.094 \to 0.139$ ($t = -2.21, p = 0.0295$), driven most strongly by **Offensive Tackles** ($t = -2.54, p = 0.0153$).
- **Actionable Scouting:** $\text{RBI}_{cz}$ is orthogonal to `ngs_athleticism_score` ($r = +0.087, p = 0.38$), surfacing hidden gems (e.g., **T.J. Bass**, UDFA, NGS 57, $\text{RBI}_{cz} = +1.27$, `ppp_oe = -4.6 pp`) and flagging high-draft pass-protection risks (e.g., **J.C. Latham**, Rd 1 #7, $\text{RBI}_{cz} = -1.87$, `ppp_oe = +2.1 pp`).

---

## Repository Structure

```text
├── submission_writeup.md              # Competition writeup (1,594 words, 5 figures, 2 tables)
├── submission_writeup_plain.txt       # Plain-text version for Kaggle's rich-text editor
├── notebooks/
│   └── bdb_2027_ol_redirect_burst.ipynb  # Reproducible Kaggle Notebook
├── src/
│   ├── build_all_outputs.py           # Full pipeline: feature extraction, models & 5 figures
│   ├── ol_deep_analysis.py            # Core RBI modeling & subgroup checks
│   ├── ol_robustness.py               # Clustered snap-level OLS & 5-fold CV
│   ├── ol_in_game_tracking.py         # In-game 10 Hz tracking linkage check
│   └── make_notebook.py               # Notebook generator
├── figures/                           # 300-DPI publication-quality figures
│   ├── fig1_wave_biomechanics.png
│   ├── fig2_combine_blindspot.png
│   ├── fig3_nfl_translation.png
│   ├── fig4_component_breakdown.png
│   └── fig5_scouting_quadrant.png
└── Data/
    └── ol_rbi_final.csv               # Processed player-level dataset (101 OL)
```

---

## Reproducing the Analysis

1. Download the [NFL Big Data Bowl 2027](https://www.kaggle.com/competitions/nfl-big-data-bowl-2027) dataset into `data/nfl-big-data-bowl-2027/`.
2. Run the full figure & dataset pipeline:
   ```bash
   python src/build_all_outputs.py
   ```
3. Or run `notebooks/bdb_2027_ol_redirect_burst.ipynb` directly on Kaggle.
