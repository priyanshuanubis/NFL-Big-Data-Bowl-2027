# Beyond the Stopwatch: Quantifying Offensive Line "Redirect Burst" in 10 Hz Combine Tracking to Predict NFL Pass Protection

**Word Count:** ~1,450 words | **Visuals:** 5 Figures, 2 Tables

---

## 1. Executive Summary & Football Motivation

Every spring in Indianapolis, NFL front offices invest heavily in evaluating offensive linemen using stopwatch timings and composite athleticism scores. Yet for pass protection—the highest-leverage skill for modern tackles, guards, and centers—traditional Combine testing suffers from two fatal flaws:

1. **Massive Participation Bias:** **47% of Combine offensive linemen skip the Short Shuttle** and **~50% skip the 3-Cone Drill** (21% skip the 40-yard dash).
2. **Zero Predictive Signal:** Even among linemen who test, straight-line speed (`forty`: $t = +0.01, p = 0.99$), agility shuttle times (`short_shuttle`: $t = -0.46, p = 0.65$), and even `ngs_athleticism_score` ($p = 0.43\text{--}0.91$) show **no statistically significant relationship** with snap-adjusted NFL pass-protection performance.

In contrast, **120 of 121 offensive linemen (99.2%)** participate in the on-field **5-Yard Wave Drill (`FIVE_YARD_WAVE_DRILL_SLIDE_AND_SHUFFLE`)**, where 10 Hz tracking sensors capture every lateral slide, hard plant, and counter-redirect. On Sundays, offensive linemen rarely lose pass-protection reps because they lack 40-yard straight-line speed; they lose when a pass rusher threatens one shoulder, forces them to plant, and counters—requiring **instantaneous deceleration-to-reacceleration** without getting stuck flat-footed.

We introduce the **Redirect Burst Index ($\text{RBI}_{cz}$)**, a cohort-normalized biomechanical metric extracted from 10 Hz Combine Wave Drill trajectories. Across **101 NFL offensive linemen and 56,694 pass-protection snaps** (2023–2025 seasons), $\text{RBI}_{cz}$ is **statistically orthogonal** to traditional Combine metrics ($r = -0.03$ with 40-yard dash; $r = +0.09$ with NGS Athleticism Score) yet significantly predicts **lower Peak Pressure Probability Allowed Over Expected ($p = 0.0176$)** and **lower Pressure Allowed Over Expected ($p = 0.0295$)**—with the strongest impact on **Offensive Tackles** ($p = 0.0153$).

---

## 2. Deconstructing the 5-Yard Wave Drill at 10 Hz

Rather than treating the Wave Drill as a single stopwatch duration, we segment each 10 Hz trajectory into two distinct biomechanical phases:

1. **Wave / Mirror Phase:** From movement onset ($s > 1.0\text{ yd/s}$) until the lineman breaks into the final downfield sprint ($x < 42.0\text{ yd}$). Using `scipy.signal.find_peaks` on $-s(t)$, we identify each **plant-and-redirect trough** (typically 4 per rep).
2. **Finish Sprint Phase:** The final straight-line burst after $x < 42.0\text{ yd}$.

![Deconstructing the 5-Yard Wave Drill at 10 Hz](figures/fig1_wave_biomechanics.png)
*Figure 1: 10 Hz spatial trajectory and speed/acceleration profiles comparing an elite-RBI tackle (Ozzy Trapilo, $\text{RBI}_{cz} = +2.18$, NFL $\text{ppp\_oe} = -0.038$) against a sluggish-RBI tackle (J.C. Latham, $\text{RBI}_{cz} = -1.87$, NFL $\text{ppp\_oe} = +0.021$).*

At each plant trough $t_k$ inside the Wave Phase, we compute four physical traits from 10 Hz velocity $(v_x, v_y)$ and 2D vector acceleration $\mathbf{a}_{vec} = \sqrt{(\Delta v_x/\Delta t)^2 + (\Delta v_y/\Delta t)^2}$:

- **Braking Power (`wave_braking`):** Peak deceleration $-\min(\Delta s / \Delta t)$ in the $0.6\text{ s}$ window entering the plant.
- **Trough Vector Acceleration (`wave_trough_avec`):** Peak $|\mathbf{a}_{vec}|$ within $\pm 0.3\text{ s}$ of the plant trough, capturing 2D change-of-direction force.
- **Re-Acceleration Out of Cut (`wave_mean_reaccel`):** Peak positive $\Delta s / \Delta t$ in the $0.7\text{ s}$ window exiting the plant.
- **Trough Dwell Time (`wave_trough_dwell`):** Time spent below $1.8\text{ yd/s}$ around each plant ("dead-foot" latency).

### Critical Methodological Finding: Cross-Year Sensor Calibration Shift

Exploratory checks across the 2023, 2024, and 2025 Combine cohorts revealed a systematic downward shift in raw 10 Hz acceleration magnitudes across draft years: mean `wave_trough_avec` dropped from **$5.54\text{ yd/s}^2$ (2023)** to **$5.15\text{ yd/s}^2$ (2024)** to **$4.41\text{ yd/s}^2$ (2025)**. Pooling raw tracking values across years would conflate sensor/calibration drift with rookie-year NFL learning curves.

To mirror real front-office draft evaluation—comparing prospects against their own Combine class—we **z-score each component within `draft_year`** and define the **Cohort-Normalized Redirect Burst Index**:

$$\text{RBI}_{cz} = z_{\text{year}}\!\left(\frac{z_{\text{trough\_avec}} + z_{\text{braking}} + z_{\text{reaccel}} - z_{\text{dwell}}}{4}\right)$$

![Why Standard Combine Testing Fails OL Evaluation](figures/fig2_combine_blindspot.png)
*Figure 2: (A) Controlled $|t\text{-statistics}|$ showing traditional Combine drills fail to predict NFL pass protection while $\text{RBI}_{cz}$ clears $p < 0.05$. (B) Cross-year shift in raw `wave_trough_avec` necessitating within-cohort normalization.*

---

## 3. Linking Combine Redirect Burst to NFL Pass Protection

### Snap-Level Context Adjustment (`PAOE` & `PPPA_OE`)
Raw NFL pressure rates are heavily confounded by offensive scheme, quarterback dropback depth, alignment, and blitzes. Using **56,694 pass-protection snaps** across **101 Combine OL** ($\ge 50$ snaps each; 44 Tackles, 57 Interior OL), we first fit snap-level baseline expectations for both **Pressure Allowed (`pa`)** and **Peak Pressure Probability Allowed (`ppp`)**:

$$\mathbb{E}[Y_{i,p}] = \beta_0 + \beta_1 \text{dropback\_duration}_p + \beta_2 \text{pass\_rushers\_encountered}_p + \gamma_{\text{lined\_up\_position}} + \delta_{\text{season}}$$

Averaging each player's snap-level residuals yields **Pressure Allowed Over Expected (`pa_oe`)** and **Peak Pressure Probability Allowed Over Expected (`ppp_oe`)**, where negative values indicate superior pass protection.

### Statistical Results & Out-of-Sample Validation

Controlling for `draft_year`, `is_tackle`, `combine_weight`, `arm_length`, and `ngs_athleticism_score`, $\text{RBI}_{cz}$ is a strong, independent predictor of NFL pass protection:

| Outcome Metric | Base Model $R^2$ | Full Model $R^2$ (+$\text{RBI}_{cz}$) | $\text{RBI}_{cz}$ Coef. | $t$-stat | $p$-value |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Peak Pressure Prob. OE (`ppp_oe`)** | 0.145 | **0.196** | $-0.00616$ | $-2.42$ | **0.0176** |
| **Pressure Allowed OE (`pa_oe`)** | 0.094 | **0.139** | $-0.00494$ | $-2.21$ | **0.0295** |
| **5-Fold CV (`ppp_oe` OOF $r$)** | $r = +0.181$ | **$r = +0.247$** | — | — | **0.0128** |

*Table 1: Incremental explanatory power of $\text{RBI}_{cz}$ beyond draft year, position, weight, arm length, and NGS Athleticism Score ($n = 101$ OL, 56,694 snaps).*

Across **within-cohort quartiles**, linemen in the bottom quartile ($\text{Q1}$, low $\text{RBI}_{cz}$) allow a **9.32% pressure rate** ($+0.89\text{ pp}$ `ppp_oe`), compared to **7.43%–8.16%** ($-1.13\text{ to }-0.71\text{ pp}$ `ppp_oe`) in the top two quartiles ($\text{Q3–Q4}$)—a **~1.2 to 1.9 percentage-point reduction** in actual pressure rate despite nearly identical NGS Athleticism Scores.

![10 Hz Combine Redirect Burst Translates to NFL Pass Protection](figures/fig3_nfl_translation.png)
*Figure 3: (A) $\text{RBI}_{cz}$ vs. `ppp_oe` across Tackles and Interior OL. (B) Actual NFL pressure rate and `ppp_oe` across $\text{RBI}_{cz}$ quartiles.*

### Biomechanical Drivers & Positional Context

Decomposing $\text{RBI}_{cz}$ reveals that **Braking Power** ($t = -2.68, p = 0.0088$ on `ppp_oe`), **Re-Acceleration Out of Cut** ($t = -2.45, p = 0.0160$), and **Trough 2D Vector Acceleration** ($t = -2.34, p = 0.0214$) drive the translation. Crucially, subgroup models show that **Offensive Tackles ($n = 44$)** exhibit the sharpest reduction in actual **Pressure Allowed Over Expected (`pa_oe`)** ($t = -2.54, p = 0.0153$), reflecting the biomechanical reality of pass-protecting on an island against edge counters.

![Biomechanical Decomposition and Positional Context](figures/fig4_component_breakdown.png)
*Figure 4: (A) Controlled $t$-statistics of individual Wave Drill components. (B) Stronger `pa_oe` signal for Tackles on the perimeter.*

---

## 4. Actionable Scouting & Player Development Applications

Because $\text{RBI}_{cz}$ is uncorrelated with `ngs_athleticism_score` ($r = +0.087, p = 0.38$) and `draft_overall_pick` ($r = -0.127, p = 0.25$), it immediately surfaces **hidden draft value** and **bust risks** that conventional scouting misses.

![Actionable Draft Board: RBI_cz vs NGS Athleticism Score](figures/fig5_scouting_quadrant.png)
*Figure 5: Draft-board quadrant mapping `ngs_athleticism_score` against $\text{RBI}_{cz}$, colored by NFL `ppp_oe` (blue = elite pass protection, red = poor).*

| Prospect | Pos | Draft Slot | NGS Ath. | $\text{RBI}_{cz}$ | NFL Snaps | Press. Rate | `pa_oe` | `ppp_oe` | Scouting Takeaway |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **T.J. Bass** | G | 2023 UDFA | 57 | **+1.27** | 753 | 4.4% | $-3.2\text{ pp}$ | $-4.6\text{ pp}$ | **Hidden UDFA Gem** |
| **Dominick Puni** | G | 2024 Rd 3 (#86) | 69 | **+1.19** | 1,318 | 7.1% | $-1.9\text{ pp}$ | $-1.5\text{ pp}$ | **Day-2 Starter Value** |
| **Ozzy Trapilo** | T | 2025 Rd 2 (#56) | 73 | **+2.18** | 352 | 7.1% | $-4.0\text{ pp}$ | $-3.8\text{ pp}$ | **Elite Redirect Tackle** |
| **Zach Frazier** | C | 2024 Rd 2 (#51) | 80 | **+1.53** | 1,186 | 4.0% | $-1.5\text{ pp}$ | $-1.4\text{ pp}$ | **Blue-Chip Anchor** |
| **J.C. Latham** | T | 2024 Rd 1 (#7) | 68 | **-1.87** | 1,079 | 11.8% | $+1.8\text{ pp}$ | $+2.1\text{ pp}$ | **Top-10 Pass-Pro Risk** |
| **Wyatt Milum** | G | 2025 Rd 3 (#89) | 74 | **-1.50** | 57 | 12.3% | $+3.2\text{ pp}$ | $+3.9\text{ pp}$ | **Sluggish Redirect** |

*Table 2: Selected prospects illustrating how $\text{RBI}_{cz}$ separates hidden pass-protection gems from high-risk picks.*

### Front-Office & Coaching Recommendations
1. **Replace Missing Shuttle Grades with Wave $\text{RBI}_{cz}$:** Nearly half of Combine OL skip the Short Shuttle and 3-Cone, but 99% run the 5-Yard Wave Drill. Teams can immediately compute $\text{RBI}_{cz}$ for every Combine participant—with zero skip bias—to flag Day 3/UDFA pass-protection sleepers (e.g., T.J. Bass) and audit Round 1 tackle investments.
2. **Targeted Off-Season Development:** Coaches can decompose a rookie's $\text{RBI}_{cz}$ profile to prescribe individualized footwork: linemen with weak `wave_braking` need **eccentric deceleration and shin-angle plant drills**, whereas linemen with long `wave_trough_dwell` or weak `wave_mean_reaccel` need **reactive plyometric lateral-push drills**.
3. **Always Normalize Within Combine Cohort:** Tracking vendors and team analytics staffs should z-score Combine kinematics within each `draft_year` to guard against year-to-year sensor or drill-setup drift.

---

## 5. Limitations & Future Work

- **Sample Horizon:** 2025 draftees have only one NFL season of pass-protection snaps, and `pa_oe`/`ppp_oe` do not explicitly control for individual pass-rusher quality (e.g., facing All-Pro edge rushers).
- **In-Game Kinematics:** Future work with full-play offensive/defensive match-up assignments can isolate 1-on-1 pass-rush counter moves in `game_tracking` to measure direct Combine-to-Sunday kinematic transfer.

---

## Appendix: Reproducibility

All data processing, statistical models, cross-validation, and figure generation are fully reproducible in the accompanying Kaggle Notebook (`notebooks/bdb_2027_ol_redirect_burst.ipynb`) and source scripts (`src/build_all_outputs.py`, `src/ol_robustness.py`).
