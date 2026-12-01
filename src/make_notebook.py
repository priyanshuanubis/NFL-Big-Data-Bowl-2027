import nbformat as nbf
from pathlib import Path

nb = nbf.v4.new_notebook()
cells = []

cells.append(nbf.v4.new_markdown_cell(
    "# NFL Big Data Bowl 2027: Offensive Line Redirect Burst Index (RBI)\n"
    "This reproducible notebook extracts **10 Hz biomechanical features** from the NFL Scouting Combine "
    "**5-Yard Wave Drill (`FIVE_YARD_WAVE_DRILL_SLIDE_AND_SHUFFLE`)**, normalizes them within each "
    "`draft_year` cohort (`RBI_cz`), and links them to snap-adjusted NFL regular-season pass-protection "
    "outcomes (`pa_oe`, `ppp_oe`) across **101 offensive linemen and 56,694 snaps** (2023–2025)."
))

cells.append(nbf.v4.new_code_cell(
    "import pandas as pd\n"
    "import numpy as np\n"
    "from pathlib import Path\n"
    "from scipy import stats\n"
    "from scipy.signal import find_peaks\n"
    "import statsmodels.formula.api as smf\n"
    "from sklearn.model_selection import KFold\n\n"
    "DATA_DIR = next((p for p in [\n"
    "    Path('/kaggle/input/competitions/nfl-big-data-bowl-2027/nfl-big-data-bowl-2027'),\n"
    "    Path('/kaggle/input/competitions/nfl-big-data-bowl-2027'),\n"
    "    Path('/kaggle/input/nfl-big-data-bowl-2027'),\n"
    "    Path(r'E:\\NFL-Big-Data-Bowl-2027\\data\\nfl-big-data-bowl-2027'),\n"
    "] if (p / 'combine_results.csv').exists()), None)\n"
    "if DATA_DIR is None and Path('/kaggle/input').exists():\n"
    "    DATA_DIR = next(Path('/kaggle/input').rglob('combine_results.csv')).parent\n"
    "print('Using DATA_DIR:', DATA_DIR)\n\n"
    "cr = pd.read_csv(DATA_DIR / 'combine_results.csv')\n"
    "pl = pd.read_csv(DATA_DIR / 'players.csv')\n"
    "pp = pd.read_csv(DATA_DIR / 'player_play.csv', low_memory=False)\n"
    "games = pd.read_csv(DATA_DIR / 'games.csv')\n"
    "ct = pd.read_csv(DATA_DIR / 'combine_tracking.csv')\n"
    "print(f'Loaded {len(cr)} Combine prospects and {len(pp)} NFL player-play rows.')"
))

cells.append(nbf.v4.new_code_cell(
    "ol_ct = ct[(ct['entity_type'] == 'PLAYER') & (ct['drill_type'] == 'SKILL_DRILLS_OL')]\n"
    "wave_raw = ol_ct[ol_ct['drill_name'] == 'FIVE_YARD_WAVE_DRILL_SLIDE_AND_SHUFFLE'].copy()\n\n"
    "def extract_wave_features(df_wave):\n"
    "    rows = []\n"
    "    for (nfl_id, ev_id), g in df_wave.sort_values('time').groupby(['nfl_id', 'event_id']):\n"
    "        g = g.reset_index(drop=True)\n"
    "        s, x = g['s'].values, g['x'].values\n"
    "        rad = np.deg2rad(g['dir'].values)\n"
    "        vx, vy = s * np.sin(rad), s * np.cos(rad)\n"
    "        a_vec = np.sqrt((np.gradient(vx) * 10.0)**2 + (np.gradient(vy) * 10.0)**2)\n"
    "        ds = np.gradient(s) * 10.0\n\n"
    "        start_idx = np.argmax(s > 1.0) if np.any(s > 1.0) else 0\n"
    "        sprint_mask = (np.arange(len(g)) > start_idx + 20) & (x < 42.0)\n"
    "        end_wave_idx = np.argmax(sprint_mask) if np.any(sprint_mask) else len(g)\n\n"
    "        w_s, w_avec, w_ds = s[start_idx:end_wave_idx], a_vec[start_idx:end_wave_idx], ds[start_idx:end_wave_idx]\n"
    "        if len(w_s) < 20:\n"
    "            continue\n"
    "        troughs, _ = find_peaks(-w_s, distance=12, prominence=0.8)\n"
    "        reaccels, decels, dwells, trough_avec = [], [], [], []\n"
    "        for t in troughs:\n"
    "            pre, post = w_ds[max(0, t-6):t+1], w_ds[t:min(len(w_ds), t+8)]\n"
    "            if len(pre): decels.append(np.min(pre))\n"
    "            if len(post): reaccels.append(np.max(post))\n"
    "            dwells.append(np.sum(w_s[max(0, t-5):min(len(w_s), t+6)] < 1.8) * 0.1)\n"
    "            trough_avec.append(np.max(w_avec[max(0, t-3):min(len(w_avec), t+4)]))\n"
    "        rows.append({\n"
    "            'nfl_id': nfl_id,\n"
    "            'wave_mean_s': np.mean(w_s),\n"
    "            'wave_trough_avec': np.mean(trough_avec) if trough_avec else np.nan,\n"
    "            'wave_braking': -np.mean(decels) if decels else np.nan,\n"
    "            'wave_mean_reaccel': np.mean(reaccels) if reaccels else np.nan,\n"
    "            'wave_trough_dwell': np.mean(dwells) if dwells else np.nan,\n"
    "        })\n"
    "    return pd.DataFrame(rows).groupby('nfl_id').mean(numeric_only=True).reset_index()\n\n"
    "wave_df = extract_wave_features(wave_raw)\n"
    "print(f'Extracted Wave features for {len(wave_df)} OL.')"
))

cells.append(nbf.v4.new_code_cell(
    "ol_pp = pp[pp['pass_rushers_encountered'].notna()].merge(games[['game_id', 'season']], on='game_id', how='left')\n"
    "ol_pp['pa'] = pd.to_numeric(ol_pp['pressure_allowed'], errors='coerce').astype(float)\n"
    "ol_pp['ppp'] = pd.to_numeric(ol_pp['peak_pressure_probability_allowed'], errors='coerce').astype(float)\n"
    "ol_pp = ol_pp.dropna(subset=['pa', 'ppp', 'dropback_duration', 'pass_rushers_encountered', 'lined_up_position'])\n\n"
    "exp_pa = smf.ols('pa ~ dropback_duration + pass_rushers_encountered + C(lined_up_position) + C(season)', data=ol_pp).fit()\n"
    "exp_ppp = smf.ols('ppp ~ dropback_duration + pass_rushers_encountered + C(lined_up_position) + C(season)', data=ol_pp).fit()\n"
    "ol_pp['pa_oe'] = ol_pp['pa'] - exp_pa.fittedvalues\n"
    "ol_pp['ppp_oe'] = ol_pp['ppp'] - exp_ppp.fittedvalues\n\n"
    "ol_agg = ol_pp.groupby('nfl_id').agg(\n"
    "    n_snaps=('pa', 'size'), press_rate=('pa', 'mean'), peak_prob=('ppp', 'mean'),\n"
    "    pa_oe=('pa_oe', 'mean'), ppp_oe=('ppp_oe', 'mean')\n"
    ").reset_index()\n\n"
    "meta = cr.merge(pl[['nfl_id', 'display_name', 'nfl_position', 'draft_round', 'draft_overall_pick']], on='nfl_id')\n"
    "rbi_cols = ['wave_trough_avec', 'wave_braking', 'wave_mean_reaccel', 'wave_trough_dwell']\n"
    "w = wave_df.merge(meta[['nfl_id', 'draft_year']], on='nfl_id').dropna(subset=rbi_cols).copy()\n"
    "for c in rbi_cols:\n"
    "    w[f'cz_{c}'] = w.groupby('draft_year')[c].transform(lambda s: (s - s.mean()) / s.std())\n"
    "w['RBI_cohort'] = (w['cz_wave_trough_avec'] + w['cz_wave_braking'] + w['cz_wave_mean_reaccel'] - w['cz_wave_trough_dwell']) / 4.0\n"
    "w['RBI_cz'] = w.groupby('draft_year')['RBI_cohort'].transform(lambda s: (s - s.mean()) / s.std())\n\n"
    "df = ol_agg[ol_agg['n_snaps'] >= 50].merge(meta, on='nfl_id').merge(w, on=['nfl_id', 'draft_year'])\n"
    "df['is_tackle'] = (df['nfl_position'] == 'T').astype(int)\n\n"
    "for y in ['ppp_oe', 'pa_oe']:\n"
    "    base = smf.ols(f'{y} ~ C(draft_year) + is_tackle + combine_weight + arm_length + ngs_athleticism_score', data=df).fit()\n"
    "    full = smf.ols(f'{y} ~ C(draft_year) + is_tackle + combine_weight + arm_length + ngs_athleticism_score + RBI_cz', data=df).fit()\n"
    "    t_val = full.tvalues['RBI_cz']\n"
    "    p_val = full.pvalues['RBI_cz']\n"
    "    print(f'{y}: Base R2={base.rsquared:.3f} -> Full R2={full.rsquared:.3f} | t={t_val:+.2f}, p={p_val:.4f}')"
))

nb["cells"] = cells
nb_path = Path(r"E:\NFL-Big-Data-Bowl-2027\notebooks\bdb_2027_ol_redirect_burst.ipynb")
nb_path.parent.mkdir(exist_ok=True)
nbf.write(nb, nb_path)

text = Path(r"E:\NFL-Big-Data-Bowl-2027\submission_writeup.md").read_text(encoding="utf-8")
print(f"Notebook created: {nb_path}")
print(f"submission_writeup.md word count: {len(text.split())} words (limit: 2000)")
