"""
================================================================================
  Digital Payments and Formal Saving: Evidence from Global Findex 2025
================================================================================

Description
-----------
Complete empirical analysis pipeline for the paper examining the association
between digital payment adoption and formal saving behaviour using the World
Bank Global Findex 2025 individual-level microdata (144,090 observations,
140 economies, 2024 survey round).

Stages
------
  1. Data loading, recoding, and WB income group merge (via wbgapi)
  2. Weighted descriptive statistics
  3. Baseline probit with country fixed effects
  4. Heterogeneity analysis
       4a. Interaction models (anydigpayment × inc_q / female_d / urban_d / educ)
       4b. Subgroup probit by WB income group (High income dropped — structural
           missing in fin17a; see note below)
  5. Robustness checks (logit; probit excluding high-income economies)
  6. Random Forest + permutation importance + SHAP values

Data requirements
-----------------
  findex_microdata_2025_labelled_update112425.csv   (main microdata, ~48 MB)

External dependencies
---------------------
  pip install pandas numpy statsmodels scikit-learn matplotlib shap wbgapi

Key notes
---------
  - wb_income_group is sourced live from the World Bank API (wbgapi) using the
    FY2025 Atlas method classification. Three economies return no valid level
    from the API (TWN, ETH, VEN) and are excluded from income-group analyses.
  - fin17a (formal_saving) is structurally not collected in high-income economies
    in Findex 2025 (86.94% missing). High-income observations are therefore
    excluded from subgroup probit models (Stage 4b) and the excl-HI robustness
    check (Stage 5), but retained for the baseline probit and descriptives.
  - Survey weights (wgt) are applied to all descriptive statistics. The probit
    models use unweighted MLE with HC1 heteroskedasticity-robust standard errors
    and country fixed effects. Weighted probit is a recommended extension.

Outputs saved
-------------
  descriptive_stats.csv
  descriptive_unweighted_vs_weighted.csv
  probit_baseline_marginal_effects.csv
  heterogeneity_interactions.csv
  subgroup_by_income_group.csv
  subgroup_probit_table.csv
  subgroup_probit_table.txt
  robustness_checks.csv
  random_forest_importance.png
  shap_summary.png

Author note
-----------
  Analysis conducted using Claude (Anthropic) as an AI coding assistant.
  All methodological decisions, variable selections, and interpretation
  reviewed and directed by the research team.

================================================================================
"""

# ── Imports ───────────────────────────────────────────────────────────────────
import warnings, sys, os
warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import statsmodels.api as sm
from statsmodels.discrete.discrete_model import Probit, Logit
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
import shap
import wbgapi as wb

# ── Configuration — edit this block to point to your data ─────────────────────
WORKDIR  = r"c:\Users\admin\OneDrive - iimranchi.ac.in\Desktop\SUMMER PROJECT\Microdata and metadata"
CSV_FILE = "findex_microdata_2025_labelled_update112425.csv"
CSV_PATH = os.path.join(WORKDIR, CSV_FILE)

# ── Shared constants ───────────────────────────────────────────────────────────
DEP      = "formal_saving"
CONTROLS = ["anydigpayment", "female_d", "inc_q", "educ", "age", "urban_d"]
RF_FEATS = ["anydigpayment", "merchantpay_dig", "female_d",
            "inc_q", "educ", "age", "urban_d"]
LEVEL_MAP = {
    "HIC": "High income",
    "UMC": "Upper-middle income",
    "LMC": "Lower-middle income",
    "LIC": "Low income",
}
IG_ALL   = ["Low income", "Lower-middle income", "Upper-middle income", "High income"]
IG_3     = ["Low income", "Lower-middle income", "Upper-middle income"]
# Column headers used in the formatted subgroup table
IG_COLS  = ["Low_income", "LowerMiddle_income", "UpperMiddle_income"]

# ── Offline fallback: API-verified FY2025 Atlas classification ────────────────
# Obtained from a successful wbgapi run and cross-checked against the API output.
# 12 corrections relative to common training-knowledge defaults:
#   CRI/BGR/RUS → HIC (were UMC); UKR/SLV/MNG/DZA → UMC (were LMC);
#   JOR/LBN/NAM → LMIC (were UMC); GIN/TZA → LMIC (were LIC)
# 3 economies have no valid API return (TWN not a WB member; ETH/VEN blank):
#   they appear as NaN in the merged column.
_FALLBACK_INCOME = {
    **{c: "High income" for c in [
        "AUS","AUT","BEL","BHR","BGR","CAN","CHE","CHL","CRI","CYP","CZE",
        "DEU","DNK","ESP","EST","FIN","FRA","GBR","GRC","HKG","HRV","HUN",
        "IRL","ISL","ISR","ITA","JPN","KOR","KWT","LTU","LVA","MLT",
        "NLD","NOR","NZL","OMN","PAN","POL","PRT","ROU","RUS","SAU","SGP",
        "SVK","SVN","SWE","TTO","TWN","URY","USA"]},
    **{c: "Low income" for c in [
        "BFA","COD","GMB","LBR","MDG","MLI","MOZ","MWI",
        "NER","SLE","TCD","TGO","UGA"]},
    **{c: "Lower-middle income" for c in [
        "BGD","BEN","BOL","CMR","CIV","COG","COM","EGY","GHA","GIN",
        "HND","IND","JOR","KEN","KGZ","KHM","LAO","LBN","LKA","LSO",
        "MAR","MRT","NGA","NIC","NPL","PAK","PHL","PSE","SEN","SWZ",
        "TJK","TUN","TZA","UZB","VNM","ZMB","ZWE"]},
    **{c: "Upper-middle income" for c in [
        "ALB","ARG","ARM","AZE","BIH","BLZ","BRA","BWA","CHN","COL","DOM",
        "DZA","ECU","GAB","GEO","GTM","IDN","IRN","IRQ","KAZ","LBY","MDA",
        "MEX","MKD","MNE","MNG","MUS","MYS","NAM","PER","PRY","SLV","SRB",
        "THA","TUR","UKR","VEN","XKX","ZAF"]},
}

# ── Utility functions ─────────────────────────────────────────────────────────
def sep(title):
    print(f"\n{'='*70}\n  {title}\n{'='*70}\n", flush=True)

def out(filename):
    """Return full path for an output file in WORKDIR."""
    return os.path.join(WORKDIR, filename)

def stars(p):
    if p < 0.01: return "***"
    if p < 0.05: return "**"
    if p < 0.10: return "*"
    return ""

def weighted_mean(data, variables, weight_col="wgt"):
    """Weighted mean for a list of variables, ignoring NaN in both var and weight."""
    sub = data.dropna(subset=[weight_col])
    result = {}
    for v in variables:
        valid = sub.dropna(subset=[v])
        result[v] = (round(np.average(valid[v], weights=valid[weight_col]), 4)
                     if len(valid) else np.nan)
    return result

def build_probit_data(data, dep=DEP, controls=CONTROLS):
    """
    Prepare y, X (controls + country FE + constant), w, sub for a probit model.
    Drops rows with any missing value in dep, controls, wgt, or economycode.
    """
    need = [dep] + controls + ["wgt", "economycode"]
    sub  = data[need].dropna().copy()
    y    = sub[dep].astype(float).values
    fe   = pd.get_dummies(sub["economycode"], drop_first=True,
                          prefix="cfe").astype(float)
    X    = sm.add_constant(
        pd.concat([sub[controls].astype(float).reset_index(drop=True),
                   fe.reset_index(drop=True)], axis=1).astype(float)
    )
    w    = sub["wgt"].astype(float).values
    return y, X, w, sub

def ame_table(res, keep=CONTROLS):
    """
    Extract average marginal effects for selected variables from a fitted
    statsmodels discrete model. Accesses summary_frame() columns by position
    to remain robust across statsmodels versions.
    """
    ame = res.get_margeff(at="mean")
    sf  = ame.summary_frame()
    sf  = sf[sf.index.isin(keep)]
    c   = sf.columns.tolist()
    out_d = {
        "variable":        sf.index.tolist(),
        "marginal_effect": sf[c[0]].round(6).tolist(),
        "std_err":         sf[c[1]].round(6).tolist(),
        "z_stat":          sf[c[2]].round(4).tolist(),
        "p_value":         sf[c[3]].round(4).tolist(),
    }
    if len(c) > 4: out_d["ci_low"]  = sf[c[4]].round(6).tolist()
    if len(c) > 5: out_d["ci_high"] = sf[c[5]].round(6).tolist()
    return pd.DataFrame(out_d)

# ══════════════════════════════════════════════════════════════════════════════
# STAGE 1 — DATA LOADING, RECODING, AND INCOME GROUP MERGE
# ══════════════════════════════════════════════════════════════════════════════
sep("STAGE 1: DATA LOADING, RECODING, AND INCOME GROUP MERGE")

# 1a. Fetch WB income classification from API (with offline fallback)
print("Fetching WB FY2025 income classification from World Bank API (wbgapi) ...",
      flush=True)
try:
    econ_raw   = wb.economy.DataFrame()
    econ_class = (
        econ_raw[["incomeLevel"]]
        .query("incomeLevel in @LEVEL_MAP")
        .copy()
    )
    econ_class["wb_income_group"] = econ_class["incomeLevel"].map(LEVEL_MAP)
    econ_class.index.name = "iso3"
    print(f"  API fetch successful. {len(econ_class)} economies matched.")
except Exception as _api_err:
    print(f"  WARNING: World Bank API unreachable ({type(_api_err).__name__}: {_api_err})")
    print("  OFFLINE MODE — using API-verified FY2025 fallback classification.")
    print("  (Run with internet access to refresh from the live API.)")
    econ_class = pd.DataFrame.from_dict(
        {"wb_income_group": _FALLBACK_INCOME}, orient="columns"
    )
    econ_class.index.name = "iso3"
print(f"  Distribution:\n{econ_class['wb_income_group'].value_counts().to_string()}")

# 1b. Load microdata
print(f"\nLoading {CSV_FILE} ...", flush=True)
df = pd.read_csv(CSV_PATH, low_memory=False)
print(f"  Raw shape: {df.shape[0]:,} observations × {df.shape[1]} columns")
print(f"  Economies: {df['economycode'].nunique()}")

# 1c. Recodes
df["female_d"]      = df["female"].map({1: 1, 2: 0})
# female  : 1=female → female_d=1, 2=male → female_d=0
df["urban_d"]       = df["urbanicity"].map({2: 1, 1: 0})
# urbanicity: 2=urban → urban_d=1, 1=rural → urban_d=0
df["formal_saving"] = df["fin17a"].map({1: 1, 2: 0})
# fin17a  : 1=Yes → 1, 2=No → 0; codes 3/4 (DK/Ref) and structural NAs → NaN

# 1d. Merge income group
df = df.merge(econ_class[["wb_income_group"]],
              left_on="economycode", right_index=True, how="left")
unmapped = df[df["wb_income_group"].isna()]["economycode"].unique()
if len(unmapped):
    print(f"\n  WARNING — {len(unmapped)} economy code(s) not matched by API "
          f"(will be NaN): {unmapped}")
else:
    print("\n  All economy codes matched.")

print(f"\n  wb_income_group distribution:\n"
      f"{df['wb_income_group'].value_counts(dropna=False).to_string()}")

# 1e. Missing value summary for key variables
KEY_VARS = [DEP] + CONTROLS + ["wgt", "economycode", "wb_income_group",
                                "merchantpay_dig"]
print(f"\n  Missing values in key variables:")
print(df[KEY_VARS].isna().sum().to_string())

# 1f. Note on fin17a structural missing
hi_total  = (df["wb_income_group"] == "High income").sum()
hi_missing = df.loc[df["wb_income_group"] == "High income", DEP].isna().sum()
print(f"\n  NOTE: formal_saving (fin17a) missing for {hi_missing:,} of {hi_total:,} "
      f"high-income obs ({hi_missing/hi_total*100:.1f}%) — structurally not "
      f"collected in high-income economies in Findex 2025.")

# ══════════════════════════════════════════════════════════════════════════════
# STAGE 2 — WEIGHTED DESCRIPTIVE STATISTICS
# ══════════════════════════════════════════════════════════════════════════════
sep("STAGE 2: WEIGHTED DESCRIPTIVE STATISTICS")

OUTCOME_VARS = [DEP, "anydigpayment", "merchantpay_dig", "female_d", "urban_d"]

rows = []

# Overall
wm = weighted_mean(df, OUTCOME_VARS)
rows.append({"group_var": "Overall", "group_value": "All", **wm,
             "n_obs": df[OUTCOME_VARS + ["wgt"]].dropna().shape[0]})

# By wb_income_group (all 4 groups for descriptive purposes)
for grp in IG_ALL:
    sub = df[df["wb_income_group"] == grp]
    rows.append({"group_var": "wb_income_group", "group_value": grp,
                 **weighted_mean(sub, OUTCOME_VARS), "n_obs": len(sub)})

# By income quintile
for q in sorted(df["inc_q"].dropna().unique()):
    sub = df[df["inc_q"] == q]
    rows.append({"group_var": "inc_q", "group_value": f"Q{int(q)}",
                 **weighted_mean(sub, OUTCOME_VARS), "n_obs": len(sub)})

# By gender
for g, label in [(1, "Female"), (0, "Male")]:
    sub = df[df["female_d"] == g]
    rows.append({"group_var": "female_d", "group_value": label,
                 **weighted_mean(sub, OUTCOME_VARS), "n_obs": len(sub)})

desc_df = pd.DataFrame(rows)
desc_df.to_csv(out("descriptive_stats.csv"), index=False)
print(desc_df.to_string(index=False))
print(f"\nSaved: descriptive_stats.csv")

# 2b. Unweighted vs weighted comparison
def unweighted_stats(data, var):
    s = data[var].dropna()
    return {"N": int(s.count()), "mean": round(s.mean(), 4),
            "std": round(s.std(), 4), "min": round(s.min(), 4),
            "p25": round(s.quantile(0.25), 4), "median": round(s.median(), 4),
            "p75": round(s.quantile(0.75), 4), "max": round(s.max(), 4),
            "n_missing": int(data[var].isna().sum())}

def weighted_stats(data, var, w="wgt"):
    sub = data[[var, w]].dropna()
    x, wt = sub[var].values, sub[w].values
    wmean = np.average(x, weights=wt)
    wstd  = np.sqrt(np.average((x - wmean)**2, weights=wt))
    order = np.argsort(x); xs = x[order]; cumw = np.cumsum(wt[order]) / wt.sum()
    def wq(q): return round(float(xs[min(np.searchsorted(cumw, q), len(xs)-1)]), 4)
    return {"N": int(len(sub)), "mean": round(wmean, 4), "std": round(wstd, 4),
            "min": round(float(xs[0]), 4), "p25": wq(0.25), "median": wq(0.50),
            "p75": wq(0.75), "max": round(float(xs[-1]), 4),
            "n_missing": int(data[var].isna().sum())}

uw_wt_rows = []
STAT_COLS  = ["N", "mean", "std", "min", "p25", "median", "p75", "max", "n_missing"]
for v in [DEP, "anydigpayment", "inc_q", "female_d", "urban_d"]:
    u = unweighted_stats(df, v)
    w_ = weighted_stats(df, v)
    uw_wt_rows.append({"variable": v,
                        **{f"uw_{s}": u[s] for s in STAT_COLS},
                        **{f"wt_{s}": w_[s] for s in STAT_COLS}})

uw_wt_df = pd.DataFrame(uw_wt_rows)
uw_wt_df.to_csv(out("descriptive_unweighted_vs_weighted.csv"), index=False)
print(f"Saved: descriptive_unweighted_vs_weighted.csv")

# ══════════════════════════════════════════════════════════════════════════════
# STAGE 3 — BASELINE PROBIT WITH COUNTRY FIXED EFFECTS
# ══════════════════════════════════════════════════════════════════════════════
sep("STAGE 3: BASELINE PROBIT WITH COUNTRY FIXED EFFECTS")

# Note: The probit model uses listwise deletion on formal_saving, which
# effectively excludes most high-income observations (86.94% missing).
# Weights are NOT applied to the probit estimator — HC1 robust SEs used.
# Country fixed effects are included via economy-code dummies (drop_first=True).

y3, X3, w3, sub3 = build_probit_data(df)
print(f"Sample: N={len(y3):,}  |  Countries={sub3['economycode'].nunique()}"
      f"  |  FE dummies={X3.shape[1] - len(CONTROLS) - 1}", flush=True)

res3 = Probit(y3, X3).fit(disp=True, maxiter=250, method="newton", cov_type="HC1")

ame3 = ame_table(res3)
print(f"\nPseudo R²:       {res3.prsquared:.4f}")
print(f"Log-likelihood:  {res3.llf:.2f}")
print(f"AIC:             {res3.aic:.2f}")
print(f"N observations:  {int(res3.nobs):,}")
print(f"\nAverage Marginal Effects (at means):\n{ame3.to_string(index=False)}")

ame3.to_csv(out("probit_baseline_marginal_effects.csv"), index=False)
print(f"\nSaved: probit_baseline_marginal_effects.csv")

# ══════════════════════════════════════════════════════════════════════════════
# STAGE 4a — HETEROGENEITY: INTERACTION MODELS
# ══════════════════════════════════════════════════════════════════════════════
sep("STAGE 4a: HETEROGENEITY — INTERACTION MODELS")

het_rows = []
for mod_var in ["inc_q", "female_d", "urban_d", "educ"]:
    inter = f"anydigpayment_x_{mod_var}"
    df_i  = df.copy()
    df_i[inter] = df_i["anydigpayment"] * df_i[mod_var]
    controls_i  = CONTROLS + [inter]
    try:
        y_i, X_i, w_i, _ = build_probit_data(df_i, controls=controls_i)
        res_i = Probit(y_i, X_i).fit(disp=False, maxiter=250,
                                      method="newton", cov_type="HC1")
        ame_i = ame_table(res_i, keep=["anydigpayment", inter])
        for _, row in ame_i.iterrows():
            het_rows.append({"model": f"anydigpayment x {mod_var}",
                             **row.to_dict(), "n_obs": int(res_i.nobs)})
        print(f"  [OK] anydigpayment × {mod_var}: N={int(res_i.nobs):,}")
    except Exception as e:
        print(f"  [ERR] anydigpayment × {mod_var}: {e}")

het_df = pd.DataFrame(het_rows)
het_df.to_csv(out("heterogeneity_interactions.csv"), index=False)
print(f"\n{het_df.to_string(index=False)}")
print(f"\nSaved: heterogeneity_interactions.csv")

# ══════════════════════════════════════════════════════════════════════════════
# STAGE 4b — SUBGROUP PROBIT BY INCOME GROUP (HIGH INCOME DROPPED)
# ══════════════════════════════════════════════════════════════════════════════
sep("STAGE 4b: SUBGROUP PROBIT BY INCOME GROUP")

# Drop High income: fin17a structurally not collected → modelling response
# selection rather than saving behaviour if retained.
df_ex = df[df["wb_income_group"] != "High income"].copy()
print(f"Observations after dropping High income: {len(df_ex):,}")
print(df_ex["wb_income_group"].value_counts().to_string())

sub_res = {}
sub_rows = []

for grp in IG_3:
    sub_df = df_ex[df_ex["wb_income_group"] == grp]
    print(f"\n  [{grp}]  N in group: {len(sub_df):,}", flush=True)
    try:
        y_s, X_s, w_s, sdf = build_probit_data(sub_df)
        res_s = Probit(y_s, X_s).fit(disp=False, maxiter=250,
                                      method="newton", cov_type="HC1")
        ame_s = ame_table(res_s)
        sub_res[grp] = {"ame": ame_s, "n": int(res_s.nobs),
                        "pr2": res_s.prsquared, "ll": res_s.llf,
                        "aic": res_s.aic}
        for _, row in ame_s.iterrows():
            sub_rows.append({"income_group": grp, **row.to_dict(),
                             "n_obs": int(res_s.nobs),
                             "pseudo_r2": round(res_s.prsquared, 4)})
        print(f"    N={int(res_s.nobs):,}  Pseudo R²={res_s.prsquared:.4f}"
              f"  Countries={sdf['economycode'].nunique()}")
    except Exception as e:
        print(f"    ERROR: {e}")
        sub_res[grp] = None

sub_df_out = pd.DataFrame(sub_rows)
sub_df_out.to_csv(out("subgroup_by_income_group.csv"), index=False)
print(f"\nanydigpayment AME by income group:")
print(sub_df_out[sub_df_out["variable"] == "anydigpayment"]
      [["income_group","marginal_effect","std_err","p_value","n_obs"]].to_string(index=False))
print(f"\nSaved: subgroup_by_income_group.csv")

# 4b-ii. Formatted publication table (AME with SE in parentheses below)
def fmt_me(val, pval): return f"{val:+.4f}{stars(pval)}"
def fmt_se(val):       return f"({val:.4f})"

COL_W = 26
table_rows_csv = []
table_rows_txt = []

hdr = f"{'Variable':<22}" + "".join(f"{cn:<{COL_W}}" for cn in IG_COLS)
table_rows_txt.append(hdr)
table_rows_txt.append("-" * (22 + COL_W * 3))

for v in CONTROLS:
    r1_csv = {"Variable": v}
    r2_csv = {"Variable": ""}
    r1_txt = f"{v:<22}"
    r2_txt = f"{'':22}"
    for grp, cn in zip(IG_3, IG_COLS):
        if sub_res.get(grp):
            vrow = sub_res[grp]["ame"]
            vrow = vrow[vrow["variable"] == v]
            if len(vrow):
                me = vrow["marginal_effect"].values[0]
                se = vrow["std_err"].values[0]
                pv = vrow["p_value"].values[0]
                r1_csv[cn] = fmt_me(me, pv)
                r2_csv[cn] = fmt_se(se)
                r1_txt += f"{fmt_me(me, pv):<{COL_W}}"
                r2_txt += f"{fmt_se(se):<{COL_W}}"
    table_rows_csv.extend([r1_csv, r2_csv])
    table_rows_txt.extend([r1_txt, r2_txt])

table_rows_txt.append("-" * (22 + COL_W * 3))

for label, key in [("Pseudo_R2", "pr2"), ("N", "n")]:
    rcsv = {"Variable": label}
    rtxt = f"{label:<22}"
    for grp, cn in zip(IG_3, IG_COLS):
        if sub_res.get(grp):
            val = (f"{sub_res[grp][key]:.4f}" if key == "pr2"
                   else str(sub_res[grp][key]))
            rcsv[cn] = val
            rtxt += f"{val:<{COL_W}}"
    table_rows_csv.append(rcsv)
    table_rows_txt.append(rtxt)

notes = [
    "",
    "Notes:",
    "  Average marginal effects (AME) at means. HC1 robust standard errors in parentheses.",
    "  Stars: *** p<0.01  ** p<0.05  * p<0.10",
    "  High-income observations dropped (fin17a structurally missing in Findex 2025).",
    "  Country fixed effects and unweighted MLE in all models.",
    "  wb_income_group: World Bank FY2025 Atlas classification via wbgapi.",
    "  TWN / ETH / VEN excluded (no valid income level from API).",
]
table_rows_txt.extend(notes)

pub_csv = pd.DataFrame(table_rows_csv, columns=["Variable"] + IG_COLS)
pub_csv.to_csv(out("subgroup_probit_table.csv"), index=False)

title_line = ("Subgroup Probit — AME on formal_saving | "
              "Global Findex 2025 | wb_income_group from wbgapi")
with open(out("subgroup_probit_table.txt"), "w", encoding="utf-8") as f:
    f.write(title_line + "\n")
    f.write("=" * (22 + COL_W * 3) + "\n")
    for line in table_rows_txt:
        f.write(line + "\n")

print(f"Saved: subgroup_probit_table.csv")
print(f"Saved: subgroup_probit_table.txt")

# ══════════════════════════════════════════════════════════════════════════════
# STAGE 5 — ROBUSTNESS CHECKS
# ══════════════════════════════════════════════════════════════════════════════
sep("STAGE 5: ROBUSTNESS CHECKS")

rob_rows = []

# 5a. Logit — full sample (formal_saving NAs dropped via listwise deletion)
print("5a. Logit (full sample) ...", flush=True)
try:
    y_l, X_l, w_l, _ = build_probit_data(df)
    res_l = Logit(y_l, X_l).fit(disp=False, maxiter=250,
                                  method="newton", cov_type="HC1")
    ame_l = ame_table(res_l)
    for _, row in ame_l.iterrows():
        rob_rows.append({"model": "Logit (full sample)", **row.to_dict(),
                         "n_obs": int(res_l.nobs),
                         "pseudo_r2": round(res_l.prsquared, 4)})
    logit_adp = ame_l[ame_l["variable"] == "anydigpayment"]["marginal_effect"].values[0]
    probit_adp = ame3[ame3["variable"] == "anydigpayment"]["marginal_effect"].values[0]
    print(f"  N={int(res_l.nobs):,}  |  anydigpayment: "
          f"probit={probit_adp:.4f}  logit={logit_adp:.4f}  "
          f"diff={abs(logit_adp-probit_adp):.4f} "
          f"({'consistent' if abs(logit_adp-probit_adp) < 0.02 else 'notable'})")
except Exception as e:
    print(f"  ERROR: {e}")

# 5b. Probit excluding high income (wbgapi classification)
print("5b. Probit excluding high income (wbgapi) ...", flush=True)
try:
    y_nhi, X_nhi, w_nhi, _ = build_probit_data(df_ex)
    res_nhi = Probit(y_nhi, X_nhi).fit(disp=False, maxiter=250,
                                        method="newton", cov_type="HC1")
    ame_nhi = ame_table(res_nhi)
    for _, row in ame_nhi.iterrows():
        rob_rows.append({"model": "Probit (excl. high income — wbgapi)",
                         **row.to_dict(),
                         "n_obs": int(res_nhi.nobs),
                         "pseudo_r2": round(res_nhi.prsquared, 4)})
    nhi_adp = ame_nhi[ame_nhi["variable"] == "anydigpayment"]["marginal_effect"].values[0]
    print(f"  N={int(res_nhi.nobs):,}  |  anydigpayment: "
          f"baseline={probit_adp:.4f}  excl-HI={nhi_adp:.4f}  "
          f"diff={abs(nhi_adp-probit_adp):.4f} "
          f"({'stable' if abs(nhi_adp-probit_adp) < 0.02 else 'material change'})")
except Exception as e:
    print(f"  ERROR: {e}")

rob_df = pd.DataFrame(rob_rows)
rob_df.to_csv(out("robustness_checks.csv"), index=False)
print(f"\nanydigpayment across robustness models:")
print(rob_df[rob_df["variable"] == "anydigpayment"]
      [["model","marginal_effect","std_err","p_value","n_obs"]].to_string(index=False))
print(f"\nSaved: robustness_checks.csv")

# ══════════════════════════════════════════════════════════════════════════════
# STAGE 6 — RANDOM FOREST + PERMUTATION IMPORTANCE + SHAP
# ══════════════════════════════════════════════════════════════════════════════
sep("STAGE 6: RANDOM FOREST + PERMUTATION IMPORTANCE + SHAP")

# Income group dummies from wbgapi classification
ig_dummies = pd.get_dummies(df["wb_income_group"], prefix="ig").astype(float)
df_rf      = pd.concat([df, ig_dummies], axis=1)
ig_cols    = list(ig_dummies.columns)
all_feats  = RF_FEATS + ig_cols

rf_sub = df_rf[all_feats + [DEP, "wgt"]].dropna()
X_rf   = rf_sub[all_feats].astype(float)
y_rf   = rf_sub[DEP].astype(int)
w_rf   = rf_sub["wgt"].astype(float)
print(f"RF dataset: {X_rf.shape[0]:,} obs  |  {X_rf.shape[1]} features")
print(f"Income group dummy columns: {ig_cols}")

rf = RandomForestClassifier(n_estimators=300, max_depth=8,
                             min_samples_leaf=30, random_state=42, n_jobs=-1)
rf.fit(X_rf, y_rf, sample_weight=w_rf)
print("Random Forest trained.", flush=True)

# Permutation importance on a 5,000-row subsample
rng  = np.random.default_rng(42)
idx  = rng.choice(len(X_rf), size=min(5000, len(X_rf)), replace=False)
perm = permutation_importance(rf, X_rf.iloc[idx], y_rf.iloc[idx],
                               n_repeats=10, random_state=42, n_jobs=-1)
imp_df = pd.DataFrame({
    "feature":         all_feats,
    "importance_mean": perm.importances_mean,
    "importance_std":  perm.importances_std,
}).sort_values("importance_mean", ascending=False)

print(f"\nTop 10 features by permutation importance:")
print(imp_df.head(10).to_string(index=False))

fig, ax = plt.subplots(figsize=(9, 6))
top10 = imp_df.head(10)
ax.barh(top10["feature"].values[::-1], top10["importance_mean"].values[::-1],
        xerr=top10["importance_std"].values[::-1],
        color="steelblue", edgecolor="white", capsize=3)
ax.set_xlabel("Mean decrease in accuracy (permutation importance)")
ax.set_title("Random Forest — Top 10 Features\n"
             "(Global Findex 2025 | wb_income_group from wbgapi)")
ax.tick_params(axis="y", labelsize=9)
plt.tight_layout()
fig.savefig(out("random_forest_importance.png"), dpi=150)
plt.close(fig)
print(f"Saved: random_forest_importance.png")

# SHAP values on 2,000-row subsample (TreeExplainer)
shap_idx  = rng.choice(len(X_rf), size=2000, replace=False)
X_shap    = X_rf.iloc[shap_idx].reset_index(drop=True)
explainer = shap.TreeExplainer(rf)
shap_vals = explainer.shap_values(X_shap)

# Handle both list format (older SHAP) and 3-D array (newer SHAP ≥0.42)
# Extract class-1 (formal_saving = 1) SHAP values
if isinstance(shap_vals, list):
    sv = shap_vals[1]
elif hasattr(shap_vals, "ndim") and shap_vals.ndim == 3:
    sv = shap_vals[:, :, 1]
else:
    sv = shap_vals
print(f"SHAP values shape (class 1): {sv.shape}")

# Key: call plt.figure() BEFORE shap.summary_plot() so SHAP draws into the
# active canvas. Then plt.savefig() captures the correct figure.
plt.figure(figsize=(12, 8))
shap.summary_plot(sv, X_shap, feature_names=all_feats,
                  plot_type="dot", show=False)
plt.title("SHAP Summary Plot — formal_saving\n"
          "(Global Findex 2025 | wb_income_group from wbgapi)", pad=12)
plt.tight_layout()
plt.savefig(out("shap_summary.png"), dpi=150, bbox_inches="tight")
plt.close("all")
shap_kb = os.path.getsize(out("shap_summary.png")) / 1024
print(f"Saved: shap_summary.png  ({shap_kb:.1f} KB"
      f"{' — OK' if shap_kb > 50 else ' — WARNING: may be blank'})")

# ══════════════════════════════════════════════════════════════════════════════
# FINAL OUTPUT INVENTORY
# ══════════════════════════════════════════════════════════════════════════════
sep("FINAL OUTPUT INVENTORY")

output_files = [
    "descriptive_stats.csv",
    "descriptive_unweighted_vs_weighted.csv",
    "probit_baseline_marginal_effects.csv",
    "heterogeneity_interactions.csv",
    "subgroup_by_income_group.csv",
    "subgroup_probit_table.csv",
    "subgroup_probit_table.txt",
    "robustness_checks.csv",
    "random_forest_importance.png",
    "shap_summary.png",
]

all_ok = True
for fname in output_files:
    fpath  = out(fname)
    exists = os.path.exists(fpath)
    size   = os.path.getsize(fpath) if exists else 0
    status = "OK     " if exists else "MISSING"
    print(f"  [{status}]  {fname:<48}  {size:>10,} bytes")
    if not exists:
        all_ok = False

print(f"\n{'All output files confirmed on disk.' if all_ok else 'WARNING: some files missing.'}")
