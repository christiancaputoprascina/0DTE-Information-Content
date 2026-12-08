"""Step 14: robustness of the daily design and the ex ante Mincer-Zarnowitz regressions (Tables 5.3
and 5.4, Figures 5.1-5.3 of the thesis).

Part 1: influence analysis (Cook's distance, DFBETA, leave-one-out) and estimates by subsample.
Part 2: subsamples by volatility regime, and realized variance at 5 minutes.
Part 3: diagnostics of B-short (H3) in levels with the 5-minute variance.
Part 4: FOMC and CPI days.
Part 5: session means of gamma on 1, 5, 15 and 30-minute grids.
Part 6: ex ante Mincer-Zarnowitz and on MFIV^ses, the RV/MFIV log ratio, and the comparison with
the values printed in the thesis.
In the outputs, A5 and A6 are A3 and A5 of the thesis.

Input:  CBOE/Data/ (07_daily_panel, 13_daily_regressions, 05_spx_minute_bars, 04_gamma_herfindahl)
Output: CBOE/Data/14_daily_mz_robustness/
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import OLSInfluence

from common import (CPI_DATES, DATA_DIR, FOMC_DATES, N_APRIL_SESSIONS, YEAR as _YEAR,
                    clean_date_series, make_log_column, nw_lag_length, output_dir,
                    path, require, safe_write_csv, to_numeric_col)

YEAR = str(_YEAR)  # "2025": the dates are filtered by this prefix

OUTPUT_FOLDER = "14_daily_mz_robustness"
OUTPUT_DIR = output_dir(OUTPUT_FOLDER)

PANEL_FILE = DATA_DIR / "07_daily_panel" / "07_daily_regression_panel_2025.csv"
# Baseline results, from part 1 of 13_Daily_regressions.py.
BASELINE_RESULTS_FILE = DATA_DIR / "13_daily_regressions" / "13_daily_regression_results_2025.csv"
SPX_DIR = DATA_DIR / "05_spx_minute_bars"
SPX_FILE_PATTERN = "05_SPX_{:02d}_RV.csv"


# Part 1: influence analysis.
#
# Two questions. Does the rejection of unbiasedness on MFIV_session_t rest on the April days? Does
# the opposite sign of H_VOL in levels and in logs survive when the most influential days are left
# out? In levels the days with high variance weigh more.
OUT_INFLUENCE = OUTPUT_DIR / "14_influence_diagnostics_by_day_2025.csv"
OUT_SUBSAMPLE = OUTPUT_DIR / "14_coefficients_by_subsample_2025.csv"
OUT_MZ_SUBSAMPLE = OUTPUT_DIR / "14_mincer_zarnowitz_by_subsample_2025.csv"
OUT_LOO = OUTPUT_DIR / "14_leave_one_out_range_2025.csv"

# Subsamples to compare with the full sample.
SUBSAMPLES = [
    ("full", []),
    ("no_0407_0409", ["2025-04-07", "2025-04-09"]),
    ("no_april", None),  # None = all of April, found at run time
    ("no_top5_cook", "COOK5"),  # the 5 days with the highest Cook's distance, for each specification
]


def cook_threshold(n: int, k: int) -> float:
    """The usual threshold for Cook's distance, 4/n (k is not used)."""
    return 4.0 / float(n)


def load_panel_influence() -> pd.DataFrame:
    """The daily panel for part 1: the days of the year in date order, the RV, MFIV and gamma
    columns as numbers, and the logs of the variance columns. Stops if the file or a column is
    missing.
    """
    # Read the panel and keep the days of the year, in date order.
    if not PANEL_FILE.exists():
        raise FileNotFoundError(f"Panel not found:\n{PANEL_FILE}")

    df = pd.read_csv(PANEL_FILE, dtype=str, keep_default_na=False)
    df["quote_date"] = clean_date_series(df["quote_date"])

    df = df[
        df["quote_date"].notna()
        & df["quote_date"].astype(str).str.startswith(YEAR)
    ].copy()

    df["_date_dt"] = pd.to_datetime(df["quote_date"], errors="coerce")
    df = df.sort_values("_date_dt").drop(columns=["_date_dt"]).reset_index(drop=True)

    # The columns used here, as numbers, plus the logs of the variance columns.
    numeric = [
        "RV_t", "MFIV_t", "MFIV_ann_t", "MFIV_session_t", "MFIV_0931",
        "RV_lag1", "SpotRV_open", "FwdRV_short", "FwdRV_full",
        "H_OI_t", "H_VOL_t", "H_OI_t_indep", "H_VOL_t_indep",
    ]

    missing = [c for c in numeric if c not in df.columns]

    if missing:
        raise ValueError(f"Columns missing from the panel: {missing}")

    for col in numeric:
        df[col] = to_numeric_col(df, col)

    for col in ["RV_t", "MFIV_t", "MFIV_ann_t", "MFIV_session_t",
                "MFIV_0931", "RV_lag1", "SpotRV_open",
                "FwdRV_short", "FwdRV_full"]:
        make_log_column(df, col, f"log_{col}")

    return df


def specs_to_check():
    """The six specifications of part 1, each with the coefficient to watch (focus): the
    Mincer-Zarnowitz regression on MFIV_session_t, and A6_ses and A5, in levels and in logs.
    """
    return [
        # The unbiasedness test.
        {"name": "MZ_ses", "form": "levels",
         "dep": "RV_t", "reg": ["MFIV_session_t"], "focus": "MFIV_session_t"},
        {"name": "MZ_ses", "form": "log",
         "dep": "log_RV_t", "reg": ["log_MFIV_session_t"],
         "focus": "log_MFIV_session_t"},

        # The opposite sign of the gamma coefficients.
        {"name": "A6_ses", "form": "levels", "dep": "RV_t",
         "reg": ["MFIV_session_t", "RV_lag1", "H_OI_t", "H_VOL_t"],
         "focus": "H_VOL_t"},
        {"name": "A6_ses", "form": "log", "dep": "log_RV_t",
         "reg": ["log_MFIV_session_t", "log_RV_lag1", "H_OI_t", "H_VOL_t"],
         "focus": "H_VOL_t"},
        {"name": "A5", "form": "levels", "dep": "RV_t",
         "reg": ["MFIV_t", "RV_lag1", "H_OI_t"], "focus": "H_OI_t"},
        {"name": "A5", "form": "log", "dep": "log_RV_t",
         "reg": ["log_MFIV_t", "log_RV_lag1", "H_OI_t"], "focus": "H_OI_t"},
    ]


def prepare(df, spec):
    """The date, the dependent variable and the regressors of a specification, on the rows where
    they are all finite.
    """
    cols = [spec["dep"]] + spec["reg"]
    w = df[["quote_date"] + cols].dropna(subset=cols).copy()

    for c in cols:
        w = w[np.isfinite(w[c])]

    return w.reset_index(drop=True)


def fit_hac(w, spec):
    """OLS with Newey-West (HAC) errors on the prepared rows. Returns the fit and the lag."""
    y = w[spec["dep"]].astype(float)
    X = sm.add_constant(w[spec["reg"]].astype(float), has_constant="add")
    L = nw_lag_length(len(w))
    return sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": L}, use_t=True), L


def influence_for_spec(w, spec) -> pd.DataFrame:
    """One row per day: Cook's distance and the threshold, DFBETA of the focus coefficient,
    leverage and the studentized residual. Sorted from the largest Cook's distance down.
    """
    y = w[spec["dep"]].astype(float)
    X = sm.add_constant(w[spec["reg"]].astype(float), has_constant="add")

    # Influence is measured on plain OLS: Cook's distance and DFBETA are defined on the OLS
    # variance, not on the HAC one.
    ols = sm.OLS(y, X).fit()
    infl = ols.get_influence()

    n = len(w)
    k = X.shape[1]

    cooks = infl.cooks_distance[0]
    dfb = infl.dfbetas

    focus_idx = list(X.columns).index(spec["focus"])

    out = pd.DataFrame({
        "specification": spec["name"],
        "form": spec["form"],
        "focus_term": spec["focus"],
        "quote_date": w["quote_date"].values,
        "cooks_distance": cooks,
        "cook_threshold": cook_threshold(n, k),
        "above_threshold": (cooks > cook_threshold(n, k)).astype(int),
        "dfbeta_focus": dfb[:, focus_idx],
        "leverage": infl.hat_matrix_diag,
        "student_resid": infl.resid_studentized_external,
    })

    return out.sort_values("cooks_distance", ascending=False).reset_index(drop=True)


def leave_one_out_range(w, spec) -> dict:
    """Range of the focus coefficient when the days are left out one at a time: lowest and highest
    value, range in per cent of the full-sample coefficient, sign flips, and the days that give the
    two extremes.
    """
    base, _ = fit_hac(w, spec)
    b0 = float(base.params[spec["focus"]])

    # Re-estimate without each day in turn.
    vals = []

    for i in range(len(w)):
        sub = w.drop(index=i)
        f, _ = fit_hac(sub.reset_index(drop=True), spec)
        vals.append(float(f.params[spec["focus"]]))

    vals = np.array(vals)

    return {
        "specification": spec["name"],
        "form": spec["form"],
        "focus_term": spec["focus"],
        "coef_full": b0,
        "loo_min": float(vals.min()),
        "loo_max": float(vals.max()),
        "loo_range_pct_of_full": float(
            100.0 * (vals.max() - vals.min()) / abs(b0)) if b0 != 0 else np.nan,
        "loo_sign_flips": int(((vals > 0) != (b0 > 0)).sum()),
        "worst_day_min": str(w["quote_date"].iloc[int(vals.argmin())]),
        "worst_day_max": str(w["quote_date"].iloc[int(vals.argmax())]),
    }


def resolve_subsample(name, spec_dates, panel, influence_df, spec):
    """The days to leave out for one subsample: none, the given dates, every April session, or the
    five days with the highest Cook's distance for that specification.
    """
    if spec_dates == []:
        return []

    # None stands for every April session.
    if spec_dates is None:
        return [d for d in panel["quote_date"].unique()
                if str(d).startswith("2025-04")]

    # COOK5: the five days with the highest Cook's distance in this specification.
    if spec_dates == "COOK5":
        sub = influence_df[
            (influence_df["specification"] == spec["name"])
            & (influence_df["form"] == spec["form"])
        ]
        return sub.nlargest(5, "cooks_distance")["quote_date"].astype(str).tolist()

    return spec_dates


def daily_influence():
    """Part 1: influence diagnostics and leave-one-out for each specification, then the estimates
    and the Mincer-Zarnowitz test on each subsample. Writes four files and prints the results.
    """
    print("=" * 130)
    print("INFLUENCE ANALYSIS ON THE RE-ESTIMATED MODELS")
    print("=" * 130)
    print(f"Panel:          {PANEL_FILE}")
    print(f"Output:         {OUTPUT_DIR}")
    print("=" * 130)

    # Influence diagnostics and leave-one-out range for each specification.
    panel = load_panel_influence()
    print(f"Days: {len(panel)}")

    specs = specs_to_check()

    influence_frames = []
    loo_rows = []

    print()
    print("Influence diagnostics and leave-one-out...")

    for spec in specs:
        w = prepare(panel, spec)
        print(f"  {spec['name']:8s} {spec['form']:7s} focus={spec['focus']:20s} n={len(w)}",
              flush=True)

        influence_frames.append(influence_for_spec(w, spec))
        loo_rows.append(leave_one_out_range(w, spec))

    influence = pd.concat(influence_frames, ignore_index=True)
    loo = pd.DataFrame(loo_rows)

    safe_write_csv(influence, OUT_INFLUENCE)
    safe_write_csv(loo, OUT_LOO)

    # Re-estimate each specification on each subsample.
    print()
    print("Estimating by subsample...")

    sub_rows = []
    mz_rows = []

    for spec in specs:
        w_full = prepare(panel, spec)

        for name, spec_dates in SUBSAMPLES:
            drop = resolve_subsample(name, spec_dates, panel, influence, spec)
            w = w_full[~w_full["quote_date"].isin(drop)].reset_index(drop=True)

            # Skip a subsample with too few days for the regressors.
            if len(w) < len(spec["reg"]) + 5:
                continue

            f, L = fit_hac(w, spec)

            sub_rows.append({
                "specification": spec["name"],
                "form": spec["form"],
                "subsample": name,
                "n_dropped": len(drop),
                "n": len(w),
                "focus_term": spec["focus"],
                "coef": float(f.params[spec["focus"]]),
                "se_nw": float(f.bse[spec["focus"]]),
                "t_stat": float(f.tvalues[spec["focus"]]),
                "p_value": float(f.pvalues[spec["focus"]]),
                "r_squared": float(f.rsquared),
                "nw_lag_L": L,
            })

            # The unbiasedness test, only on the Mincer-Zarnowitz specifications. What gets read is
            # the fitted value at the mean of the regressor against the regressor itself (and, in
            # logs, their ratio).
            if spec["name"] == "MZ_ses":
                reg = spec["reg"][0]
                test = f.f_test(f"const = 0, {reg} = 1")
                xbar = float(w[reg].mean())
                fit_at_mean = float(f.params["const"] + f.params[reg] * xbar)

                mz_rows.append({
                    "form": spec["form"],
                    "subsample": name,
                    "n_dropped": len(drop),
                    "n": len(w),
                    "a": float(f.params["const"]),
                    "b": float(f.params[reg]),
                    "se_b": float(f.bse[reg]),
                    "t_b_vs_1": float((f.params[reg] - 1.0) / f.bse[reg]),
                    "F_joint": float(np.squeeze(test.fvalue)),
                    "p_joint": float(np.squeeze(test.pvalue)),
                    "rejected_at_5pct": int(float(np.squeeze(test.pvalue)) < 0.05),
                    "gap_at_mean": fit_at_mean - xbar,
                    "ratio_RV_over_MFIV": float(np.exp(fit_at_mean - xbar))
                        if spec["form"] == "log" else np.nan,
                })

    # Write the estimates by subsample.
    subsample = pd.DataFrame(sub_rows)
    mz = pd.DataFrame(mz_rows)

    safe_write_csv(subsample, OUT_SUBSAMPLE)
    safe_write_csv(mz, OUT_MZ_SUBSAMPLE)

    # Results on screen: the five most influential days of each specification, the leave-one-out
    # ranges, the estimates and the tests by subsample.
    print()
    print("=" * 130)
    print("1. THE MOST INFLUENTIAL DAYS, BY SPECIFICATION")
    print("=" * 130)

    for spec in specs:
        sub = influence[
            (influence["specification"] == spec["name"])
            & (influence["form"] == spec["form"])
        ].head(5)

        print()
        print(f"{spec['name']} {spec['form']}, focus {spec['focus']}  "
              f"(Cook threshold {sub['cook_threshold'].iloc[0]:.4f})")
        print(sub[["quote_date", "cooks_distance", "dfbeta_focus",
                   "leverage", "student_resid"]].to_string(index=False))

    print()
    print("=" * 130)
    print("2. LEAVE-ONE-OUT: HOW FAR THE COEFFICIENT MOVES")
    print("=" * 130)
    print(loo.to_string(index=False))
    print()
    print("loo_sign_flips > 0 means that THERE IS a single day whose")
    print("removal changes the sign of the coefficient. A result that depends on")
    print("one day is not a result.")

    print()
    print("=" * 130)
    print("3. COEFFICIENTS BY SUBSAMPLE")
    print("=" * 130)

    for spec in specs:
        sub = subsample[
            (subsample["specification"] == spec["name"])
            & (subsample["form"] == spec["form"])
        ]

        if sub.empty:
            continue

        print()
        print(f"{spec['name']} {spec['form']}, focus {spec['focus']}")
        print(sub[["subsample", "n_dropped", "n", "coef", "se_nw",
                   "t_stat", "p_value", "r_squared"]].to_string(index=False))

    print()
    print("=" * 130)
    print("4. UNBIASEDNESS TEST BY SUBSAMPLE")
    print("=" * 130)
    print(mz.to_string(index=False))
    print()
    print("If the rejection survives every subsample, it is real.")
    print("If it goes away without April, it is April.")

    print()
    print("=" * 130)
    print(f"Output: {OUT_INFLUENCE.name}, {OUT_LOO.name}, "
          f"{OUT_SUBSAMPLE.name}, {OUT_MZ_SUBSAMPLE.name}")
    print("=" * 130)


# Functions and constants shared by parts 2-6.
#
# build_specifications() and estimate_one_spec() are the same as in part 1 of
# 13_Daily_regressions.py: in parts 2-5 only the sample or the variable changes.
#
# The variance columns that parts 2 and 3 rebuild from the SPX series.
RV_COLS = ["RV_t", "RV_lag1", "SpotRV_open", "FwdRV_short", "FwdRV_full"]

# Columns read from the panel, and those taken in logs.
NEEDED = ["RV_t", "MFIV_t", "MFIV_0931", "RV_lag1", "SpotRV_open", "FwdRV_short",
          "FwdRV_full", "H_OI_t", "H_VOL_t", "H_OI_t_indep", "H_VOL_t_indep",
          "MFIV_ann_t", "MFIV_ann_0931", "MFIV_session_t", "tau_open"]

LOG_VARS = ["RV_t", "MFIV_t", "RV_lag1", "MFIV_0931", "SpotRV_open", "FwdRV_short",
            "FwdRV_full", "MFIV_ann_t", "MFIV_ann_0931", "MFIV_session_t"]

# Regimes: terciles of the mean RV of the previous five sessions. RV_K is the sampling interval of
# the robustness variance, in minutes.
REGIME_WINDOW = 5
REGIME_LABELS = ["calmo", "intermedio", "agitato"]
RV_K = 5

# Session and opening window in minutes after midnight: 09:31, 10:00, 16:00.
SESSION_START = 9 * 60 + 31
OPEN_WINDOW_END = 10 * 60
SESSION_END = 16 * 60

# Relative tolerance of the reproduction checks.
REPRO_TOL = 1e-9


def build_specifications():
    """The 28 specifications of part 1 of 13_Daily_regressions.py."""
    specs = []

    # On MFIV_session_t (= MFIV_ann_t * tau_open) the Mincer-Zarnowitz benchmark is (0, 1) in both
    # forms: A1_ses and A2_ses are the reference for the unbiasedness test.
    specs.append({"specification": "A1_ses", "form": "levels", "gamma_source": "NA",
                  "dependent": "RV_t", "regressors": ["MFIV_session_t"]})

    specs.append({"specification": "A2_ses", "form": "levels", "gamma_source": "NA",
                  "dependent": "RV_t", "regressors": ["MFIV_session_t", "RV_lag1"]})

    specs.append({"specification": "A6_ses", "form": "levels", "gamma_source": "CBOE",
                  "dependent": "RV_t",
                  "regressors": ["MFIV_session_t", "RV_lag1", "H_OI_t", "H_VOL_t"]})

    specs.append({"specification": "A1_ses", "form": "log", "gamma_source": "NA",
                  "dependent": "log_RV_t", "regressors": ["log_MFIV_session_t"]})

    specs.append({"specification": "A2_ses", "form": "log", "gamma_source": "NA",
                  "dependent": "log_RV_t",
                  "regressors": ["log_MFIV_session_t", "log_RV_lag1"]})

    specs.append({"specification": "A6_ses", "form": "log", "gamma_source": "CBOE",
                  "dependent": "log_RV_t",
                  "regressors": ["log_MFIV_session_t", "log_RV_lag1",
                                 "H_OI_t", "H_VOL_t"]})

    # MFIV_ann_t (session mean of mfiv/tau) does not depend on the time left and is not used for
    # the unbiasedness test: in levels the reference slope is the length of the session in years,
    # in logs the reference intercept is not zero.
    specs.append({"specification": "A1_ann", "form": "levels", "gamma_source": "NA",
                  "dependent": "RV_t", "regressors": ["MFIV_ann_t"]})

    specs.append({"specification": "A2_ann", "form": "levels", "gamma_source": "NA",
                  "dependent": "RV_t", "regressors": ["MFIV_ann_t", "RV_lag1"]})

    specs.append({"specification": "A6_ann", "form": "levels", "gamma_source": "CBOE",
                  "dependent": "RV_t",
                  "regressors": ["MFIV_ann_t", "RV_lag1", "H_OI_t", "H_VOL_t"]})

    specs.append({"specification": "A1_ann", "form": "log", "gamma_source": "NA",
                  "dependent": "log_RV_t", "regressors": ["log_MFIV_ann_t"]})

    specs.append({"specification": "A2_ann", "form": "log", "gamma_source": "NA",
                  "dependent": "log_RV_t",
                  "regressors": ["log_MFIV_ann_t", "log_RV_lag1"]})

    specs.append({"specification": "A6_ann", "form": "log", "gamma_source": "CBOE",
                  "dependent": "log_RV_t",
                  "regressors": ["log_MFIV_ann_t", "log_RV_lag1", "H_OI_t", "H_VOL_t"]})

    # On MFIV_t the expected slope is about 1.935, not 1: MFIV_t is the session mean of the
    # remaining variance, not the variance of the whole session.
    specs.append({"specification": "A1", "form": "levels", "gamma_source": "NA",
                  "dependent": "RV_t", "regressors": ["MFIV_t"]})

    specs.append({"specification": "A2", "form": "levels", "gamma_source": "NA",
                  "dependent": "RV_t", "regressors": ["MFIV_t", "RV_lag1"]})

    specs.append({"specification": "A5", "form": "levels", "gamma_source": "CBOE",
                  "dependent": "RV_t", "regressors": ["MFIV_t", "RV_lag1", "H_OI_t"]})

    specs.append({"specification": "A5", "form": "levels", "gamma_source": "indep",
                  "dependent": "RV_t", "regressors": ["MFIV_t", "RV_lag1", "H_OI_t_indep"]})

    specs.append({"specification": "A6", "form": "levels", "gamma_source": "CBOE",
                  "dependent": "RV_t",
                  "regressors": ["MFIV_t", "RV_lag1", "H_OI_t", "H_VOL_t"]})

    specs.append({"specification": "A6", "form": "levels", "gamma_source": "indep",
                  "dependent": "RV_t",
                  "regressors": ["MFIV_t", "RV_lag1", "H_OI_t_indep", "H_VOL_t_indep"]})

    specs.append({"specification": "B-short", "form": "levels", "gamma_source": "NA",
                  "dependent": "FwdRV_short",
                  "regressors": ["MFIV_0931", "SpotRV_open", "RV_lag1"]})

    # FwdRV_full equals RV_t: B-full has the same dependent variable as A and changes only the
    # regressor (the 09:31 snapshot instead of the session mean).
    specs.append({"specification": "B-full", "form": "levels", "gamma_source": "NA",
                  "dependent": "FwdRV_full",
                  "regressors": ["MFIV_0931", "SpotRV_open", "RV_lag1"]})

    # The same specifications on MFIV_t, and the B design, in logs.
    specs.append({"specification": "A1", "form": "log", "gamma_source": "NA",
                  "dependent": "log_RV_t", "regressors": ["log_MFIV_t"]})

    specs.append({"specification": "A2", "form": "log", "gamma_source": "NA",
                  "dependent": "log_RV_t", "regressors": ["log_MFIV_t", "log_RV_lag1"]})

    specs.append({"specification": "A5", "form": "log", "gamma_source": "CBOE",
                  "dependent": "log_RV_t",
                  "regressors": ["log_MFIV_t", "log_RV_lag1", "H_OI_t"]})

    specs.append({"specification": "A5", "form": "log", "gamma_source": "indep",
                  "dependent": "log_RV_t",
                  "regressors": ["log_MFIV_t", "log_RV_lag1", "H_OI_t_indep"]})

    specs.append({"specification": "A6", "form": "log", "gamma_source": "CBOE",
                  "dependent": "log_RV_t",
                  "regressors": ["log_MFIV_t", "log_RV_lag1", "H_OI_t", "H_VOL_t"]})

    specs.append({"specification": "A6", "form": "log", "gamma_source": "indep",
                  "dependent": "log_RV_t",
                  "regressors": ["log_MFIV_t", "log_RV_lag1",
                                 "H_OI_t_indep", "H_VOL_t_indep"]})

    specs.append({"specification": "B-short", "form": "log", "gamma_source": "NA",
                  "dependent": "log_FwdRV_short",
                  "regressors": ["log_MFIV_0931", "log_SpotRV_open", "log_RV_lag1"]})

    specs.append({"specification": "B-full", "form": "log", "gamma_source": "NA",
                  "dependent": "log_FwdRV_full",
                  "regressors": ["log_MFIV_0931", "log_SpotRV_open", "log_RV_lag1"]})

    return specs


def estimate_one_spec(df: pd.DataFrame, spec: dict):
    """OLS of one specification on the rows where every variable is finite, with Newey-West errors
    (lag from the number of rows). Returns one row per term and a summary of the specification.
    """
    dependent = spec["dependent"]
    regressors = spec["regressors"]

    required = [dependent] + regressors

    # Rows where the dependent variable and every regressor are finite.
    work = df[["quote_date"] + required].copy()

    for col in required:
        work[col] = pd.to_numeric(work[col], errors="coerce")

    work = work.dropna(subset=required).copy()
    work = work[np.isfinite(work[dependent])].copy()

    for col in regressors:
        work = work[np.isfinite(work[col])].copy()

    T = int(len(work))

    if T <= len(regressors) + 1:
        raise ValueError(
            f"Too few observations for {spec['specification']} {spec['form']} "
            f"{spec['gamma_source']}: n={T}, regressors={regressors}"
        )

    # OLS with Newey-West (HAC) errors.
    L = nw_lag_length(T)

    y = work[dependent].astype(float)
    X = work[regressors].astype(float)
    X = sm.add_constant(X, has_constant="add")

    fitted = sm.OLS(y, X).fit(
        cov_type="HAC", cov_kwds={"maxlags": L}, use_t=True,
    )

    # One row per term, and a summary of the specification.
    rows = []

    for term in fitted.params.index:
        rows.append({
            "specification": spec["specification"],
            "form": spec["form"],
            "gamma_source": spec["gamma_source"],
            "term": term,
            "coef": float(fitted.params[term]),
            "se_nw": float(fitted.bse[term]),
            "t_stat": float(fitted.tvalues[term]),
            "p_value": float(fitted.pvalues[term]),
            "r_squared": float(fitted.rsquared),
            "adj_r_squared": float(fitted.rsquared_adj),
            "n": T,
            "nw_lag_L": L,
        })

    spec_summary = {
        "specification": spec["specification"],
        "form": spec["form"],
        "gamma_source": spec["gamma_source"],
        "dependent": dependent,
        "regressors": ";".join(regressors),
        "n": T,
        "k_including_intercept": len(regressors) + 1,
        "nw_lag_L": L,
        "first_date_used": work["quote_date"].iloc[0],
        "last_date_used": work["quote_date"].iloc[-1],
    }

    return pd.DataFrame(rows), spec_summary


def load_panel() -> pd.DataFrame:
    """The panel for parts 2 and 3, without logs: the days of the year in date order, with the
    NEEDED columns as numbers. Stops if the file or a column is missing.
    """
    if not PANEL_FILE.exists():
        raise FileNotFoundError(f"Panel not found:\n{PANEL_FILE}")
    df = pd.read_csv(PANEL_FILE, dtype=str, keep_default_na=False)
    df["quote_date"] = clean_date_series(df["quote_date"])
    df = df[df["quote_date"].notna() & df["quote_date"].astype(str).str.startswith(YEAR)].copy()
    df = df.sort_values("quote_date").reset_index(drop=True)
    miss = [c for c in NEEDED if c not in df.columns]
    if miss:
        raise ValueError(f"Columns missing from the panel: {miss}")
    for c in NEEDED:
        df[c] = to_numeric_col(df, c)
    return df


def load_panel_logs() -> pd.DataFrame:
    """The panel for parts 4 and 5: as load_panel, plus the logs of LOG_VARS."""
    df = pd.read_csv(PANEL_FILE, dtype=str, keep_default_na=False)
    df["quote_date"] = clean_date_series(df["quote_date"])
    df = df[df["quote_date"].notna() & df["quote_date"].astype(str).str.startswith(YEAR)].copy()
    df = df.sort_values("quote_date").reset_index(drop=True)
    miss = [c for c in NEEDED if c not in df.columns]
    if miss:
        raise ValueError(f"Columns missing from the panel: {miss}")
    for c in NEEDED:
        df[c] = to_numeric_col(df, c)
    for c in LOG_VARS:
        make_log_column(df, c, f"log_{c}")
    return df


def add_logs(df: pd.DataFrame, cols) -> pd.DataFrame:
    """A copy of df with the log of each column in cols, as log_<column>."""
    out = df.copy()
    for c in cols:
        make_log_column(out, c, f"log_{c}")
    return out


def run_specs(df: pd.DataFrame, specs, sample_label: str) -> pd.DataFrame:
    """Estimate every specification on df and label the rows with the sample."""
    frames = []
    for s in specs:
        r, _ = estimate_one_spec(df, s)
        r["sample"] = sample_label
        frames.append(r)
    return pd.concat(frames, ignore_index=True)


def substitute(specs, mapping):
    """The specifications with their variables renamed through mapping (names not in mapping stay
    as they are).
    """
    out = []
    for s in specs:
        t = dict(s)
        t["dependent"] = mapping.get(s["dependent"], s["dependent"])
        t["regressors"] = [mapping.get(x, x) for x in s["regressors"]]
        out.append(t)
    return out


def mincer_zarnowitz(df: pd.DataFrame, dep: str, reg: str):
    """Mincer-Zarnowitz regression of dep on reg with Newey-West errors: n, slope and its error,
    the joint F test of intercept 0 and slope 1, and, in logs, the RV/MFIV ratio at the mean of the
    regressor.
    """
    # Rows where both variables are finite, then OLS with Newey-West errors.
    w = df[[dep, reg]].apply(pd.to_numeric, errors="coerce").dropna()
    w = w[np.isfinite(w).all(axis=1)]
    y = w[dep].astype(float)
    X = sm.add_constant(w[reg].astype(float), has_constant="add")
    L = nw_lag_length(len(w))
    f = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": L}, use_t=True)
    # Joint test of intercept 0 and slope 1, and the fitted value at the mean of the regressor.
    test = f.f_test(f"const = 0, {reg} = 1")
    xbar = float(w[reg].mean())
    fit_mean = float(f.params["const"] + f.params[reg] * xbar)
    return {"n": len(w), "slope": float(f.params[reg]), "se_slope": float(f.bse[reg]),
            "F": float(np.squeeze(test.fvalue)), "p_F": float(np.squeeze(test.pvalue)),
            "ratio_at_mean": float(np.exp(fit_mean - xbar)) if dep.startswith("log_") else np.nan}


# Variance windows rebuilt from the SPX series.
def load_spx() -> pd.DataFrame:
    """One-minute SPX closes of the twelve monthly files of step 05, with the date and the minute
    of the day. Stops if a month is missing.
    """
    frames = []
    for m in range(1, 13):
        f = SPX_DIR / SPX_FILE_PATTERN.format(m)
        if not f.exists():
            raise FileNotFoundError(f"File SPX mancante:\n{f}")
        frames.append(pd.read_csv(f, usecols=["Underlying", "Date", "time", "close"]))
    d = pd.concat(frames, ignore_index=True)
    d = d[d["Underlying"].astype(str).str.strip() == "SPX"].copy()
    parts = d["time"].astype(str).str.strip().str.split(":", expand=True)
    return pd.DataFrame({
        "date": pd.to_datetime(d["Date"]).dt.strftime("%Y-%m-%d"),
        "minute": parts[0].astype(int) * 60 + parts[1].astype(int),
        "close": pd.to_numeric(d["close"], errors="coerce"),
    })


def window_rv(lp: np.ndarray, k: int) -> float:
    """Variance over a window of log prices: with k = 1 the sum of the squared one-minute returns;
    otherwise the mean, over the k possible starting points, of the sum of the squared k-minute
    returns, with the first and last point of the window always included.
    """
    n = len(lp)
    if n < 2:
        return np.nan
    if k == 1:
        return float(np.sum(np.diff(lp) ** 2))
    vals = []
    for o in range(k):
        pts = np.unique(np.concatenate(([0], np.arange(o, n, k), [n - 1])))
        vals.append(float(np.sum(np.diff(lp[pts]) ** 2)))
    return float(np.mean(vals))


def build_windows(spx: pd.DataFrame, k: int) -> pd.DataFrame:
    """For each day, the variance of the whole session, of 09:31-10:00 and of 10:00 to the close,
    with k-minute returns. Missing minutes take the last close.
    """
    # Minutes of the session with a positive close.
    spx = spx[(spx["minute"] >= SESSION_START) & (spx["minute"] <= SESSION_END)
              & (spx["close"] > 0)]
    rows = []
    # Day by day: a close for every minute from 09:31 to the last bar (gaps take the previous
    # close), then the three windows. 10:00 closes the opening window and opens the one after it.
    for date, g in spx.groupby("date", sort=True):
        g = g.sort_values("minute")
        last = int(g["minute"].max())
        s = g.set_index("minute")["close"].reindex(range(SESSION_START, last + 1)).ffill()
        lp = np.log(s.to_numpy())
        i10 = OPEN_WINDOW_END - SESSION_START
        rows.append({
            "quote_date": date,
            "RV_full": window_rv(lp, k),
            "RV_open": window_rv(lp[: i10 + 1], k),
            "RV_after10": window_rv(lp[i10:], k),
        })
    return pd.DataFrame(rows)


def attach_rv(panel: pd.DataFrame, w: pd.DataFrame, suffix: str) -> pd.DataFrame:
    """Merge the windows into the panel as the RV columns with a suffix: RV_t and FwdRV_full =
    whole session; SpotRV_open = 09:31-10:00; FwdRV_short = 10:00 to the close; RV_lag1 = RV_t of
    the previous session of the panel.
    """
    out = panel.merge(w, on="quote_date", how="left", validate="one_to_one")
    out[f"RV_t{suffix}"] = out["RV_full"]
    out[f"FwdRV_full{suffix}"] = out["RV_full"]
    out[f"SpotRV_open{suffix}"] = out["RV_open"]
    out[f"FwdRV_short{suffix}"] = out["RV_after10"]
    out[f"RV_lag1{suffix}"] = out[f"RV_t{suffix}"].shift(1)
    return out.drop(columns=["RV_full", "RV_open", "RV_after10"])


# Part 2: volatility regimes and 5-minute variance.
#
# Regime: tercile of the mean RV of the five previous sessions (the weekly component of the HAR
# model of Corsi, 2009), known before the open; the first five sessions have no regime. Within a
# tercile, consecutive rows can be days far apart: Newey-West is applied to the subsample in time
# order, with the lag set by its size.
#
# 5-minute variance: every RV variable rebuilt at 5 minutes (mean over every starting point),
# because at one minute the lag of the index makes it too low; the one-minute measure stays the
# main one.
#
# Checks before the results: (a) the 28 specifications reproduce the baseline; (b) the windows
# rebuilt at one minute reproduce the panel, otherwise the 5-minute estimate is skipped; (c) with
# those windows the specifications give back the baseline.
STEM_REGIMES = "14_regime_and_rv5_robustness"


def hypotheses(res: pd.DataFrame) -> pd.DataFrame:
    """Sign and significance of the main coefficients for each form: MFIV in A1, A2 and B-short
    (H1-H3), H_OI in A5 with a one-sided p-value (H4), H_VOL and H_OI in A6 (H5, H6), on both gamma
    sources where there are two.
    """
    out = []
    for form in ("levels", "log"):
        # In the log form the MFIV terms have the log_ prefix.
        lg = (lambda x: f"log_{x}") if form == "log" else (lambda x: x)
        def pick(spec, src, term):
            """Coefficient and p-value of one term, or NaN if the row is not there."""
            x = res[(res["specification"] == spec) & (res["form"] == form)
                    & (res["gamma_source"] == src) & (res["term"] == term)]
            return (float(x["coef"].iloc[0]), float(x["p_value"].iloc[0])) if len(x) else (np.nan, np.nan)
        rec = {"form": form}
        rec["H1_coef"], rec["H1_p"] = pick("A1", "NA", lg("MFIV_t"))
        rec["H2_coef"], rec["H2_p"] = pick("A2", "NA", lg("MFIV_t"))
        rec["H3_coef"], rec["H3_p"] = pick("B-short", "NA", lg("MFIV_0931"))
        # H4 is one-sided (H_OI negative): half the two-sided p-value if the coefficient is
        # negative, one minus that half otherwise.
        c, p = pick("A5", "CBOE", "H_OI_t")
        rec["H4_coef"], rec["H4_p_one_sided_neg"] = c, (p / 2 if c < 0 else 1 - p / 2)
        ci, pi_ = pick("A5", "indep", "H_OI_t_indep")
        rec["H4_indep_p_one_sided_neg"] = pi_ / 2 if ci < 0 else 1 - pi_ / 2
        rec["H5_coef"], rec["H5_p"] = pick("A6", "CBOE", "H_VOL_t")
        rec["H5_indep_p"] = pick("A6", "indep", "H_VOL_t_indep")[1]
        rec["H6_HOI_p"] = pick("A6", "CBOE", "H_OI_t")[1]
        out.append(rec)
    return pd.DataFrame(out)


def regimes_rv5():
    """Part 2: check that the baseline and the panel windows are reproduced, then estimate the 28
    specifications and the Mincer-Zarnowitz test on each volatility regime and with the 5-minute
    variance. Writes the results, the tests and the sign of each hypothesis by sample; stops at the
    end if a check failed.
    """
    print("=" * 140)
    print("SECTION 3.7: VOLATILITY REGIMES AND 5-MINUTE VARIANCE")
    print("=" * 140)

    panel = add_logs(load_panel(), LOG_VARS)
    specs = build_specifications()
    print(f"Panel: {PANEL_FILE}  ({len(panel)} days)   Specifications: {len(specs)}")

    checks = []

    # (a) Reproduce the baseline on the full sample.
    full = run_specs(panel, specs, "intero")
    if BASELINE_RESULTS_FILE.exists():
        # keep_default_na=False: gamma_source holds the string "NA", which pandas would otherwise
        # read as missing, losing the specifications without gamma.
        b = pd.read_csv(BASELINE_RESULTS_FILE, keep_default_na=False)
        for c in ("coef", "se_nw"):
            b[c] = pd.to_numeric(b[c], errors="coerce")
        keys = ["specification", "form", "gamma_source", "term"]
        m = full.merge(b, on=keys, how="left", suffixes=("", "_b"))
        miss = int(m["coef_b"].isna().sum())
        gc = float(((m["coef"] - m["coef_b"]).abs() / m["coef_b"].abs().clip(lower=1e-300)).max())
        gs = float(((m["se_nw"] - m["se_nw_b"]).abs() / m["se_nw_b"].abs().clip(lower=1e-300)).max())
        ok = miss == 0 and gc < REPRO_TOL and gs < REPRO_TOL
        checks.append(("(a) the 28 specifications reproduce the baseline", ok,
                       f"{len(m)} coefficients, {miss} without a match, gap coef {gc:.1e}, se {gs:.1e}"))
    else:
        checks.append(("(a) the 28 specifications reproduce the baseline", False,
                       f"file not found: {BASELINE_RESULTS_FILE}"))

    # (b) The one-minute windows from the SPX series against the panel.
    spx = load_spx()
    w1 = build_windows(spx, 1)
    p1 = attach_rv(panel, w1, "_rec1")
    bad = {}
    for c in RV_COLS:
        a, r = p1[c], p1[f"{c}_rec1"]
        both = a.notna() & r.notna()
        rel = (a[both] - r[both]).abs() / a[both].abs().clip(lower=1e-300)
        nmiss = int((a.notna() != r.notna()).sum())
        bad[c] = (int((rel > REPRO_TOL).sum()), nmiss, float(rel.max()) if len(rel) else np.nan,
                  p1.loc[both[both].index[rel > REPRO_TOL], "quote_date"].head(4).tolist() if (rel > REPRO_TOL).any() else [])
    okb = all(v[0] == 0 and v[1] == 0 for v in bad.values())
    checks.append(("(b) rebuilt one-minute windows = columns of the panel", okb,
                   "; ".join(f"{c}: {v[0]} different, {v[1]} missing, max {v[2]:.1e}"
                             + (f" e.g. {v[3]}" if v[3] else "") for c, v in bad.items())))

    # (c) The 28 specifications with the rebuilt windows give back the baseline.
    map1 = {c: f"{c}_rec1" for c in RV_COLS}
    map1.update({f"log_{c}": f"log_{c}_rec1" for c in RV_COLS})
    p1 = add_logs(p1, [f"{c}_rec1" for c in RV_COLS])
    rec = run_specs(p1, substitute(specs, map1), "ricostruita_1min")
    mm = rec.merge(full, on=["specification", "form", "gamma_source"], suffixes=("", "_f"))
    mm = mm[mm["term"].str.replace("_rec1", "", regex=False) == mm["term_f"]]
    gc = float(((mm["coef"] - mm["coef_f"]).abs() / mm["coef_f"].abs().clip(lower=1e-300)).max())
    checks.append(("(c) with the rebuilt windows the 28 specifications give back the baseline",
                   gc < REPRO_TOL, f"{len(mm)} coefficients, largest gap {gc:.1e}"))

    print()
    print("CHECKS")
    for name, ok, det in checks:
        print(f"  [{'OK' if ok else 'FAILED'}] {name}: {det}")

    # The Mincer-Zarnowitz test on MFIV_session_t, full sample first.
    results = [full]
    mz_rows = []
    for form, dep, reg in (("levels", "RV_t", "MFIV_session_t"),
                           ("log", "log_RV_t", "log_MFIV_session_t")):
        mz_rows.append({"sample": "intero", "form": form, **mincer_zarnowitz(panel, dep, reg)})

    # 1. Regimes: the mean RV of the five previous sessions, cut into terciles, then every estimate
    # on each regime.
    print()
    print("=" * 140)
    print("PART 1: SUBSAMPLES BY VOLATILITY REGIME")
    print("=" * 140)

    panel["regime_var"] = panel["RV_t"].rolling(REGIME_WINDOW).mean().shift(1)
    panel["regime"] = pd.qcut(panel["regime_var"], 3, labels=REGIME_LABELS)
    panel["regime"] = panel["regime"].astype(object)

    desc = panel.dropna(subset=["regime"]).groupby("regime").agg(
        giornate=("quote_date", "count"),
        di_aprile=("quote_date", lambda s: int(s.str.startswith("2025-04").sum())),
        RV_media=("RV_t", "mean"),
        soglia_min=("regime_var", "min"), soglia_max=("regime_var", "max"),
    ).reindex(REGIME_LABELS)
    print(f"Regime: mean of RV_t over the {REGIME_WINDOW} previous sessions; "
          f"{int(panel['regime'].isna().sum())} initial sessions without a window.")
    print(desc.to_string(float_format=lambda v: f"{v:.3e}"))

    for lab in REGIME_LABELS:
        sub = panel[panel["regime"] == lab].copy()
        results.append(run_specs(sub, specs, lab))
        for form, dep, reg in (("levels", "RV_t", "MFIV_session_t"),
                               ("log", "log_RV_t", "log_MFIV_session_t")):
            mz_rows.append({"sample": lab, "form": form, **mincer_zarnowitz(sub, dep, reg)})

    # 2. 5-minute variance: the same estimates with every RV variable rebuilt at RV_K minutes, only
    # if check (b) passed. The terms lose the _5m suffix so that they line up with the other
    # samples.
    print()
    print("=" * 140)
    print(f"PART 2: REALIZED VARIANCE AT {RV_K} MINUTES")
    print("=" * 140)

    if not okb:
        print("Check (b) failed: the rebuilt windows do not match the")
        print("panel, so the 5-minute version would not measure the same windows.")
        print("Part 2 skipped.")
    else:
        wk = build_windows(spx, RV_K)
        pk = attach_rv(panel, wk, "_5m")
        pk = add_logs(pk, [f"{c}_5m" for c in RV_COLS])
        mapk = {c: f"{c}_5m" for c in RV_COLS}
        mapk.update({f"log_{c}": f"log_{c}_5m" for c in RV_COLS})
        rk = run_specs(pk, substitute(specs, mapk), f"rv_{RV_K}min")
        rk["term"] = rk["term"].str.replace("_5m", "", regex=False)
        results.append(rk)
        for form, dep, reg in (("levels", "RV_t_5m", "MFIV_session_t"),
                               ("log", "log_RV_t_5m", "log_MFIV_session_t")):
            mz_rows.append({"sample": f"rv_{RV_K}min", "form": form,
                            **mincer_zarnowitz(pk, dep, reg)})
        ratio = (pk["RV_t_5m"] / pk["RV_t"]).describe()
        print(f"RV_t at {RV_K} minutes / at one minute: mean {ratio['mean']:.4f}, median {ratio['50%']:.4f}")

    # Write the results, the tests and the sign of each hypothesis by sample, then print them.
    allres = pd.concat(results, ignore_index=True)
    allres.to_csv(OUTPUT_DIR / f"{STEM_REGIMES}_results.csv", index=False)
    mz = pd.DataFrame(mz_rows)
    mz.to_csv(OUTPUT_DIR / f"{STEM_REGIMES}_mincer_zarnowitz.csv", index=False)

    hyp = []
    for lab in ["intero"] + REGIME_LABELS + [f"rv_{RV_K}min"]:
        r = allres[allres["sample"] == lab]
        if len(r):
            h = hypotheses(r)
            h.insert(0, "campione", lab)
            hyp.append(h)
    hyp = pd.concat(hyp, ignore_index=True)
    hyp.to_csv(OUTPUT_DIR / f"{STEM_REGIMES}_hypotheses.csv", index=False)

    print()
    print("=" * 140)
    print("SIGN AND SIGNIFICANCE BY SAMPLE")
    print("=" * 140)
    print("Columns H1-H3: MFIV positive and significant in A1, A2 and B-short. H4: H_OI negative")
    print("in A5, one-sided. H5: H_VOL in A6, two-sided. H6: H_OI in A6.")
    for form in ("levels", "log"):
        print()
        print(f"-- form {form} --")
        x = hyp[hyp["form"] == form].drop(columns=["form"])
        print(x.to_string(index=False, float_format=lambda v: f"{v:.4g}"))

    print()
    print("=" * 140)
    print("MINCER-ZARNOWITZ ON MFIV_session_t BY SAMPLE")
    print("=" * 140)
    print(mz.to_string(index=False, float_format=lambda v: f"{v:.4g}"))

    print()
    print("Limitation: within the terciles Newey-West works on rows that are not consecutive (see the header).")
    print(f"Output: {STEM_REGIMES}_results.csv, _hypotheses.csv, _mincer_zarnowitz.csv")
    print("=" * 140)

    if not all(ok for _, ok, _ in checks):
        raise SystemExit("Part 2: checks FAILED (see above).")


# Part 3: diagnostics of H3 (B-short) in levels with the 5-minute variance.
#
# In levels, with the 5-minute variance, the coefficient of MFIV_0931 in B-short (FwdRV_short ~
# MFIV_0931 + SpotRV_open + RV_lag1) loses significance. The three variance variables are estimated
# in all 8 combinations of one minute and 5 minutes, on the full sample and without April, to see
# which replacement makes it disappear.
STEM_BSHORT = "14_bshort_rv5_diagnostic"


def bshort_rv5_diagnostic():
    """Part 3: B-short in levels with each of the three variance variables at one minute or at 5
    minutes (8 combinations), on the full sample and without April. Writes the coefficients of
    MFIV_0931 and SpotRV_open for each combination and prints them with the correlations. Stops if
    the rebuilt windows do not match the panel.
    """
    print("=" * 130)
    print("DIAGNOSTICS OF H3 (B-SHORT) IN LEVELS: WHICH 5-MINUTE VARIABLE MAKES IT COLLAPSE")
    print("=" * 130)

    panel = load_panel()
    spx = load_spx()
    # The three variance columns at one minute (_1m) and at 5 minutes (_5m).
    w1 = attach_rv(panel, build_windows(spx, 1), "_1m")
    w5 = attach_rv(panel, build_windows(spx, RV_K), "_5m")
    for c in RV_COLS:
        panel[f"{c}_1m"] = w1[f"{c}_1m"].values
        panel[f"{c}_5m"] = w5[f"{c}_5m"].values

    # The one-minute rebuild has to give back the panel, or the comparison means nothing.
    gap = float(((panel["FwdRV_short_1m"] - panel["FwdRV_short"]).abs()
                 / panel["FwdRV_short"].abs()).max())
    print(f"Check: FwdRV_short rebuilt at one minute = panel, gap {gap:.1e}")
    if gap > REPRO_TOL:
        print("The windows do not match the panel: the diagnostics are not reliable.")
        raise SystemExit("Part 3: the rebuilt windows do not match the panel.")

    # Every combination of dependent, opening control and RV_lag1, on both samples.
    no_april = ~panel["quote_date"].str.startswith("2025-04")
    rows = []
    for dep_k in ("1m", "5m"):
        for spot_k in ("1m", "5m"):
            for lag_k in ("1m", "5m"):
                for label, mask in (("intero", pd.Series(True, index=panel.index)),
                                    ("senza aprile", no_april)):
                    spec = {"specification": "B-short", "form": "levels", "gamma_source": "NA",
                            "dependent": f"FwdRV_short_{dep_k}",
                            "regressors": ["MFIV_0931", f"SpotRV_open_{spot_k}", f"RV_lag1_{lag_k}"]}
                    r, _ = estimate_one_spec(panel[mask].copy(), spec)
                    g = r.set_index("term")
                    rows.append({
                        "dipendente": dep_k, "controllo_apertura": spot_k, "RV_lag1": lag_k,
                        "campione": label, "n": int(g["n"].iloc[0]),
                        "coef_MFIV_0931": g.loc["MFIV_0931", "coef"],
                        "p_MFIV_0931": g.loc["MFIV_0931", "p_value"],
                        "coef_SpotRV_open": g.loc[f"SpotRV_open_{spot_k}", "coef"],
                        "p_SpotRV_open": g.loc[f"SpotRV_open_{spot_k}", "p_value"],
                        "r_squared": g["r_squared"].iloc[0],
                    })

    # Write the table, then print it with the correlations of SpotRV_open.
    res = pd.DataFrame(rows)
    res.to_csv(OUTPUT_DIR / f"{STEM_BSHORT}.csv", index=False)

    print()
    print("B-SHORT IN LEVELS: coefficient of MFIV_0931 for each combination")
    print("(1m = one minute, 5m = 5 minutes; the first row of each sample is the baseline)")
    for label in ("intero", "senza aprile"):
        print()
        print(f"-- sample {label} --")
        x = res[res["campione"] == label].drop(columns=["campione"])
        print(x.to_string(index=False, float_format=lambda v: f"{v:.4g}"))

    print()
    print("CORRELATIONS (full sample)")
    for k in ("1m", "5m"):
        c1 = panel[["MFIV_0931", f"SpotRV_open_{k}"]].corr().iloc[0, 1]
        c2 = panel[[f"SpotRV_open_{k}", "FwdRV_short_1m"]].corr().iloc[0, 1]
        c3 = panel[[f"SpotRV_open_{k}", "FwdRV_short_5m"]].corr().iloc[0, 1]
        print(f"  SpotRV_open {k}: with MFIV_0931 {c1:.3f}; with FwdRV_short 1m {c2:.3f}, 5m {c3:.3f}")

    print()
    print("HOW TO READ IT. Look at the rows where the coefficient of MFIV_0931 loses")
    print("significance. If that happens only when the opening control is at 5 minutes,")
    print("the collapse comes from the control; if it happens when the dependent is at 5 minutes,")
    print("it comes from the variance to be explained. The comparison with the sample without April")
    print("tells whether the effect belongs to those weeks.")
    print("=" * 130)


# Part 4: FOMC and CPI days.
#
# FOMC days (statement at 14:00) and CPI days (release at 8:30, before the 09:31 snapshot) stay in
# the sample and are looked at separately. The dates are in common.py.
#   1. realized against fitted by type of day; in levels as a ratio of sums, because the fitted
#   value of a single day can be close to zero or negative;
#   2. FOMC and CPI indicators added to the specifications;
#   3. RV_t / MFIV_session_t by type of day;
#   4. calm morning on FOMC days: variance of the first half hour and after 10:00 against
#   MFIV_0931;
#   5. MFIV_0931 against MFIV_session_t: does the low ratio of point 3 on FOMC days come from the
#   session mean (which includes the hours after the statement) or from the price at the open?
STEM_FOMC = "14_fomc_cpi"

# Specifications looked at on the event days (specification, gamma source).
EVENT_SPECS = [("A1", "NA"), ("A2", "NA"), ("B-short", "NA"), ("B-full", "NA"),
               ("A5", "CBOE"), ("A5", "indep"), ("A6", "CBOE"), ("A6", "indep"),
               ("A1_ses", "NA")]


def fit(df, spec, extra=()):
    """OLS of a specification, with extra regressors if given, on the rows where every variable is
    finite, with Newey-West errors. Returns the fit and the rows used.
    """
    dep, regs = spec["dependent"], list(spec["regressors"]) + list(extra)
    # Rows where every variable is finite.
    w = df[["quote_date", dep] + regs].copy()
    for c in [dep] + regs:
        w[c] = pd.to_numeric(w[c], errors="coerce")
    w = w.dropna()
    w = w[np.isfinite(w[[dep] + regs]).all(axis=1)]
    L = nw_lag_length(len(w))
    X = sm.add_constant(w[regs].astype(float), has_constant="add")
    f = sm.OLS(w[dep].astype(float), X).fit(cov_type="HAC", cov_kwds={"maxlags": L}, use_t=True)
    return f, w


def fomc_cpi():
    """Part 4: checks on the event dates and the baseline, then for FOMC, CPI and the other days:
    realized against fitted, event dummies added to the specifications, RV/MFIV ratio, the
    calm-morning check and the opening price against the session mean. Writes four files; stops at
    the end if a check failed.
    """
    print("=" * 140)
    print("SECTION 3.7, C3: FOMC AND CPI DAYS")
    print("=" * 140)

    panel = load_panel_logs()
    # FOMC and CPI indicators, and the type of each day.
    panel["FOMC"] = panel["quote_date"].isin(FOMC_DATES).astype(float)
    panel["CPI"] = panel["quote_date"].isin(CPI_DATES).astype(float)
    panel["tipo"] = np.where(panel["FOMC"] == 1, "FOMC", np.where(panel["CPI"] == 1, "CPI", "altre"))

    # Every event day is in the panel, and none is both FOMC and CPI.
    checks = []
    miss_f = sorted(set(FOMC_DATES) - set(panel["quote_date"]))
    miss_c = sorted(set(CPI_DATES) - set(panel["quote_date"]))
    checks.append(("all 19 event days are in the panel", not miss_f and not miss_c,
                   f"FOMC missing {miss_f}, CPI missing {miss_c}"))
    overlap = sorted(set(FOMC_DATES) & set(CPI_DATES))
    checks.append(("no day is both FOMC and CPI", not overlap, f"overlapping {overlap}"))

    # The specifications by (name, form, gamma source).
    specs = {(s["specification"], s["form"], s["gamma_source"]): s for s in build_specifications()}

    # Reproduce the baseline on the specifications used here.
    if BASELINE_RESULTS_FILE.exists():
        b = pd.read_csv(BASELINE_RESULTS_FILE, keep_default_na=False)
        b["coef"] = pd.to_numeric(b["coef"], errors="coerce")
        worst, nm = 0.0, 0
        for (sp, src) in EVENT_SPECS:
            for form in ("levels", "log"):
                s = specs.get((sp, form, src))
                if s is None:
                    continue
                f, _ = fit(panel, s)
                for term, cval in f.params.items():
                    x = b[(b["specification"] == sp) & (b["form"] == form)
                          & (b["gamma_source"] == src) & (b["term"] == term)]
                    if not len(x):
                        nm += 1
                        continue
                    worst = max(worst, abs(cval - x["coef"].iloc[0]) / max(abs(x["coef"].iloc[0]), 1e-300))
        checks.append(("the specifications reproduce the baseline", nm == 0 and worst < REPRO_TOL,
                       f"{nm} without a match, largest gap {worst:.1e}"))
    else:
        checks.append(("reproduction of the baseline", False, f"file not found: {BASELINE_RESULTS_FILE}"))

    # The checks and the number of days of each type.
    print()
    print("CHECKS")
    for n, ok, d in checks:
        print(f"  [{'OK' if ok else 'FAILED'}] {n}: {d}")
    print(f"\nDays: FOMC {int(panel['FOMC'].sum())}, CPI {int(panel['CPI'].sum())}, "
          f"other {int((panel['tipo'] == 'altre').sum())}")

    # 1. Fit on the full sample, then compare realized and fitted values by type of day; 2.
    # re-estimate with the FOMC and CPI indicators.
    rows_fit, rows_dummy = [], []
    for (sp, src) in EVENT_SPECS:
        for form in ("levels", "log"):
            s = specs.get((sp, form, src))
            if s is None:
                continue
            f, w = fit(panel, s)
            w = w.merge(panel[["quote_date", "tipo"]], on="quote_date")
            w["fitted"] = f.fittedvalues.values
            dep = s["dependent"]
            for tipo in ("FOMC", "CPI", "altre"):
                x = w[w["tipo"] == tipo]
                rec = {"specification": sp, "form": form, "gamma_source": src, "tipo": tipo, "n": len(x)}
                if form == "levels":
                    rec["rapporto_delle_somme"] = float(x[dep].sum() / x["fitted"].sum())
                    rec["residuo_medio"] = float((x[dep] - x["fitted"]).mean())
                    rec["adattati_non_positivi"] = int((x["fitted"] <= 0).sum())
                else:
                    rec["residuo_medio_log"] = float((x[dep] - x["fitted"]).mean())
                    rec["rapporto_implicito"] = float(np.exp((x[dep] - x["fitted"]).mean()))
                rows_fit.append(rec)

            g, _ = fit(panel, s, extra=("FOMC", "CPI"))
            r = {"specification": sp, "form": form, "gamma_source": src, "n": int(g.nobs)}
            for d in ("FOMC", "CPI"):
                r[f"{d}_coef"] = float(g.params[d]); r[f"{d}_p"] = float(g.pvalues[d])
            # How far the main coefficients move once the indicators are in, in standard errors of
            # the estimate without them; the term that moves most is kept.
            main_terms = [t for t in f.params.index if t != "const"]
            shifts = {t: (g.params[t] - f.params[t]) / f.bse[t] for t in main_terms}
            worst = max(shifts, key=lambda t: abs(shifts[t]))
            r["max_spostamento_in_es"] = float(shifts[worst])
            r["termine_che_si_sposta_di_piu"] = worst
            rows_dummy.append(r)

    # Write both tables and print them by form.
    fit_tab = pd.DataFrame(rows_fit)
    dum_tab = pd.DataFrame(rows_dummy)
    fit_tab.to_csv(OUTPUT_DIR / f"{STEM_FOMC}_fitted_by_day_type.csv", index=False)
    dum_tab.to_csv(OUTPUT_DIR / f"{STEM_FOMC}_event_dummies.csv", index=False)

    print()
    print("=" * 140)
    print("1. REALIZED AGAINST FITTED, BY TYPE OF DAY (model estimated on the full sample)")
    print("=" * 140)
    for form in ("levels", "log"):
        print(f"\n-- form {form} --")
        x = fit_tab[fit_tab["form"] == form].dropna(axis=1, how="all")
        print(x.drop(columns=["form"]).to_string(index=False, float_format=lambda v: f"{v:.4g}"))

    print()
    print("=" * 140)
    print("2. EVENT-DAY INDICATORS ADDED TO THE SPECIFICATIONS")
    print("=" * 140)
    print("Positive coefficient = on those days the model UNDERESTIMATES the dependent variable.")
    print("Low power: 8 FOMC days, 11 CPI days.")
    for form in ("levels", "log"):
        print(f"\n-- form {form} --")
        x = dum_tab[dum_tab["form"] == form]
        print(x.drop(columns=["form"]).to_string(index=False, float_format=lambda v: f"{v:.4g}"))

    # 3. The variance risk premium by type of day: RV_t / MFIV_session_t, then the event days one
    # by one.
    panel["ratio_RV_MFIV_session"] = panel["RV_t"] / panel["MFIV_session_t"]
    vrp = panel.groupby("tipo")["ratio_RV_MFIV_session"].agg(["count", "mean", "median"]).reindex(
        ["FOMC", "CPI", "altre"])
    print()
    print("=" * 140)
    print("3. RATIO OF REALIZED TO IMPLIED VARIANCE (RV_t / MFIV_session_t)")
    print("=" * 140)
    print(vrp.to_string(float_format=lambda v: f"{v:.4f}"))
    print("\nEvent days, one by one:")
    ev = panel[panel["tipo"] != "altre"][["quote_date", "tipo", "RV_t", "MFIV_session_t",
                                          "ratio_RV_MFIV_session"]]
    print(ev.to_string(index=False, float_format=lambda v: f"{v:.4g}"))

    # 4. The calm-morning hypothesis: on FOMC days the first half hour should be quiet relative to
    # the 09:31 price, and a larger share of the variance should come after 10:00.
    panel["open_su_mfiv0931"] = panel["SpotRV_open"] / panel["MFIV_0931"]
    panel["quota_dopo_10"] = panel["FwdRV_short"] / panel["RV_t"]
    panel["pomeriggio_su_mfiv0931"] = panel["FwdRV_short"] / panel["MFIV_0931"]
    tab4 = panel.groupby("tipo")[["open_su_mfiv0931", "quota_dopo_10", "pomeriggio_su_mfiv0931"]].median().reindex(
        ["FOMC", "CPI", "altre"])
    print()
    print("=" * 140)
    print("4. THE CALM-MORNING HYPOTHESIS (medians by type of day)")
    print("=" * 140)
    print("open_su_mfiv0931: variance 09:31-10:00 / implied variance at 09:31")
    print("quota_dopo_10: variance 10:00-close / variance of the session")
    print("pomeriggio_su_mfiv0931: variance 10:00-close / implied variance at 09:31")
    print(tab4.to_string(float_format=lambda v: f"{v:.4f}"))
    # FOMC medians against those of the other days, and how many FOMC days go the same way.
    f_open = float(tab4.loc["FOMC", "open_su_mfiv0931"]); a_open = float(tab4.loc["altre", "open_su_mfiv0931"])
    f_q = float(tab4.loc["FOMC", "quota_dopo_10"]); a_q = float(tab4.loc["altre", "quota_dopo_10"])
    fo = panel[panel["tipo"] == "FOMC"]
    n_low = int((fo["open_su_mfiv0931"] < a_open).sum()); n_high = int((fo["quota_dopo_10"] > a_q).sum())
    print(f"\nFOMC days with the first half hour below the median of the other days, relative to the implied variance: {n_low} of 8")
    print(f"FOMC days with the share after 10:00 above the median of the other days: {n_high} of 8")
    if f_open < a_open and f_q > a_q:
        print("-> Consistent with the calm-morning hypothesis.")
    else:
        print("-> NOT consistent with the calm-morning hypothesis: the explanation lies elsewhere.")
    tab4.to_csv(OUTPUT_DIR / f"{STEM_FOMC}_morning_check.csv")

    # 5. Opening price against session mean: if the low ratio of point 3 comes from the session
    # mean, on FOMC days MFIV_session_t is high relative to MFIV_0931 while RV / MFIV_0931 is not
    # low.
    panel["RV_su_mfiv0931"] = panel["RV_t"] / panel["MFIV_0931"]
    panel["session_su_mfiv0931"] = panel["MFIV_session_t"] / panel["MFIV_0931"]
    panel["ann_session_su_ann0931"] = panel["MFIV_ann_t"] / panel["MFIV_ann_0931"]
    cols5 = ["RV_su_mfiv0931", "session_su_mfiv0931", "ann_session_su_ann0931", "ratio_RV_MFIV_session"]
    tab5 = panel.groupby("tipo")[cols5].median().reindex(["FOMC", "CPI", "altre"])
    print()
    print("=" * 140)
    print("5. OPENING PRICE AGAINST SESSION MEAN (medians by type of day)")
    print("=" * 140)
    print("RV_su_mfiv0931: realized variance of the session / implied variance at 09:31")
    print("session_su_mfiv0931: MFIV_session_t / implied variance at 09:31")
    print("ann_session_su_ann0931: session mean of the annualized MFIV / annualized MFIV at 09:31")
    print("ratio_RV_MFIV_session: the column of table 3, for comparison")
    print(tab5.to_string(float_format=lambda v: f"{v:.4f}"))
    fo = panel[panel["tipo"] == "FOMC"]
    alt = panel[panel["tipo"] == "altre"]
    n_up = int((fo["session_su_mfiv0931"] > alt["session_su_mfiv0931"].median()).sum())
    n_rv = int((fo["RV_su_mfiv0931"] >= alt["RV_su_mfiv0931"].median()).sum())
    print(f"\nFOMC days with MFIV_session / MFIV_0931 above the median of the other days: {n_up} of 8")
    print(f"FOMC days with RV / MFIV_0931 not below the median of the other days: {n_rv} of 8")
    print("\nFOMC days, one by one:")
    print(fo[["quote_date", "RV_su_mfiv0931", "session_su_mfiv0931", "ratio_RV_MFIV_session"]]
          .to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    # The reading holds if the FOMC median of MFIV_session / MFIV_0931 is more than 1.2 times that
    # of the other days and RV / MFIV_0931 is not below it.
    up = float(tab5.loc["FOMC", "session_su_mfiv0931"]) > 1.2 * float(tab5.loc["altre", "session_su_mfiv0931"])
    notlow = float(tab5.loc["FOMC", "RV_su_mfiv0931"]) >= float(tab5.loc["altre", "RV_su_mfiv0931"])
    if up and notlow:
        print("-> Consistent with the hypothesis: the low ratio of table 3 comes from the session mean,")
        print("   not from a price paid at the open.")
    else:
        print("-> NOT consistent with the hypothesis: the reading of table 3 has to be rethought.")
    tab5.to_csv(OUTPUT_DIR / f"{STEM_FOMC}_open_vs_session.csv")

    print()
    print("Notes: 10 April (CPI) falls in the week of the tariffs; 18 December (CPI) holds two")
    print("months of information. Reported as they are, not treated differently.")
    print(f"Output: {STEM_FOMC}_fitted_by_day_type.csv, _event_dummies.csv")
    print("=" * 140)

    # Stop only now, so that the results are printed anyway.
    if not all(ok for _, ok, _ in checks):
        raise SystemExit("Part 4: checks FAILED (see above).")


# Part 5: gamma measures at 5, 15 and 30 minutes.
#
# H_OI and H_VOL rise mechanically towards the close, because the gamma near the money grows faster
# as tau gets shorter. Session means on sparser grids (points 09:31 + j*k up to 16:00, rows with
# gamma_flag "ok"; at 30 minutes the last point is at 15:31) check whether this rise drives the
# result: a "systematic decline" is a |coef| that falls from 1 to 5, 15 and 30 minutes on both
# gamma sources.
#
# Checks: (a) for each source only the intraday gamma file that reproduces the panel columns at one
# minute is used; (b) at one minute the specifications give back the baseline.
#
# For each source: where to look for the file, its Herfindahl columns, and the matching panel
# columns.
GAMMA_SOURCES = {
    "CBOE": {"folder_name": "04_gamma_herfindahl",
             "file_name": "04_gamma_cboe_intraday_2025_all.csv",
             "h_oi": "h_oi_cboe", "h_vol": "h_vol_cboe",
             "panel_oi": "H_OI_t", "panel_vol": "H_VOL_t"},
    "indep": {"folder_name": "04_gamma_herfindahl",
              "file_name": "04_gamma_intraday_2025_all.csv",
              "h_oi": "h_oi", "h_vol": "h_vol",
              "panel_oi": "H_OI_t_indep", "panel_vol": "H_VOL_t_indep"},
}

# Output stem, grids in minutes, and the specifications estimated on each grid.
STEM_GAMMA = "14_gamma_sampling_frequency"

K_LIST = [1, 5, 15, 30]
GRID_START = 9 * 60 + 31
GRID_END = 16 * 60

GAMMA_SPECS = [("A5", "levels"), ("A5", "log"), ("A6", "levels"), ("A6", "log")]


def to_minute(s: pd.Series) -> pd.Series:
    """HH:MM times as minutes after midnight."""
    p = s.astype(str).str.strip().str.split(":", expand=True)
    return p[0].astype(int) * 60 + p[1].astype(int)


def load_gamma(gamma_path, src: dict) -> pd.DataFrame:
    """The rows of an intraday gamma file needed here: date, minute, and the two Herfindahl columns
    of the source as numbers, only where gamma_flag is "ok" and the minute is in the session. Stops
    if a column is missing.
    """
    d = pd.read_csv(gamma_path, dtype=str, keep_default_na=False,
                    usecols=lambda c: c in ("quote_date", "quote_time", "gamma_flag",
                                            src["h_oi"], src["h_vol"]))
    miss = [c for c in ("quote_date", "quote_time", "gamma_flag", src["h_oi"], src["h_vol"])
            if c not in d.columns]
    if miss:
        raise ValueError(f"{gamma_path}: missing columns {miss}")
    d["quote_date"] = clean_date_series(d["quote_date"])
    d["minute"] = to_minute(d["quote_time"])
    for c in (src["h_oi"], src["h_vol"]):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    # Keep the rows with a valid gamma inside the session.
    ok = d["gamma_flag"].astype(str).str.strip().eq("ok")
    win = (d["minute"] >= GRID_START) & (d["minute"] <= GRID_END)
    return d[ok & win].copy()


def daily_means(g: pd.DataFrame, src: dict, k: int) -> pd.DataFrame:
    """Mean H_OI and H_VOL of each day over the points of the k-minute grid (09:31 + j*k), with the
    number of points and the last minute used.
    """
    on_grid = ((g["minute"] - GRID_START) % k) == 0
    x = g[on_grid]
    return (x.groupby("quote_date", as_index=False)
            .agg(h_oi=(src["h_oi"], "mean"), h_vol=(src["h_vol"], "mean"),
                 n_points=(src["h_oi"], "count"), last_minute=("minute", "max")))


def find_source(panel: pd.DataFrame, name: str, src: dict):
    """Look for the intraday gamma file of one source under its folder: the first candidate whose
    one-minute daily means reproduce the panel columns. Returns its path, its rows and a report
    line for each file tried (path and rows are None if no file reproduces the panel).
    """
    cands = sorted((DATA_DIR / src["folder_name"]).rglob(src["file_name"]))
    report = []
    # Try the candidates in order; an unreadable file goes in the report and the search moves on.
    for p in cands:
        try:
            g = load_gamma(p, src)
        except Exception as exc:
            report.append((p, f"unreadable: {exc}"))
            continue
        # One-minute means against the panel, on every day of the panel: the file is used only if
        # it reproduces both columns on every day.
        m = daily_means(g, src, 1).merge(panel[["quote_date", src["panel_oi"], src["panel_vol"]]],
                                         on="quote_date", how="right")
        r1 = ((m["h_oi"] - m[src["panel_oi"]]).abs() / m[src["panel_oi"]].abs()).max()
        r2 = ((m["h_vol"] - m[src["panel_vol"]]).abs() / m[src["panel_vol"]].abs()).max()
        nmiss = int(m["h_oi"].isna().sum())
        ok = nmiss == 0 and r1 < REPRO_TOL and r2 < REPRO_TOL
        report.append((p, f"gap H_OI {r1:.1e}, H_VOL {r2:.1e}, missing days {nmiss}"
                          + ("  <- REPRODUCES THE PANEL" if ok else "")))
        if ok:
            return p, g, report
    return None, None, report


def with_k(s, k):
    """The specification with its gamma regressors replaced by their k-minute versions."""
    t = dict(s)
    t["regressors"] = [f"{x}_k{k}" if x in ("H_OI_t", "H_VOL_t", "H_OI_t_indep", "H_VOL_t_indep")
                       else x for x in s["regressors"]]
    return t


def gamma_sampling_frequency():
    """Part 5: find the gamma file of each source, rebuild H_OI and H_VOL on the 1, 5, 15 and
    30-minute grids, and estimate A5 and A6 with each. Checks that one minute gives back the
    baseline, writes the coefficients, and classes each gamma term by the rule fixed in advance.
    Stops if a check failed.
    """
    print("=" * 140)
    print("SECTION 3.7, C1: GAMMA MEASURES AT 5, 15 AND 30 MINUTES")
    print("=" * 140)

    panel = load_panel_logs()
    specs_all = build_specifications()
    checks = []
    gamma = {}

    # (a) Find the file of each source and print what was tried.
    for name, src in GAMMA_SOURCES.items():
        gamma_path, g, rep = find_source(panel, name, src)
        print(f"\nSource {name}: files '{src['file_name']}' searched under {DATA_DIR / src['folder_name']}")
        for p, msg in rep:
            print(f"  {p}\n      {msg}")
        checks.append((f"(a) {name}: one file reproduces the panel at one minute", gamma_path is not None,
                       str(gamma_path) if gamma_path else "no candidate reproduces the panel"))
        if gamma_path is not None:
            gamma[name] = (g, src)

    # Without both sources there is nothing to compare: print the checks and stop.
    if len(gamma) < 2:
        print()
        for n, ok, d in checks:
            print(f"  [{'OK' if ok else 'FAILED'}] {n}: {d}")
        print("\nWithout both sources reproduced the test is not reliable: check")
        print("the intraday gamma files of the baseline.")
        raise SystemExit("Part 5: the two gamma sources do not reproduce the panel.")

    # Grids: the daily means at each k become new panel columns (<column>_k<k>).
    grid_info = []
    for k in K_LIST:
        for name, (g, src) in gamma.items():
            dm = daily_means(g, src, k)
            panel[f"{src['panel_oi']}_k{k}"] = panel["quote_date"].map(dm.set_index("quote_date")["h_oi"])
            panel[f"{src['panel_vol']}_k{k}"] = panel["quote_date"].map(dm.set_index("quote_date")["h_vol"])
            grid_info.append({"k": k, "fonte": name, "punti_medi_per_giorno": dm["n_points"].mean(),
                              "ultimo_minuto_tipico": f"{int(dm['last_minute'].median())//60:02d}:"
                                                       f"{int(dm['last_minute'].median())%60:02d}",
                              "media_H_OI": dm["h_oi"].mean(), "media_H_VOL": dm["h_vol"].mean()})

    # A5 and A6 in both forms, estimated with the gamma measures of each grid.
    specs = [s for s in specs_all if (s["specification"], s["form"]) in GAMMA_SPECS]

    rows = []
    for k in K_LIST:
        for s in specs:
            r, _ = estimate_one_spec(panel, with_k(s, k))
            r["k_minutes"] = k
            r["term_base"] = r["term"].str.replace(f"_k{k}", "", regex=False)
            rows.append(r)
    res = pd.concat(rows, ignore_index=True)
    res.to_csv(OUTPUT_DIR / f"{STEM_GAMMA}_results.csv", index=False)

    # (b) At one minute the estimates must give back the baseline.
    if BASELINE_RESULTS_FILE.exists():
        b = pd.read_csv(BASELINE_RESULTS_FILE, keep_default_na=False)
        b["coef"] = pd.to_numeric(b["coef"], errors="coerce")
        r1 = res[res["k_minutes"] == 1].merge(
            b, left_on=["specification", "form", "gamma_source", "term_base"],
            right_on=["specification", "form", "gamma_source", "term"], how="left", suffixes=("", "_b"))
        miss = int(r1["coef_b"].isna().sum())
        gap = float(((r1["coef"] - r1["coef_b"]).abs() / r1["coef_b"].abs().clip(lower=1e-300)).max())
        checks.append(("(b) at one minute the specifications reproduce the baseline",
                       miss == 0 and gap < REPRO_TOL,
                       f"{len(r1)} coefficients, {miss} without a match, gap {gap:.1e}"))
    else:
        checks.append(("(b) reproduction of the baseline", False, f"file not found: {BASELINE_RESULTS_FILE}"))

    # The checks, the grids, and the gamma coefficients for each grid side by side.
    print()
    print("CHECKS")
    for n, ok, d in checks:
        print(f"  [{'OK' if ok else 'FAILED'}] {n}: {d}")

    print()
    print("GRIDS")
    print(pd.DataFrame(grid_info).to_string(index=False, float_format=lambda v: f"{v:.4g}"))

    print()
    print("=" * 140)
    print("GAMMA COEFFICIENTS BY SAMPLING FREQUENCY")
    print("=" * 140)
    g_terms = res[res["term_base"].isin(["H_OI_t", "H_VOL_t", "H_OI_t_indep", "H_VOL_t_indep"])]
    piv = g_terms.pivot_table(index=["specification", "form", "gamma_source", "term_base"],
                              columns="k_minutes", values=["coef", "p_value"], aggfunc="first")
    piv.columns = [f"{a}_k{b}" for a, b in piv.columns]
    piv = piv.reset_index()
    print(piv.to_string(index=False, float_format=lambda v: f"{v:.4g}"))

    # The rule fixed in advance: a systematic decline only if |coef| falls at every step on both
    # sources. A5 has no H_VOL term.
    print()
    print("RULE FIXED IN ADVANCE: systematic decline = |coef| falling from 1 to 5 to 15 to 30")
    print("minutes on BOTH sources.")
    for spec, form in GAMMA_SPECS:
        for base_cboe, base_ind in (("H_OI_t", "H_OI_t_indep"), ("H_VOL_t", "H_VOL_t_indep")):
            if spec == "A5" and base_cboe == "H_VOL_t":
                continue
            verdict = []
            for src_name, base in (("CBOE", base_cboe), ("indep", base_ind)):
                x = piv[(piv["specification"] == spec) & (piv["form"] == form)
                        & (piv["gamma_source"] == src_name) & (piv["term_base"] == base)]
                if not len(x):
                    continue
                a = [abs(float(x[f"coef_k{k}"].iloc[0])) for k in K_LIST]
                verdict.append(all(a[i] > a[i + 1] for i in range(len(a) - 1)))
            tag = "SYSTEMATIC DECLINE" if verdict and all(verdict) else "no systematic decline"
            print(f"  {spec} {form:6s} {base_cboe.replace('_t', ''):5s}: {tag}  (by source: {verdict})")

    print()
    print(f"Output: {STEM_GAMMA}_results.csv")
    print("=" * 140)

    if not all(ok for _, ok, _ in checks):
        raise SystemExit("Part 5: checks FAILED (see above).")


# Part 6: ex ante Mincer-Zarnowitz (Table 5.4) and the daily log gap.
#
# Regression of RV_d on MFIV_d(09:31) (Table 5.4) and on MFIV^ses_d (Table 5.3), in levels and in
# logs, on the full sample, in the three regimes and without April, with the conventions of parts 1
# and 2; statistics of the log ratio ln(RV_d / X_d) (variance with ddof = 1) and the figures quoted
# in the text. Geometric ratio = exp of the mean log ratio.
#
# The rows on MFIV^ses_d are compared with the outputs of parts 1 and 2 and of part 1 of
# 13_Daily_regressions.py (sources "29", "30" and "27" in 14_crosscheck_27_29_30.csv); the values
# printed in the thesis are compared in 14_thesis_check.csv. The columns of 14_mz_ex_ante_2025.csv
# and 14_log_gap_jensen_2025.csv are read by the checks of 17_Figures.py.
#
# Inputs: the panel, and the saved outputs to check against.
DAILY_PANEL = ("07_daily_panel", "07_daily_regression_panel_2025.csv")
RESULTS_27 = ("13_daily_regressions", "13_daily_regression_results_2025.csv")  # 13_Daily_regressions.py, part 1
MZ_29 = (OUTPUT_FOLDER, OUT_MZ_SUBSAMPLE.name)  # part 1
MZ_30 = (OUTPUT_FOLDER, f"{STEM_REGIMES}_mincer_zarnowitz.csv")  # part 2

# Output files.
OUT_MZ = "14_mz_ex_ante_2025.csv"
OUT_COOK = "14_mz_ex_ante_cook_2025.csv"
OUT_JENSEN = "14_log_gap_jensen_2025.csv"
OUT_BY_DAY = "14_log_gap_by_day_2025.csv"
OUT_FACTS = "14_log_gap_facts_2025.csv"
OUT_CROSS = "14_crosscheck_27_29_30.csv"
OUT_THESIS = "14_thesis_check.csv"

# Columns read from the panel, and the sizes expected.
NEEDED_EX_ANTE = ["quote_date", "RV_t", "RV_lag1", "MFIV_0931", "MFIV_session_t", "tau_open"]
EXPECTED_ROWS = 250
EXPECTED_APRIL = N_APRIL_SESSIONS
# Samples, the two regressors with the table of the thesis they belong to, the quantiles that bound
# the body of the distribution, and the tolerance of the cross-check.
SAMPLES = ["intero", "calmo", "intermedio", "agitato", "senza_aprile"]
REGRESSORS = [("MFIV_0931", "5.4"), ("MFIV_session_t", "5.3")]
BODY_QUANTILES = (0.10, 0.90)
CROSS_RTOL = 1e-9

# Tables 5.3 and 5.4 as printed: n, slope, se, t(slope = 1), F, stars. The key also holds the
# printed page.
TABLE_PRINTED = {
    ("MFIV_0931", 42, "Tab. 5.4"): {
        ("levels", "intero"): (250, 1.392, 0.201, 1.95, 5.77, "***"),
        ("levels", "calmo"): (82, 0.818, 0.076, -2.41, 8.09, "***"),
        ("levels", "intermedio"): (81, 0.689, 0.075, -4.12, 16.70, "***"),
        ("levels", "agitato"): (82, 1.472, 0.236, 2.00, 5.31, "***"),
        ("levels", "senza_aprile"): (229, 0.781, 0.058, -3.78, 13.57, "***"),
        ("log", "intero"): (250, 1.053, 0.042, 1.26, 45.76, "***"),
        ("log", "calmo"): (82, 1.133, 0.077, 1.73, 16.53, "***"),
        ("log", "intermedio"): (81, 1.135, 0.089, 1.51, 22.09, "***"),
        ("log", "agitato"): (82, 1.123, 0.064, 1.92, 22.68, "***"),
        ("log", "senza_aprile"): (229, 1.042, 0.051, 0.81, 41.75, "***"),
    },
    ("MFIV_session_t", 41, "Tab. 5.3"): {
        ("levels", "intero"): (250, 1.322, 0.167, 1.93, 4.52, "**"),
        ("levels", "calmo"): (82, 0.673, 0.187, -1.75, 5.22, "***"),
        ("levels", "intermedio"): (81, 0.719, 0.080, -3.53, 7.50, "***"),
        ("levels", "agitato"): (82, 1.380, 0.196, 1.94, 3.73, "**"),
        ("levels", "senza_aprile"): (229, 0.793, 0.054, -3.85, 11.26, "***"),
        ("log", "intero"): (250, 1.037, 0.026, 1.42, 31.52, "***"),
        ("log", "calmo"): (82, 1.037, 0.087, 0.43, 17.81, "***"),
        ("log", "intermedio"): (81, 1.035, 0.058, 0.60, 11.13, "***"),
        ("log", "agitato"): (82, 1.052, 0.039, 1.32, 18.73, "***"),
        ("log", "senza_aprile"): (229, 1.040, 0.034, 1.20, 29.34, "***"),
    },
}


def stars(p: float) -> str:
    """Significance stars: *** below 0.01, ** below 0.05, * below 0.10."""
    return "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""


def mincer_zarnowitz_ex_ante(df: pd.DataFrame, dep: str, reg: str) -> dict:
    """RV on X with Newey-West errors and the joint test of intercept 0 and slope 1, as
    mincer_zarnowitz of part 2, with more in the output: t of the slope against 1, the intercept,
    R2, the fitted value at the mean of X, the dates used, and in logs the geometric ratio (exp of
    the gap at the mean).
    """
    # Rows where both variables are finite, then OLS with Newey-West errors.
    w = df[["quote_date", dep, reg]].dropna()
    w = w[np.isfinite(w[[dep, reg]]).all(axis=1)]
    y = w[dep].astype(float)
    X = sm.add_constant(w[reg].astype(float), has_constant="add")
    L = nw_lag_length(len(w))
    f = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": L}, use_t=True)
    # Joint test, and the fitted value at the mean of the regressor.
    test = f.f_test(f"const = 0, {reg} = 1")
    b, sb = float(f.params[reg]), float(f.bse[reg])
    xbar = float(w[reg].mean())
    fit_mean = float(f.params["const"] + b * xbar)
    is_log = dep.startswith("log_")
    p_joint = float(np.squeeze(test.pvalue))
    return {
        "n": int(len(w)), "nw_lag_L": L,
        "slope": b, "se_slope": sb, "t_slope_vs_1": (b - 1.0) / sb,
        "F_joint": float(np.squeeze(test.fvalue)), "p_joint": p_joint, "stars": stars(p_joint),
        "intercept": float(f.params["const"]), "se_intercept": float(f.bse["const"]),
        "p_intercept": float(f.pvalues["const"]), "r_squared": float(f.rsquared),
        "regressor_mean": xbar, "fitted_at_mean": fit_mean,
        "gap_at_mean": fit_mean - xbar,
        "geometric_ratio": float(np.exp(fit_mean - xbar)) if is_log else np.nan,
        "first_date": str(w["quote_date"].min()), "last_date": str(w["quote_date"].max()),
    }


def same(a, b):
    """True if a and b are both missing, or equal within the relative tolerance CROSS_RTOL."""
    if pd.isna(a) and pd.isna(b):
        return True
    return bool(np.isclose(float(a), float(b), rtol=CROSS_RTOL, atol=0.0))


def fmt(v, prec):
    """A value as text for the comparison with the thesis: "dN" = N decimals, "sN" = N significant
    digits; any other precision gives the value as it is.
    """
    if prec.startswith("d"):
        return f"{float(v):.{int(prec[1:])}f}"
    if prec.startswith("s"):
        return f"{float(v):.{int(prec[1:]) - 1}e}"
    return str(v)


def mz_ex_ante():
    """Part 6: the ex ante Mincer-Zarnowitz regressions (Table 5.4, on MFIV_0931) and those on
    MFIV^ses (Table 5.3) on every sample, Cook's distance of the ex ante regression, the log ratio
    ln(RV/X) and the figures quoted in the text. The MFIV^ses rows are checked against the saved
    outputs of parts 1 and 2 and of step 13, and every printed value against the thesis. Writes
    seven files and prints a verdict.
    """
    print("=" * 120)
    print("EX ANTE MINCER-ZARNOWITZ (TABLE 5.4) AND DAILY LOG GAP")
    print("=" * 120)

    # Read the panel: the needed columns, the days of the year in date order, as numbers.
    panel_file = path(DAILY_PANEL)
    require(panel_file)

    raw = pd.read_csv(panel_file, dtype=str, keep_default_na=False)
    missing_cols = [c for c in NEEDED_EX_ANTE if c not in raw.columns]
    if missing_cols:
        raise ValueError(f"Columns missing from the panel: {missing_cols}")
    panel = raw[NEEDED_EX_ANTE].copy()
    panel["quote_date"] = clean_date_series(panel["quote_date"])
    panel = panel[panel["quote_date"].notna() & panel["quote_date"].str.startswith(YEAR)]
    panel = panel.sort_values("quote_date").reset_index(drop=True)
    for c in NEEDED_EX_ANTE[1:]:
        panel[c] = to_numeric_col(panel, c)

    # Integrity: 250 unique sessions, positive values, and RV_lag1 missing only on the first day.
    if len(panel) != EXPECTED_ROWS or not panel["quote_date"].is_unique:
        raise ValueError(f"The panel has {len(panel)} rows (expected {EXPECTED_ROWS}) or repeated dates.")
    core = ["RV_t", "MFIV_0931", "MFIV_session_t", "tau_open"]
    if panel[core].isna().any().any() or not (panel[core] > 0).all().all():
        raise ValueError("Missing or non-positive values in RV_t, MFIV_0931, MFIV_session_t or tau_open.")
    if int(panel["RV_lag1"].notna().sum()) != EXPECTED_ROWS - 1:
        raise ValueError("RV_lag1 should be missing only in the first session.")

    # Logs, and the April sessions (21 expected).
    for c in ["RV_t", "MFIV_0931", "MFIV_session_t"]:
        make_log_column(panel, c, f"log_{c}")

    april = panel["quote_date"].str.startswith(f"{YEAR}-04")
    if int(april.sum()) != EXPECTED_APRIL:
        raise ValueError(f"April sessions: {int(april.sum())}, expected {EXPECTED_APRIL}.")

    # Regimes as in part 2: terciles of the mean RV of the five previous sessions; the first five
    # sessions have none.
    panel["regime_var"] = panel["RV_t"].rolling(REGIME_WINDOW).mean().shift(1)
    panel["regime"] = pd.qcut(panel["regime_var"], 3, labels=REGIME_LABELS).astype(object)
    n_no_regime = int(panel["regime"].isna().sum())
    if n_no_regime != REGIME_WINDOW:
        raise ValueError(f"{n_no_regime} sessions without a regime, expected {REGIME_WINDOW}.")
    regime_counts = panel["regime"].value_counts().reindex(REGIME_LABELS)
    print(f"Panel: {len(panel)} sessions, {int(april.sum())} in April; "
          f"regimes {regime_counts.to_dict()}, {n_no_regime} initial sessions without a regime.")

    # The five samples.
    subsamples = {
        "intero": panel,
        "calmo": panel[panel["regime"] == "calmo"],
        "intermedio": panel[panel["regime"] == "intermedio"],
        "agitato": panel[panel["regime"] == "agitato"],
        "senza_aprile": panel[~april],
    }

    # 1. Mincer-Zarnowitz: Table 5.4 (MFIV_0931) and Table 5.3 (MFIV_session_t), both forms, every
    # sample.
    rows = []
    for reg, table in REGRESSORS:
        for form, dep, x in (("levels", "RV_t", reg), ("log", "log_RV_t", f"log_{reg}")):
            for s in SAMPLES:
                rows.append({"tabella_tesi": table, "regressor": reg, "form": form, "sample": s,
                             **mincer_zarnowitz_ex_ante(subsamples[s], dep, x)})
    mz = pd.DataFrame(rows)
    mz.to_csv(OUTPUT_DIR / OUT_MZ, index=False)

    def mzrow(reg, form, s):
        """The one row of the Mincer-Zarnowitz table for a regressor, form and sample."""
        r = mz[(mz["regressor"] == reg) & (mz["form"] == form) & (mz["sample"] == s)]
        assert len(r) == 1
        return r.iloc[0]

    # The table on screen.
    print()
    print("TABLE 5.4: RV_d on MFIV_d(09:31)            (and, below, Table 5.3 on MFIV^ses_d)")
    show = mz[["tabella_tesi", "form", "sample", "n", "nw_lag_L", "slope", "se_slope", "t_slope_vs_1",
               "F_joint", "stars", "intercept", "se_intercept", "geometric_ratio"]]
    print(show.to_string(index=False, float_format=lambda v: f"{v:.4g}"))

    # 2. Cook's distance of the ex ante regression, on plain OLS as in part 1, ranked from the
    # largest down.
    cook_frames = []
    for form, dep, x in (("levels", "RV_t", "MFIV_0931"), ("log", "log_RV_t", "log_MFIV_0931")):
        ols = sm.OLS(panel[dep].astype(float), sm.add_constant(panel[x].astype(float))).fit()
        infl = OLSInfluence(ols)
        cf = pd.DataFrame({
            "regressor": "MFIV_0931", "form": form, "quote_date": panel["quote_date"],
            "cooks_distance": infl.cooks_distance[0], "leverage": infl.hat_matrix_diag,
            "student_resid": infl.resid_studentized_internal,
        }).sort_values("cooks_distance", ascending=False).reset_index(drop=True)
        cf.insert(3, "rank", np.arange(1, len(cf) + 1))
        cook_frames.append(cf)
    cook = pd.concat(cook_frames, ignore_index=True)
    cook.to_csv(OUTPUT_DIR / OUT_COOK, index=False)
    cook_lev = cook[cook["form"] == "levels"].reset_index(drop=True)
    print()
    print("Cook, ex ante in levels, top 3:",
          "; ".join(f"{r.quote_date} {r.cooks_distance:.3f}" for r in cook_lev.head(3).itertuples()))

    # 3. The log ratio ln(RV/X) and the Jensen gap, on the full sample and without April: mean,
    # variance and standard deviation of the log ratio (ddof = 1), geometric ratio, mean and median
    # of the daily ratios, and the ratio of the two means.
    jrows = []
    for reg, _ in REGRESSORS:
        for s, sel in (("intero", np.ones(len(panel), bool)), ("senza_aprile", (~april).to_numpy())):
            rv = panel.loc[sel, "RV_t"].to_numpy(float)
            xx = panel.loc[sel, reg].to_numpy(float)
            ratio = rv / xx
            lr = np.log(ratio)
            jrows.append({
                "regressor": reg, "sample": s, "n": int(len(lr)),
                "mean_log_ratio": float(lr.mean()), "var_log_ratio": float(lr.var(ddof=1)),
                "sd_log_ratio": float(lr.std(ddof=1)), "geometric_ratio": float(np.exp(lr.mean())),
                "mean_of_ratios": float(ratio.mean()), "median_ratio": float(np.median(ratio)),
                "ratio_of_sample_means": float(rv.mean() / xx.mean()),
                "min_log_ratio": float(lr.min()), "max_log_ratio": float(lr.max()),
            })
    jensen = pd.DataFrame(jrows)
    jensen.to_csv(OUTPUT_DIR / OUT_JENSEN, index=False)

    def jrow(reg, s):
        """The one row of the log-ratio table for a regressor and sample."""
        r = jensen[(jensen["regressor"] == reg) & (jensen["sample"] == s)]
        assert len(r) == 1
        return r.iloc[0]

    print()
    print("LOG RATIO ln(RV_d / X_d) (variance and standard deviation with ddof = 1)")
    print(jensen.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # One row per session: regime, April flag, the two log ratios and the annualized volatilities
    # in per cent.
    by_day = panel[["quote_date", "regime", "regime_var", "RV_t", "MFIV_0931", "MFIV_session_t",
                    "tau_open"]].copy()
    by_day.insert(1, "april", april.astype(int).to_numpy())
    by_day["log_ratio_open"] = np.log(by_day["RV_t"] / by_day["MFIV_0931"])
    by_day["log_ratio_ses"] = np.log(by_day["RV_t"] / by_day["MFIV_session_t"])
    by_day["ann_vol_implied_open_pct"] = 100.0 * np.sqrt(by_day["MFIV_0931"] / by_day["tau_open"])
    by_day["ann_vol_realized_pct"] = 100.0 * np.sqrt(by_day["RV_t"] / by_day["tau_open"])
    by_day.to_csv(OUTPUT_DIR / OUT_BY_DAY, index=False)

    # 4. The figures quoted in the text, one row each.
    facts = []

    def fact(voce, valore, dettaglio=""):
        """Add one figure of the text to the facts table."""
        facts.append({"voce": voce, "valore": valore, "dettaglio": dettaglio})

    # The two most extreme sessions against the opening price, and whether they are in April.
    lo_open = by_day.loc[by_day["log_ratio_open"].idxmin()]
    hi_open = by_day.loc[by_day["log_ratio_open"].idxmax()]
    fact("log_ratio_open_min", lo_open["log_ratio_open"], f"{lo_open['quote_date']}, aprile={lo_open['april']}")
    fact("log_ratio_open_max", hi_open["log_ratio_open"], f"{hi_open['quote_date']}, aprile={hi_open['april']}")
    fact("extreme_open_sessions_in_april", int(lo_open["april"]) + int(hi_open["april"]),
         "numero di sessioni di aprile fra le due piu' estreme contro il prezzo di apertura")

    # How many April sessions sit between the 10th and the 90th percentile of each log ratio.
    for col, lab in (("log_ratio_open", "open"), ("log_ratio_ses", "ses")):
        q_lo, q_hi = by_day[col].quantile(list(BODY_QUANTILES))
        a = by_day.loc[by_day["april"] == 1, col]
        fact(f"april_inside_p10_p90_{lab}", int(((a >= q_lo) & (a <= q_hi)).sum()),
             f"su {len(a)} sessioni di aprile; p10 {q_lo:.4f}, p90 {q_hi:.4f}")

    # Days with the opening price above the realized variance, and the highest realized and implied
    # volatilities.
    n_open_above = int((by_day["MFIV_0931"] > by_day["RV_t"]).sum())
    fact("days_opening_price_above_realized", n_open_above, f"su {len(by_day)} sessioni")

    i_rv = by_day["ann_vol_realized_pct"].idxmax()
    i_iv = by_day["ann_vol_implied_open_pct"].idxmax()
    fact("max_ann_vol_realized_pct", by_day.loc[i_rv, "ann_vol_realized_pct"], by_day.loc[i_rv, "quote_date"])
    fact("ann_vol_implied_open_same_day_pct", by_day.loc[i_rv, "ann_vol_implied_open_pct"], by_day.loc[i_rv, "quote_date"])
    fact("max_ann_vol_implied_open_pct", by_day.loc[i_iv, "ann_vol_implied_open_pct"], by_day.loc[i_iv, "quote_date"])
    highest_is_rv = bool(by_day.loc[i_rv, "ann_vol_realized_pct"] > by_day.loc[i_iv, "ann_vol_implied_open_pct"])
    fact("highest_point_is_realized", int(highest_is_rv), "1 = il punto piu' alto delle due serie e' la realizzata")

    # Regimes of the April sessions, Cook's distance of the two most influential days, and the
    # range of the ex ante geometric ratio over the other four samples.
    april_regimes = by_day.loc[by_day["april"] == 1, "regime"].value_counts(dropna=False)
    fact("april_sessions_in_agitato", int(april_regimes.get("agitato", 0)), f"su {int(april.sum())}")
    fact("sessions_with_regime", int(panel["regime"].notna().sum()), str(regime_counts.to_dict()))
    fact("sessions_without_regime", n_no_regime, "prime sessioni senza 5 sessioni precedenti")
    fact("cook_max_ex_ante_levels", cook_lev.loc[0, "cooks_distance"], cook_lev.loc[0, "quote_date"])
    fact("cook_second_ex_ante_levels", cook_lev.loc[1, "cooks_distance"], cook_lev.loc[1, "quote_date"])
    other = mz[(mz["regressor"] == "MFIV_0931") & (mz["form"] == "log") & (mz["sample"] != "intero")]
    fact("geometric_ratio_open_other_min", other["geometric_ratio"].min(),
         other.loc[other["geometric_ratio"].idxmin(), "sample"])
    fact("geometric_ratio_open_other_max", other["geometric_ratio"].max(),
         other.loc[other["geometric_ratio"].idxmax(), "sample"])
    facts_df = pd.DataFrame(facts)
    facts_df.to_csv(OUTPUT_DIR / OUT_FACTS, index=False)
    print()
    print("FIGURES QUOTED IN THE TEXT")
    print(facts_df.to_string(index=False))

    # 5. Cross-check: the MFIV^ses rows against the saved outputs of part 1 ("29"), part 2 ("30")
    # and step 13 ("27").
    for p in (path(RESULTS_27), path(MZ_29), path(MZ_30)):
        require(p)
    r27 = pd.read_csv(path(RESULTS_27))
    m29 = pd.read_csv(path(MZ_29))
    m30 = pd.read_csv(path(MZ_30))
    cross = []

    def cross_add(fonte, chiave, campo, salvato, calcolato):
        """Add one comparison between a saved value and the one computed here."""
        cross.append({"fonte": fonte, "chiave": chiave, "campo": campo, "valore_salvato": salvato,
                      "valore_49": calcolato, "esito": "OK" if same(salvato, calcolato) else "DIVERSO"})

    # For each form: the rows of 29 on the full sample and without April (named full and no_april
    # there), the rows of 30 on the full sample and the regimes, and the intercept of A1_ses from
    # 27.
    SUB29 = {"intero": "full", "senza_aprile": "no_april"}
    for form in ("levels", "log"):
        for s, s29 in SUB29.items():
            mine = mzrow("MFIV_session_t", form, s)
            r = m29[(m29["form"] == form) & (m29["subsample"] == s29)].iloc[0]
            for c29, c49 in (("n", "n"), ("a", "intercept"), ("b", "slope"), ("se_b", "se_slope"),
                             ("t_b_vs_1", "t_slope_vs_1"), ("F_joint", "F_joint"), ("p_joint", "p_joint"),
                             ("gap_at_mean", "gap_at_mean"), ("ratio_RV_over_MFIV", "geometric_ratio")):
                cross_add("29", f"{form}/{s}", c49, r[c29], mine[c49])
        for s in ("intero", "calmo", "intermedio", "agitato"):
            mine = mzrow("MFIV_session_t", form, s)
            r = m30[(m30["form"] == form) & (m30["sample"] == s)].iloc[0]
            for c30, c49 in (("n", "n"), ("slope", "slope"), ("se_slope", "se_slope"), ("F", "F_joint"),
                             ("p_F", "p_joint"), ("ratio_at_mean", "geometric_ratio")):
                cross_add("30", f"{form}/{s}", c49, r[c30], mine[c49])
        mine = mzrow("MFIV_session_t", form, "intero")
        r = r27[(r27["specification"] == "A1_ses") & (r27["form"] == form) & (r27["term"] == "const")].iloc[0]
        for c27, c49 in (("coef", "intercept"), ("se_nw", "se_intercept"), ("p_value", "p_intercept"),
                         ("r_squared", "r_squared"), ("n", "n"), ("nw_lag_L", "nw_lag_L")):
            cross_add("27", f"A1_ses/{form}/const", c49, r[c27], mine[c49])
    # Write the cross-check and print any difference.
    cross_df = pd.DataFrame(cross)
    cross_df.to_csv(OUTPUT_DIR / OUT_CROSS, index=False)
    n_cross_bad = int((cross_df["esito"] != "OK").sum())
    print()
    print(f"CROSS-CHECK OF MFIV^ses AGAINST 27/29/30: {len(cross_df) - n_cross_bad} OK, "
          f"{n_cross_bad} DIFFERENT (relative tolerance {CROSS_RTOL:g})")
    if n_cross_bad:
        print(cross_df[cross_df["esito"] != "OK"].to_string(index=False))

    # 6. Comparison with the values printed in the thesis. pagina: the printed page number (+4 in
    # the PDF). Precision: "dN" = N decimals, "sN" = N significant digits, "esatto" = integer or
    # text, "logico" = a condition stated in the text, checked here.
    checks = []

    def check(pagina, voce, tesi, calcolato, prec, nota=""):
        """Add one comparison with the thesis. With "dN" or "sN" the two values must match once
        rounded, with "esatto" they must be the same text; with "logico" tesi is whether a
        condition of the text holds, and the computed value and the condition go in the row as
        notes.
        """
        if prec == "logico":
            ok = bool(tesi)
            tesi_txt, calc_txt = nota, calcolato
            nota_out = ""
        else:
            tesi_txt, calc_txt, nota_out = tesi, calcolato, nota
            if prec == "esatto":
                ok = str(tesi) == str(calcolato)
            else:
                ok = fmt(tesi, prec) == fmt(calcolato, prec)
        checks.append({"pagina": pagina, "voce": voce, "valore_tesi": tesi_txt, "valore_calcolato": calc_txt,
                       "precisione": prec, "esito": "OK" if ok else "DIVERSO", "nota": nota_out})

    # Tables 5.3 and 5.4: n, slope, se, t(slope = 1), F, stars.
    for (reg, pag, lab), cells in TABLE_PRINTED.items():
        for (form, s), (n, b, se, t, F, st) in cells.items():
            r = mzrow(reg, form, s)
            k = f"{lab} {form} {s}"
            check(pag, f"{k}: n", n, int(r["n"]), "esatto")
            check(pag, f"{k}: pendenza", b, r["slope"], "d3")
            check(pag, f"{k}: se", se, r["se_slope"], "d3")
            check(pag, f"{k}: t(pendenza=1)", t, r["t_slope_vs_1"], "d2")
            check(pag, f"{k}: F congiunta", F, r["F_joint"], "d2")
            check(pag, f"{k}: stelle F", st, r["stars"], "esatto", f"p = {r['p_joint']:.3g}")

    # The note of Table 5.3.
    ses_lev, ses_log = mzrow("MFIV_session_t", "levels", "intero"), mzrow("MFIV_session_t", "log", "intero")
    check(41, "Tab. 5.3 nota: sessioni con regime", 245, int(panel["regime"].notna().sum()), "esatto")
    check(41, "Tab. 5.3 nota: ritardo NW, campione intero", 4, int(ses_lev["nw_lag_L"]), "esatto")
    check(41, "Tab. 5.3 nota: ritardo NW, regimi", 3,
          int(mz[mz["sample"].isin(REGIME_LABELS)]["nw_lag_L"].max()), "esatto",
          "massimo sui regimi (min = %d)" % int(mz[mz["sample"].isin(REGIME_LABELS)]["nw_lag_L"].min()))
    check(41, "Tab. 5.3 nota: intercetta livelli", -3.02e-5, ses_lev["intercept"], "s3")
    check(41, "Tab. 5.3 nota: se intercetta livelli", 1.12e-5, ses_lev["se_intercept"], "s3")
    check(41, "Tab. 5.3 nota: p intercetta livelli", 0.007, ses_lev["p_intercept"], "d3")
    check(41, "Tab. 5.3 nota: intercetta log", 0.136, ses_log["intercept"], "d3")
    check(41, "Tab. 5.3 nota: se intercetta log", 0.260, ses_log["se_intercept"], "d3")
    check(41, "Tab. 5.3 nota: p intercetta log", 0.602, ses_log["p_intercept"], "d3")
    check(41, "Tab. 5.3 nota: rapporto geometrico intero", 0.794, ses_log["geometric_ratio"], "d3")
    reg_ses = mz[(mz["regressor"] == "MFIV_session_t") & (mz["form"] == "log") & mz["sample"].isin(REGIME_LABELS)]
    check(41, "Tab. 5.3 nota: rapporto geometrico regimi, minimo", 0.774, reg_ses["geometric_ratio"].min(), "d3")
    check(41, "Tab. 5.3 nota: rapporto geometrico regimi, massimo", 0.798, reg_ses["geometric_ratio"].max(), "d3")
    check(41, "Tab. 5.3 nota: rapporto geometrico senza aprile", 0.795,
          mzrow("MFIV_session_t", "log", "senza_aprile")["geometric_ratio"], "d3")

    # The note of Table 5.4.
    ea_lev, ea_log = mzrow("MFIV_0931", "levels", "intero"), mzrow("MFIV_0931", "log", "intero")
    check(42, "Tab. 5.4 nota: intercetta livelli", -3.83e-5, ea_lev["intercept"], "s3")
    check(42, "Tab. 5.4 nota: se intercetta livelli", 1.33e-5, ea_lev["se_intercept"], "s3")
    check(42, "Tab. 5.4 nota: intercetta log", 0.182, ea_log["intercept"], "d3")
    check(42, "Tab. 5.4 nota: se intercetta log", 0.416, ea_log["se_intercept"], "d3")
    check(42, "Tab. 5.4 nota: distanza di Cook massima (livelli, intero)", 25.6, cook_lev.loc[0, "cooks_distance"], "d1")
    check(42, "Tab. 5.4 nota: giorno della distanza di Cook massima", "2025-04-07", cook_lev.loc[0, "quote_date"], "esatto")
    check(42, "Tab. 5.4 nota: rapporto geometrico intero", 0.712, ea_log["geometric_ratio"], "d3")
    check(42, "Tab. 5.4 nota: rapporto geometrico altri campioni, minimo", 0.695, other["geometric_ratio"].min(), "d3")
    check(42, "Tab. 5.4 nota: rapporto geometrico altri campioni, massimo", 0.725, other["geometric_ratio"].max(), "d3")

    # Figures 5.1, 5.2 and 5.3.
    for s, v in (("intero", 1.04), ("calmo", 1.04), ("intermedio", 1.03), ("agitato", 1.05)):
        check(42, f"Fig. 5.1 legenda: pendenza log MFIV^ses, {s}", v, mzrow("MFIV_session_t", "log", s)["slope"], "d2")
    check(42, "Fig. 5.1 legenda: prime cinque sessioni senza regime", 5, n_no_regime, "esatto")
    n_apr_ag = int(april_regimes.get("agitato", 0))
    check(42, "Fig. 5.1 legenda: 'April 2025 (agitated regime)'", n_apr_ag == int(april.sum()),
          f"{n_apr_ag} di {int(april.sum())} nel regime agitato", "logico", "tutte le sessioni di aprile nel regime agitato")
    check(43, "Fig. 5.2 legenda: sessioni di aprile", 21, int(april.sum()), "esatto")
    check(43, "Fig. 5.3 titolo (a): rapporto geometrico, prezzo di apertura", 0.712,
          jrow("MFIV_0931", "intero")["geometric_ratio"], "d3")
    check(43, "Fig. 5.3 titolo (b): rapporto geometrico, MFIV^ses", 0.794,
          jrow("MFIV_session_t", "intero")["geometric_ratio"], "d3")
    check(43, "Fig. 5.3 legenda: altre sessioni", 229, int((~april).sum()), "esatto")
    check(43, "Fig. 5.3 legenda: sessioni di aprile", 21, int(april.sum()), "esatto")

    # Text of section 4.1: number of sessions.
    check(30, "Sez. 4.1: sessioni del disegno A", 250, len(panel), "esatto")
    check(30, "Sez. 4.1: sessioni con RV_{d-1}", 249, int(panel["RV_lag1"].notna().sum()), "esatto")

    # Text of section 5.1.
    b_na = mzrow("MFIV_0931", "levels", "senza_aprile")
    check(40, "Sez. 5.1: pendenza ex ante senza aprile ('about 0.78')", 0.78, b_na["slope"], "d2")
    check(40, "Sez. 5.1: senza aprile significativamente sotto uno", b_na["t_slope_vs_1"] < -1.96,
          f"t = {b_na['t_slope_vs_1']:.2f}", "logico", "t(pendenza=1) < -1.96")
    c_b, i_b, a_b = (mzrow("MFIV_0931", "levels", s)["slope"] for s in ("calmo", "intermedio", "agitato"))
    check(40, "Sez. 5.1: regimi calmo e intermedio sotto uno, agitato no", (c_b < 1) and (i_b < 1) and (a_b >= 1),
          f"{c_b:.3f}, {i_b:.3f}, {a_b:.3f}", "logico", "pendenze ex ante in livelli: calmo < 1, intermedio < 1, agitato >= 1")
    s_full, s_c, s_i, s_na = (mzrow("MFIV_session_t", "levels", s)["slope"]
                              for s in ("intero", "calmo", "intermedio", "senza_aprile"))
    check(40, "Sez. 5.1: MFIV^ses, pendenza intera sopra uno, fuori dal regime agitato e senza aprile sotto",
          (s_full > 1) and (s_c < 1) and (s_i < 1) and (s_na < 1),
          f"{s_full:.3f}; {s_c:.3f}, {s_i:.3f}; {s_na:.3f}", "logico", "intero > 1; calmo, intermedio, senza aprile < 1")
    check(40, "Sez. 5.1: test congiunti rifiutati in ogni campione (Tab. 5.3 e 5.4, senza RV a 5 min)",
          bool((mz["p_joint"] < 0.05).all()), f"p massimo {mz['p_joint'].max():.3g}", "logico", "tutti i p congiunti < 0.05")
    check(40, "Sez. 5.1: prezzo di apertura sopra la realizzata 'on most days'", n_open_above > len(panel) / 2,
          f"{n_open_above} di {len(panel)}", "logico", "piu' della meta' dei giorni")
    check(40, "Sez. 5.1: volatilita' realizzata del 7 aprile, annualizzata ('about 200 percent')", 200,
          by_day.loc[i_rv, "ann_vol_realized_pct"], "d0", f"giorno del massimo: {by_day.loc[i_rv, 'quote_date']}")
    check(40, "Sez. 5.1: il massimo delle due serie e' la realizzata del 7 aprile",
          highest_is_rv and by_day.loc[i_rv, "quote_date"] == "2025-04-07",
          f"realizzata {by_day.loc[i_rv, 'ann_vol_realized_pct']:.1f}% il {by_day.loc[i_rv, 'quote_date']}; "
          f"implicita massima {by_day.loc[i_iv, 'ann_vol_implied_open_pct']:.1f}% il {by_day.loc[i_iv, 'quote_date']}",
          "logico", "massimo delle due serie = realizzata del 7 aprile")
    check(40, "Sez. 5.1: realizzata del 7 aprile sopra il suo prezzo di apertura",
          by_day.loc[i_rv, "ann_vol_realized_pct"] > by_day.loc[i_rv, "ann_vol_implied_open_pct"],
          f"{by_day.loc[i_rv, 'ann_vol_realized_pct']:.1f}% contro {by_day.loc[i_rv, 'ann_vol_implied_open_pct']:.1f}%",
          "logico", "realizzata > implicita di apertura")
    check(40, "Sez. 5.1: rapporto geometrico contro MFIV^ses (circa)", 0.79, jrow("MFIV_session_t", "intero")["geometric_ratio"], "d2")
    check(40, "Sez. 5.1: rapporto geometrico contro l'apertura (circa)", 0.71, jrow("MFIV_0931", "intero")["geometric_ratio"], "d2")
    check(40, "Sez. 5.1: scarto del log-rapporto, apertura (circa)", 0.48, jrow("MFIV_0931", "intero")["sd_log_ratio"], "d2", "ddof = 1")
    check(40, "Sez. 5.1: scarto del log-rapporto, MFIV^ses (circa)", 0.34, jrow("MFIV_session_t", "intero")["sd_log_ratio"], "d2", "ddof = 1")
    check(40, "Sez. 5.1: media dei rapporti giornalieri, apertura", 0.81, jrow("MFIV_0931", "intero")["mean_of_ratios"], "d2")
    check(40, "Sez. 5.1: media dei rapporti giornalieri, MFIV^ses", 0.84, jrow("MFIV_session_t", "intero")["mean_of_ratios"], "d2")
    n_body_open = int(facts_df.loc[facts_df["voce"] == "april_inside_p10_p90_open", "valore"].iloc[0])
    n_body_ses = int(facts_df.loc[facts_df["voce"] == "april_inside_p10_p90_ses", "valore"].iloc[0])
    check(40, "Sez. 5.1: sessioni di aprile 'mostly in the body' (fra 10o e 90o percentile)",
          min(n_body_open, n_body_ses) > int(april.sum()) / 2,
          f"apertura {n_body_open} di 21, MFIV^ses {n_body_ses} di 21", "logico", "piu' della meta' in entrambi i pannelli")

    # Text of section 5.1: the log ratio and the extreme sessions.
    check(41, "Sez. 5.1: varianza log-rapporto apertura, senza aprile (primo numero)", 0.237,
          jrow("MFIV_0931", "senza_aprile")["var_log_ratio"], "d3", "ddof = 1")
    check(41, "Sez. 5.1: varianza log-rapporto apertura, campione intero (secondo numero)", 0.234,
          jrow("MFIV_0931", "intero")["var_log_ratio"], "d3", "ddof = 1")
    check(41, "Sez. 5.1: varianza log-rapporto MFIV^ses, senza aprile (primo numero)", 0.115,
          jrow("MFIV_session_t", "senza_aprile")["var_log_ratio"], "d3", "ddof = 1")
    check(41, "Sez. 5.1: varianza log-rapporto MFIV^ses, campione intero (secondo numero)", 0.116,
          jrow("MFIV_session_t", "intero")["var_log_ratio"], "d3", "ddof = 1")
    check(41, "Sez. 5.1: sessione piu' estrema in basso contro l'apertura ('near -2')", -2,
          lo_open["log_ratio_open"], "d0", lo_open["quote_date"])
    check(41, "Sez. 5.1: sessione piu' estrema in alto contro l'apertura ('near +2')", 2,
          hi_open["log_ratio_open"], "d0", hi_open["quote_date"])
    check(41, "Sez. 5.1: le due sessioni piu' estreme non sono di aprile",
          int(lo_open["april"]) + int(hi_open["april"]) == 0,
          f"{lo_open['quote_date']}, {hi_open['quote_date']}", "logico", "nessuna delle due in aprile")
    check(41, "Sez. 5.1: RV a 5 minuti restringe il divario (0.811 contro 0.794): parte a 1 minuto", 0.794,
          ses_log["geometric_ratio"], "d3", "il valore a 5 minuti (0.811) e' della parte 2")

    # Text of sections 5.5, 6.1 and 6.4.
    check(51, "Sez. 5.5: il regime agitato contiene tutte le sessioni di aprile", n_apr_ag == int(april.sum()),
          f"{n_apr_ag} di {int(april.sum())}", "logico", "tutte le sessioni di aprile nel regime agitato")
    check(55, "Sez. 6.1: log-rapporto medio negativo con entrambe le misure",
          bool((jensen.loc[jensen["sample"] == "intero", "mean_log_ratio"] < 0).all()),
          "; ".join(f"{r.regressor} {r.mean_log_ratio:.4f}" for r in jensen[jensen["sample"] == "intero"].itertuples()),
          "logico", "media del log-rapporto < 0 per MFIV_0931 e MFIV^ses")
    check(55, "Sez. 6.1: rapporto 'about 0.79' (MFIV^ses)", 0.79, jrow("MFIV_session_t", "intero")["geometric_ratio"], "d2")
    check(55, "Sez. 6.1: rapporto 'about 0.71' (apertura)", 0.71, jrow("MFIV_0931", "intero")["geometric_ratio"], "d2")
    check(58, "Sez. 6.4: pendenza ex ante senza aprile 'about four fifths'", 0.8, b_na["slope"], "d1")

    # Write the comparison.
    chk = pd.DataFrame(checks)
    chk.to_csv(OUTPUT_DIR / OUT_THESIS, index=False)

    # Summary and verdict.
    n_ok = int((chk["esito"] == "OK").sum())
    n_bad = int((chk["esito"] != "OK").sum())
    print()
    print("=" * 120)
    print(f"COMPARISON WITH THE THESIS: {len(chk)} items, {n_ok} OK, {n_bad} DIFFERENT")
    if n_bad:
        print(chk[chk["esito"] != "OK"].to_string(index=False))
    print(f"Output in {OUTPUT_DIR}:")
    for f in (OUT_MZ, OUT_COOK, OUT_JENSEN, OUT_BY_DAY, OUT_FACTS, OUT_CROSS, OUT_THESIS):
        print(f"  {f}")
    if n_bad == 0 and n_cross_bad == 0:
        print("VERDICT: OK. Every value printed in the thesis matches, and the MFIV^ses rows "
              "reproduce the outputs of 13_daily_regressions and of parts 1 and 2.")
    else:
        print(f"VERDICT: TO BE CHECKED. {n_bad} values differ from the thesis, "
              f"{n_cross_bad} differences with the outputs of 27/29/30.")


def main():
    """Run the six parts in order."""
    daily_influence()
    regimes_rv5()
    bshort_rv5_diagnostic()
    fomc_cpi()
    gamma_sampling_frequency()
    mz_ex_ante()


if __name__ == "__main__":
    main()
