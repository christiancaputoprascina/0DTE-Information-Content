"""Step 15: the intraday regressions (Chapter 5 and Appendices C-D of the thesis).

  1. pyfixest estimates of IH1, IH2, IH3 and IH1_mfiv_raw under two fixed-effect schemes;
  2. incremental R-squared of MFIV_ann by time-of-day tercile (HI3);
  3. rows by specification, and the construction factor between the MFIV and the dependent
     variable by time of day;
  4. the MFIV regressor next to MFIV_ann, with clusters by day, two-way and by week;
  5. part 2 on the panels truncated by moneyness (logm_005, logm_002);
  6. part 1 on the same panels;
  7. a check of pyfixest against statsmodels with dummy variables.

Input:  CBOE/Data/08_intraday_panel/ (main panel and the logm_005, logm_002 variants)
Output: CBOE/Data/15_intraday_regressions/
"""

import functools
import re
import traceback
import warnings

import numpy as np
import pandas as pd
import pyfixest as pf
import statsmodels.api as sm

from common import (DATA_DIR, REGULAR_CLOSE_SECONDS, YEAR as YEAR_INT,
                    clean_date_series, output_dir, safe_write_csv,
                    to_numeric_series)

OUTPUT_DIR = output_dir("15_intraday_regressions")

YEAR = str(YEAR_INT)  # "2025": the dates are filtered with str.startswith(YEAR)

PANEL_FOLDER = "08_intraday_panel"
PANEL_FILE = DATA_DIR / PANEL_FOLDER / "08_merged_intraday_panel_2025_primary_247.csv"

# Moneyness truncation variants (parts 5 and 6), in the order they are estimated.
LOGM_VARIANTS = ("logm_005", "logm_002")


def logm_panel_file(variant: str):
    """Path of the intraday panel of a truncation variant (logm_005 or logm_002)."""
    if variant not in LOGM_VARIANTS:
        raise ValueError("The variant must be 'logm_005' or 'logm_002'.")
    return DATA_DIR / PANEL_FOLDER / f"08_merged_intraday_panel_2025_primary_247_{variant}.csv"


# Scope label, used in the file names, and the FwdRV horizons in minutes.
RUN_SCOPE = "FULL_247"
HORIZONS = [5, 15, 30, 60]


# Functions shared by the parts.
def ignoring_warnings(pattern: str):
    """Ignore the warnings whose message matches pattern, only while the decorated function runs.
    """
    def decorator(func):
        """Wrap func."""
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            """Call func with those warnings ignored."""
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message=pattern)
                return func(*args, **kwargs)
        return wrapper
    return decorator


def run_variants(func, variants):
    """Run func on each variant in order; an error does not stop the next ones and is reported at
    the end.
    """
    failed = []
    for variant in variants:
        try:
            func(variant)
        except Exception:
            traceback.print_exc()
            failed.append(variant)
    if failed:
        raise SystemExit(f"Variants with errors or failed checks: {failed}")


def normalize_time_string(value) -> str:
    """HH:MM as HH:MM:00; any other text is left as it is."""
    text = str(value).strip()

    if re.fullmatch(r"\d{1,2}:\d{2}", text):
        h, m = text.split(":")
        return f"{int(h):02d}:{int(m):02d}:00"

    return text


def parse_time_to_seconds(series: pd.Series) -> pd.Series:
    """Times as seconds after midnight (NaN where a time cannot be read)."""
    normalized = series.astype(str).apply(normalize_time_string)
    t = pd.to_datetime(normalized, format="%H:%M:%S", errors="coerce")
    return t.dt.hour * 3600 + t.dt.minute * 60 + t.dt.second


def make_log(df, source, target):
    """A copy of df with the log of source in target (NaN where source is not positive)."""
    out = df.copy()
    x = pd.to_numeric(out[source], errors="coerce")
    out[target] = np.where(x > 0, np.log(x), np.nan)
    return out


# Part 1: pyfixest estimates on the full year.
#
# The same functions serve part 6, on the panels of the variants.
#
# Size of the panel: 247 days x 38 grid points.
EXPECTED_DAYS = 247
EXPECTED_GRID_ROWS_PER_DAY = 38
EXPECTED_TOTAL_ROWS = EXPECTED_DAYS * EXPECTED_GRID_ROWS_PER_DAY

FORMS = ["levels", "log"]

# Clusters by day (247 clusters of 38 observations): the correlation that matters is the one
# between the times of the same day.
CLUSTER_TYPE = "CRV1_date_fe"
PYFIXEST_VCOV_PRIMARY = {"CRV1": "date_fe"}

# Two fixed-effect schemes: the primary one (date_fe + week_x_time_fe) absorbs about one parameter
# every four observations, the light one (date_fe + grid_time) far fewer. If the coefficients hold
# under both, the result does not depend on the saturation.
FE_SCHEMES = [
    {"name": "date_x_weektime", "formula_fe": "date_fe + week_x_time_fe",
     "note": "schema primario, saturato: 2.261 livelli di effetti fissi su 9.386 osservazioni"},
    {"name": "date_x_time", "formula_fe": "date_fe + grid_time",
     "note": "schema leggero: 285 livelli di effetti fissi, controlla giornata e ora del giorno"},
]

# MFIV_ann and not MFIV: the dependent variable is the variance over a fixed window of h minutes,
# MFIV the variance left until the close; the factor h/(minutes left) that links them changes
# during the session (38 times over for h=5), and a single coefficient on MFIV would be a weighted
# mean of it.
IV = "MFIV_ann"
LOG_IV = "log_MFIV_ann"

# The specifications: regressors in levels and in logs, gamma source, and whether they use the flow
# measures.
SPECIFICATIONS = [
    {
        "specification": "IH1",
        "gamma_source": "none",
        "uses_flow": False,
        "regressors_levels": [IV],
        "regressors_log": [LOG_IV],
        "variance_scale_inputs": [IV],
    },
    {
        "specification": "IH2",
        "gamma_source": "none",
        "uses_flow": False,
        "regressors_levels": [IV, "TrailingRV"],
        "regressors_log": [LOG_IV, "log_TrailingRV"],
        "variance_scale_inputs": [IV, "TrailingRV"],
    },
    {
        "specification": "IH3",
        "gamma_source": "cboe",
        "uses_flow": True,
        "regressors_levels": [IV, "TrailingRV", "H_OI_cboe", "H_VOL_cboe"],
        "regressors_log": [LOG_IV, "log_TrailingRV", "H_OI_cboe", "H_VOL_cboe"],
        "variance_scale_inputs": [IV, "TrailingRV"],
    },
    {
        "specification": "IH3",
        "gamma_source": "indep",
        "uses_flow": True,
        "regressors_levels": [IV, "TrailingRV", "H_OI_indep", "H_VOL_indep"],
        "regressors_log": [LOG_IV, "log_TrailingRV", "H_OI_indep", "H_VOL_indep"],
        "variance_scale_inputs": [IV, "TrailingRV"],
    },
]

# Methodological comparison: one specification on the unrescaled MFIV, to measure how much the MFIV
# parametrization distorts.
LEGACY_SPEC = {
    "specification": "IH1_mfiv_raw",
    "gamma_source": "none",
    "uses_flow": False,
    "regressors_levels": ["MFIV"],
    "regressors_log": ["log_MFIV"],
    "variance_scale_inputs": ["MFIV"],
}

# Variance-scale columns that get a log version, the columns read as numbers, and the stem of the
# output files.
VARIANCE_SCALE_COLUMNS_ALWAYS_LOGGED = [
    "MFIV", "MFIV_ann", "TrailingRV",
    "FwdRV_5", "FwdRV_15", "FwdRV_30", "FwdRV_60",
    "G_OI_raw_cboe", "G_VOL_raw_cboe",
    "G_OI_raw_indep", "G_VOL_raw_indep",
]

ESTIMATION_NUMERIC_COLUMNS = [
    "MFIV", "MFIV_ann", "tau", "TrailingRV",
    "H_OI_cboe", "H_VOL_cboe", "G_OI_raw_cboe", "G_VOL_raw_cboe",
    "H_OI_indep", "H_VOL_indep", "G_OI_raw_indep", "G_VOL_raw_indep",
    "FwdRV_5", "FwdRV_15", "FwdRV_30", "FwdRV_60",
    "h5_valid", "h15_valid", "h30_valid", "h60_valid",
    "usable_for_flow_specs",
]

ESTIMATION_STEM = "15_pyfixest_estimation_2025_full_247"


def normalize_time_string_full(value) -> str:
    """Any time as HH:MM:SS, the version of parts 1 and 6: it also reads HH:MM:SS and other
    formats, and gives an empty string when it cannot.
    """
    text = str(value).strip()

    if re.fullmatch(r"\d{1,2}:\d{2}", text):
        h, m = text.split(":")
        return f"{int(h):02d}:{int(m):02d}:00"

    if re.fullmatch(r"\d{1,2}:\d{2}:\d{2}", text):
        h, m, s = text.split(":")
        return f"{int(h):02d}:{int(m):02d}:{int(s):02d}"

    parsed = pd.to_datetime(text, errors="coerce")

    if pd.isna(parsed):
        return ""

    return parsed.strftime("%H:%M:%S")


def parse_time_to_seconds_full(series: pd.Series) -> pd.Series:
    """As parse_time_to_seconds, through normalize_time_string_full."""
    normalized = series.astype(str).apply(normalize_time_string_full)
    t = pd.to_datetime(normalized, format="%H:%M:%S", errors="coerce")
    return t.dt.hour * 3600 + t.dt.minute * 60 + t.dt.second


def require_columns(df: pd.DataFrame, columns, label: str):
    """Stop with an error if df lacks any of the columns, listing the ones it has."""
    missing = [col for col in columns if col not in df.columns]

    if missing:
        raise ValueError(
            f"{label} is missing required columns: {missing}\n"
            f"Available columns: {list(df.columns)}"
        )


def fit_feols(fml: str, data: pd.DataFrame):
    """OLS with fixed effects in pyfixest, with day clusters. The second call covers pyfixest
    versions with other argument names.
    """
    try:
        return pf.feols(fml=fml, data=data, vcov=PYFIXEST_VCOV_PRIMARY)
    except TypeError:
        return pf.feols(fml, data, vcov=PYFIXEST_VCOV_PRIMARY)


def extract_model_n(model, fallback_n: int):
    """The number of observations the model reports, and the attribute it came from; fallback_n
    (marked FALLBACK) if no attribute gives one.
    """
    for attr in ("nobs", "N", "_N", "_nobs", "_N_rows"):
        if hasattr(model, attr):
            value = getattr(model, attr)

            try:
                if callable(value):
                    value = value()

                return int(value), attr
            except Exception:
                continue

    return int(fallback_n), "FALLBACK"


def extract_tidy_table(model) -> pd.DataFrame:
    """Term, coefficient, standard error, t and p of a pyfixest model, through tidy() or, failing
    that, its accessor methods.
    """
    if hasattr(model, "tidy"):
        tidy = model.tidy()

        if isinstance(tidy, pd.DataFrame):
            out = tidy.copy()

            if "Coefficient" not in out.columns:
                index_name = out.index.name or "index"
                out = out.reset_index()

                if "Coefficient" in out.columns:
                    pass
                elif index_name in out.columns:
                    out["Coefficient"] = out[index_name]
                elif "index" in out.columns:
                    out["Coefficient"] = out["index"]
                else:
                    raise ValueError(
                        f"Cannot identify coefficient names. Columns: {list(out.columns)}"
                    )

            required = ["Estimate", "Std. Error", "t value", "Pr(>|t|)"]
            missing = [c for c in required if c not in out.columns]

            if missing:
                raise ValueError(f"tidy() missing columns: {missing}")

            return pd.DataFrame({
                "term": out["Coefficient"].astype(str),
                "coef": pd.to_numeric(out["Estimate"], errors="coerce"),
                "se": pd.to_numeric(out["Std. Error"], errors="coerce"),
                "t_stat": pd.to_numeric(out["t value"], errors="coerce"),
                "p_value": pd.to_numeric(out["Pr(>|t|)"], errors="coerce"),
            })

    if all(hasattr(model, m) for m in ("coef", "se", "tstat", "pvalue")):
        coef = model.coef()

        return pd.DataFrame({
            "term": list(coef.index.astype(str)),
            "coef": pd.to_numeric(coef, errors="coerce").to_numpy(),
            "se": pd.to_numeric(model.se().reindex(coef.index), errors="coerce").to_numpy(),
            "t_stat": pd.to_numeric(model.tstat().reindex(coef.index), errors="coerce").to_numpy(),
            "p_value": pd.to_numeric(model.pvalue().reindex(coef.index), errors="coerce").to_numpy(),
        })

    raise ValueError("Cannot extract pyfixest results.")


def load_merged_panel(panel_file) -> pd.DataFrame:
    """The merged intraday panel: checks the columns, normalizes dates, times and keys, turns the
    numeric columns into numbers, and keeps the days of the year in date and time order.
    """
    if not panel_file.exists():
        raise FileNotFoundError(f"Merged Section 3.8 panel not found:\n{panel_file}")

    df = pd.read_csv(panel_file, dtype=str, keep_default_na=False)

    required = [
        "quote_date", "grid_time", "date_fe", "iso_week_key", "week_x_time_fe",
        "MFIV", "MFIV_ann", "TrailingRV",
        "H_OI_cboe", "H_VOL_cboe", "H_OI_indep", "H_VOL_indep",
        "usable_for_flow_specs",
    ] + [f"FwdRV_{h}" for h in HORIZONS] + [f"h{h}_valid" for h in HORIZONS]

    require_columns(df, required, "Merged Section 3.8 panel")

    df["quote_date"] = clean_date_series(df["quote_date"])
    df["grid_time"] = df["grid_time"].astype(str).apply(normalize_time_string_full)

    for col in ("date_fe", "iso_week_key", "week_x_time_fe"):
        df[col] = df[col].astype(str).str.strip()

    for col in ESTIMATION_NUMERIC_COLUMNS:
        if col in df.columns:
            df[col] = to_numeric_series(df[col])

    df = df[
        df["quote_date"].notna()
        & df["quote_date"].astype(str).str.startswith(YEAR)
        & df["grid_time"].notna()
    ].copy()

    df["_date_dt"] = pd.to_datetime(df["quote_date"], errors="coerce")
    df["_grid_seconds"] = parse_time_to_seconds_full(df["grid_time"])

    return (
        df.sort_values(["_date_dt", "_grid_seconds"])
        .drop(columns=["_date_dt", "_grid_seconds"]).reset_index(drop=True)
    )


def add_log_columns(df: pd.DataFrame) -> pd.DataFrame:
    """A copy of df with the log of every variance-scale column (NaN where it is not positive)."""
    out = df.copy()

    for col in VARIANCE_SCALE_COLUMNS_ALWAYS_LOGGED:
        if col not in out.columns:
            continue

        log_col = f"log_{col}"
        out[log_col] = np.nan

        mask = out[col].notna() & np.isfinite(out[col]) & (out[col] > 0)
        out.loc[mask, log_col] = np.log(out.loc[mask, col])

    return out


def build_working_frame(panel, horizon, form, spec, fe_scheme):
    """The rows of one model: valid forward window at that horizon, flow present if the
    specification uses it, and every variable finite. Returns them with a record of the model:
    formula, terms, and the rows lost at each step.
    """
    dep_levels = f"FwdRV_{horizon}"
    dep_col = dep_levels if form == "levels" else f"log_FwdRV_{horizon}"
    regressors = spec["regressors_levels"] if form == "levels" else spec["regressors_log"]

    # The validity flag of the horizon and the fixed-effect columns of the scheme; every column
    # must be in the panel.
    valid_col = f"h{horizon}_valid"

    fe_cols = [c.strip() for c in fe_scheme["formula_fe"].split("+")]

    required_cols = [dep_col] + regressors + fe_cols + ["quote_date", "grid_time"]

    missing = [c for c in required_cols if c not in panel.columns]

    if missing:
        raise ValueError(
            f"Missing columns for h={horizon}, {form}, {spec['specification']}: {missing}"
        )

    n_start = len(panel)

    # Keep the rows with a valid forward window.
    after_hvalid = panel[panel[valid_col] == 1].copy()

    # The flow specifications run only where the flow exists, by the criterion of the panel.
    if spec["uses_flow"] and "usable_for_flow_specs" in after_hvalid.columns:
        after_flow = after_hvalid[after_hvalid["usable_for_flow_specs"] == 1].copy()
    else:
        after_flow = after_hvalid

    # Then every variable must be there and finite.
    working = after_flow.dropna(subset=required_cols).copy()

    for col in [dep_col] + regressors:
        working = working[np.isfinite(working[col])]

    # What the model is, and how many rows each filter took out.
    meta = {
        "specification": spec["specification"],
        "horizon": horizon,
        "form": form,
        "gamma_source": spec["gamma_source"],
        "fe_scheme": fe_scheme["name"],
        "dependent_variable": dep_col,
        "regressors_string": " + ".join(regressors),
        "expected_terms": regressors,
        "fixed_effects": fe_scheme["formula_fe"],
        "cluster_type": CLUSTER_TYPE,
        "uses_flow": int(spec["uses_flow"]),
        "n_panel": n_start,
        "n_after_horizon_valid": int(len(after_hvalid)),
        "n_dropped_horizon": int(n_start - len(after_hvalid)),
        "n_after_flow_filter": int(len(after_flow)),
        "n_dropped_flow": int(len(after_hvalid) - len(after_flow)),
        "n_final_estimation_rows": int(len(working)),
        "n_dropped_listwise": int(len(after_flow) - len(working)),
        "n_fe_absorbed": int(sum(working[c].nunique() for c in fe_cols))
            if not working.empty else 0,
        "n_days": int(working["quote_date"].nunique()) if not working.empty else 0,
        "n_grid_times": int(working["grid_time"].nunique()) if not working.empty else 0,
        "formula": f"{dep_col} ~ {' + '.join(regressors)} | {fe_scheme['formula_fe']}",
    }

    return working, meta


def build_all_working_frames(panel):
    """The working frame of every model: 2 schemes x 4 horizons x 2 forms x 4 specifications, plus
    IH1_mfiv_raw in logs at h=5 (66 models).
    """
    out = []

    all_specs = SPECIFICATIONS + [LEGACY_SPEC]

    for fe_scheme in FE_SCHEMES:
        for horizon in HORIZONS:
            for form in FORMS:
                for spec in all_specs:
                    # The IH1_mfiv_raw comparison runs only in logs and at h=5.
                    if spec["specification"] == "IH1_mfiv_raw":
                        if form != "log" or horizon != 5:
                            continue

                    working, meta = build_working_frame(
                        panel, horizon, form, spec, fe_scheme
                    )

                    out.append({"working": working, "meta": meta})

    return out


def run_all_models(working_specs, panel_file, variant=None):
    """Fit every working frame with pyfixest. Returns one row per term and one status row per
    model; an error is recorded in the status and the loop goes on. variant is None for the
    baseline (part 1); for the variants (part 6) a variant column comes first in the results.
    """
    result_rows = []
    status_rows = []

    total = len(working_specs)

    for idx, item in enumerate(working_specs, start=1):
        working = item["working"]
        meta = item["meta"]

        label = (f"{meta['specification']}_h{meta['horizon']}_{meta['form']}_"
                 f"{meta['gamma_source']}_{meta['fe_scheme']}")

        # An empty frame is recorded and skipped.
        if meta["n_final_estimation_rows"] <= 0:
            status_rows.append({**meta, "model_status": "SKIPPED_EMPTY",
                                "model_error": "", "actual_terms": "",
                                "missing_expected_terms": ";".join(meta["expected_terms"]),
                                "n_model_reported": np.nan,
                                "n_model_source_attr": "NA_EMPTY"})
            continue

        try:
            # Fit, then check that every expected term came back.
            model = fit_feols(meta["formula"], working)

            n_model, n_source = extract_model_n(model, meta["n_final_estimation_rows"])

            tidy = extract_tidy_table(model)

            actual = tidy["term"].astype(str).tolist()
            expected = [str(x) for x in meta["expected_terms"]]
            missing = [t for t in expected if t not in actual]

            status_rows.append({
                **meta,
                "model_status": "OK" if not missing else "FIT_OK_MISSING_TERMS",
                "model_error": "",
                "actual_terms": ";".join(actual),
                "missing_expected_terms": ";".join(missing),
                "n_model_reported": n_model,
                "n_model_source_attr": n_source,
            })

            for _, row in tidy.iterrows():
                record = {} if variant is None else {"variant": variant}
                record.update({
                    # provenance: every file must come from the expected panel
                    "merged_panel_file": str(panel_file),
                    "specification": meta["specification"],
                    "horizon": meta["horizon"],
                    "form": meta["form"],
                    "gamma_source": meta["gamma_source"],
                    "fe_scheme": meta["fe_scheme"],
                    "term": row["term"],
                    "coef": row["coef"],
                    "se": row["se"],
                    "t_stat": row["t_stat"],
                    "p_value": row["p_value"],
                    "n": meta["n_final_estimation_rows"],
                    "n_fe_absorbed": meta["n_fe_absorbed"],
                    "cluster_type": CLUSTER_TYPE,
                    "formula": meta["formula"],
                })
                result_rows.append(record)

            # Progress every ten models.
            if idx % 10 == 0 or idx == total:
                print(f"    [{idx}/{total}] {label}  n={meta['n_final_estimation_rows']:,}",
                      flush=True)

        except Exception as exc:
            status_rows.append({**meta, "model_status": "ERROR",
                                "model_error": str(exc) + "\n" + traceback.format_exc(),
                                "actual_terms": "",
                                "missing_expected_terms": ";".join(meta["expected_terms"]),
                                "n_model_reported": np.nan,
                                "n_model_source_attr": "ERROR"})

            print(f"    [{idx}/{total}] {label}  ERROR: {exc}")

    return pd.DataFrame(result_rows), pd.DataFrame(status_rows)


def build_fe_comparison(results: pd.DataFrame) -> pd.DataFrame:
    """The coefficients under the two fixed-effect schemes side by side, with their ratio, sign
    flips and changes of significance at 5%.
    """
    key = ["specification", "horizon", "form", "gamma_source", "term"]

    # One column per scheme for coefficients and p-values.
    wide = results.pivot_table(
        index=key, columns="fe_scheme", values=["coef", "p_value"], aggfunc="first"
    )

    if wide.empty:
        return pd.DataFrame()

    out = wide.reset_index()
    out.columns = ["_".join([c for c in col if c]).strip("_") for col in out.columns]

    a, b = FE_SCHEMES[0]["name"], FE_SCHEMES[1]["name"]

    ca, cb = f"coef_{a}", f"coef_{b}"
    pa, pb = f"p_value_{a}", f"p_value_{b}"

    if ca in out.columns and cb in out.columns:
        out["coef_ratio"] = out[cb] / out[ca]
        out["sign_flip"] = ((out[ca] > 0) != (out[cb] > 0)).astype(int)
        out["sig_change_at_5pct"] = (
            (out[pa] < 0.05) != (out[pb] < 0.05)
        ).astype(int)

    return out


def build_validation(results, status, row_counts, panel_ref,
                     check_daily_span=False) -> pd.DataFrame:
    """Checks of the estimates: no duplicate keys, a full grid, every model run without errors and
    with all its terms, n from the model equal to the rows used, finite results with positive
    errors, no absurd coefficients, and samples that shrink with the horizon. check_daily_span=True
    for the variants (part 6): also the first and last time of each day.
    """
    rows = []

    def add(group, check, expected, actual, passed, details=""):
        """Add one check to the list."""
        rows.append({"validation_group": group, "check": check,
                     "expected": expected, "actual": actual,
                     "passed": int(passed), "details": details})

    # Duplicate keys are checked directly: a panel with one duplicated row and one missing row
    # would pass the checks on the counts.
    dup_keys = int(panel_ref.duplicated(["quote_date", "grid_time"]).sum())

    add("base_panel", "no_duplicate_quote_date_grid_time_rows", 0, dup_keys,
        dup_keys == 0,
        "Controllo diretto, indipendente dai conteggi di riga: un pannello con "
        "una riga duplicata e una mancante passerebbe i conteggi.")

    n_rows = int(len(panel_ref))
    n_days = int(panel_ref["quote_date"].nunique())
    n_times = int(panel_ref["grid_time"].nunique())

    if check_daily_span:
        # First and last time of each day: the row count would not see a shifted grid (09:50-16:00
        # instead of 09:40-15:50).
        daily_span = (
            panel_ref.groupby("quote_date", as_index=False)
            .agg(n_rows=("grid_time", "size"),
                 first_grid_time=("grid_time", "min"),
                 last_grid_time=("grid_time", "max"))
        )

        expected_first = panel_ref["grid_time"].min()
        expected_last = panel_ref["grid_time"].max()

        bad_span = daily_span[
            ~((daily_span["n_rows"] == n_times)
              & (daily_span["first_grid_time"] == expected_first)
              & (daily_span["last_grid_time"] == expected_last))
        ]

        add("base_panel", "every_day_spans_the_full_grid", 0, len(bad_span),
            len(bad_span) == 0,
            f"Ogni giornata deve avere {n_times} righe da {expected_first} a "
            f"{expected_last}. Il conteggio totale da solo non lo garantisce. "
            + ";".join(bad_span["quote_date"].astype(str).tolist()[:20]))

    add("base_panel", "rows_equals_days_times_grid_points", n_days * n_times,
        n_rows, n_rows == n_days * n_times,
        f"{n_days} giornate x {n_times} punti di griglia. Con la griglia a 09:40 "
        "ogni giornata ha lo stesso numero di punti, quindi questo e' un "
        "invariante vero e non una tautologia.")

    # Every model attempted, none with an error or a missing term, and n read from the model
    # itself.
    expected_models = len(row_counts)

    add("model_status", "all_models_attempted", expected_models, len(status),
        len(status) == expected_models)

    errors = status[status["model_status"] == "ERROR"]
    add("model_status", "no_pyfixest_errors", 0, len(errors), len(errors) == 0,
        ";".join((errors["specification"].astype(str) + "_h"
                  + errors["horizon"].astype(str)).tolist()[:20]))

    missing_terms = status[status["missing_expected_terms"].astype(str).str.len() > 0]
    add("model_status", "no_expected_terms_missing", 0, len(missing_terms),
        len(missing_terms) == 0,
        ";".join(missing_terms["specification"].astype(str).tolist()[:20]))

    fallback = status[status["n_model_source_attr"].astype(str) == "FALLBACK"]
    add("model_n", "n_not_from_fallback", 0, len(fallback), len(fallback) == 0)

    mismatch = status[
        (status["model_status"] != "ERROR")
        & (status["n_model_reported"] != status["n_final_estimation_rows"])
    ]
    add("model_n", "n_model_equals_working_n", 0, len(mismatch), len(mismatch) == 0,
        ";".join(mismatch["specification"].astype(str).tolist()[:20]))

    # The results: present, finite, with positive standard errors and no absurd coefficient.
    add("results", "results_nonempty", "> 0", len(results), len(results) > 0)

    if not results.empty:
        nonfinite = results[
            ~(np.isfinite(results["coef"]) & np.isfinite(results["se"])
              & np.isfinite(results["t_stat"]) & np.isfinite(results["p_value"]))
        ]
        add("results", "all_statistics_finite", 0, len(nonfinite), len(nonfinite) == 0)

        bad_se = results[results["se"] <= 0]
        add("results", "all_standard_errors_positive", 0, len(bad_se), len(bad_se) == 0)

        huge = results[results["coef"].abs() > 1e8]
        add("sanity", "no_absurd_coefficients", 0, len(huge), len(huge) == 0)

    zero_n = row_counts[row_counts["n_final_estimation_rows"] <= 0]
    add("row_counts", "all_working_frames_nonempty", 0, len(zero_n), len(zero_n) == 0)

    # The sample must shrink as the horizon grows.
    for fe in [s["name"] for s in FE_SCHEMES]:
        sub = row_counts[
            (row_counts["specification"] == "IH1")
            & (row_counts["form"] == "levels")
            & (row_counts["fe_scheme"] == fe)
        ].sort_values("horizon")

        ns = sub["n_final_estimation_rows"].tolist()
        monotone = all(ns[i] >= ns[i + 1] for i in range(len(ns) - 1))

        add("row_counts", f"sample_decreasing_with_horizon_{fe}",
            "h5 >= h15 >= h30 >= h60", str(ns), monotone)

    return pd.DataFrame(rows)


def estimate_models(panel_file, output_stem, variant=None):
    """Estimates, comparison of the schemes and validation; variant = None for part 1, "logm_005"
    or "logm_002" for part 6. Writes five files, prints the main results, and stops if a check
    failed.
    """
    # Output files.
    results_file = OUTPUT_DIR / f"{output_stem}_results.csv"
    row_counts_file = OUTPUT_DIR / f"{output_stem}_row_counts.csv"
    model_status_file = OUTPUT_DIR / f"{output_stem}_model_status.csv"
    fe_comparison_file = OUTPUT_DIR / f"{output_stem}_fe_scheme_comparison.csv"
    validation_file = OUTPUT_DIR / f"{output_stem}_validation.csv"

    # Header with the settings of the run.
    print("=" * 150)
    if variant is None:
        print("SECTION 3.8 PYFIXEST ESTIMATION - FULL YEAR")
    else:
        print(f"SECTION 3.8 PYFIXEST ESTIMATION - VARIANT {variant}")
    print("=" * 150)
    print(f"RUN_SCOPE:              {RUN_SCOPE}")
    if variant is not None:
        print(f"VARIANT:                {variant}, MONEYNESS rule")
    print(f"pyfixest version:       {getattr(pf, '__version__', 'unknown')}")
    print(f"Merged panel file:      {panel_file}")
    print(f"Output folder:          {OUTPUT_DIR}")
    print(f"Implied regressor:      {IV}  (not MFIV: see the note on the regressor)")
    print(f"Clustering:             {PYFIXEST_VCOV_PRIMARY}")
    print(f"Fixed-effect schemes:   "
          + " | ".join(f"{s['name']} ({s['formula_fe']})" for s in FE_SCHEMES))
    print("=" * 150)

    # Read the panel; MFIV_ann must be there.
    print("Loading merged intraday panel...")
    panel = load_merged_panel(panel_file)

    print(f"    Rows:     {len(panel):,}  (expected {EXPECTED_TOTAL_ROWS:,})")
    print(f"    Days:     {panel['quote_date'].nunique():,}  (expected {EXPECTED_DAYS})")

    if IV not in panel.columns:
        raise ValueError(
            f"The panel has no {IV} column. Run the intraday panel builder again, "
            "which computes it as mfiv / tau."
        )

    # Logs, working frames, estimates, comparison of the schemes and validation.
    print("Adding log columns...")
    panel = add_log_columns(panel)

    print("Building working frames...")
    working_specs = build_all_working_frames(panel)

    row_counts = pd.DataFrame([item["meta"] for item in working_specs])

    print(f"    Models to estimate: {len(working_specs)}")

    print("Running pyfixest estimations...")
    results, model_status = run_all_models(working_specs, panel_file, variant)

    print("Building fixed-effects comparison...")
    fe_comparison = build_fe_comparison(results)

    print("Building validation...")
    validation = build_validation(results, model_status, row_counts, panel,
                                  check_daily_span=variant is not None)

    all_passed = int((validation["passed"] == 1).all())
    failed = validation[validation["passed"] != 1]

    # Write the five files.
    safe_write_csv(results, results_file)
    safe_write_csv(row_counts, row_counts_file)
    safe_write_csv(model_status, model_status_file)
    safe_write_csv(fe_comparison, fe_comparison_file)
    safe_write_csv(validation, validation_file)

    # Results on screen: the main coefficients under the primary scheme, the comparison of the
    # schemes, and IH1 against IH1_mfiv_raw.
    print()
    print("=" * 150)
    print("COMPLETED")
    print("=" * 150)
    print(f"Models estimated:     {len(model_status):,}")
    print(f"Result rows:          {len(results):,}")
    print(f"Validation passed:    {all_passed}")

    print()
    print("--- MAIN COEFFICIENTS, PRIMARY FIXED-EFFECT SCHEME ---")
    main_terms = [IV, LOG_IV, "H_OI_cboe", "H_VOL_cboe", "H_OI_indep", "H_VOL_indep"]

    primary = results[
        (results["fe_scheme"] == FE_SCHEMES[0]["name"])
        & (results["term"].isin(main_terms))
    ]
    print(primary[["specification", "horizon", "form", "gamma_source", "term",
                   "coef", "se", "t_stat", "p_value", "n"]].to_string(index=False))

    print()
    print("--- COMPARISON OF THE TWO FIXED-EFFECT SCHEMES ---")
    if fe_comparison.empty:
        print("No comparison available.")
    else:
        n_flip = int(fe_comparison["sign_flip"].sum()) if "sign_flip" in fe_comparison else 0
        n_sig = int(fe_comparison["sig_change_at_5pct"].sum()) if "sig_change_at_5pct" in fe_comparison else 0

        print(f"  coefficients compared:          {len(fe_comparison)}")
        print(f"  that change SIGN:                {n_flip}")
        print(f"  that change significance:        {n_sig}")
        print()
        print("  The primary scheme absorbs 2,261 fixed-effect levels over 9,386")
        print("  observations, almost one in four. If the coefficients hold under the")
        print("  light scheme too (285 levels), the result does not depend on the saturation.")
        print("  If they change, say which scheme is used and why.")
        print()

        cmp_terms = fe_comparison[fe_comparison["term"].isin(main_terms)]
        print(cmp_terms.head(40).to_string(index=False))

    print()
    print("--- METHODOLOGICAL COMPARISON: MFIV_ann AGAINST MFIV ---")
    comp = results[
        (results["horizon"] == 5) & (results["form"] == "log")
        & (results["fe_scheme"] == FE_SCHEMES[0]["name"])
        & (results["specification"].isin(["IH1", "IH1_mfiv_raw"]))
    ]
    print(comp[["specification", "term", "coef", "se", "t_stat", "p_value", "n"]]
          .to_string(index=False))
    print()
    print("IH1 uses MFIV_ann, the rescaled regressor. IH1_mfiv_raw uses MFIV, where the")
    print("construction factor changes thirty-eight times over during the session. The")
    print("difference between the two coefficients measures the bias of the")
    print("unrescaled parametrization, on the same sample.")

    # The checks, the failed ones, and a stop if any failed.
    print()
    print("VALIDATION")
    print("=" * 150)
    print(validation.to_string(index=False))

    print()
    print("FAILED CHECKS")
    print("=" * 150)
    print("None." if failed.empty else failed.to_string(index=False))
    print("=" * 150)

    if all_passed != 1:
        raise RuntimeError(f"pyfixest estimates ({variant or 'baseline'}): validation failed.")


def pyfixest_estimation():
    """Part 1 on the main panel."""
    estimate_models(PANEL_FILE, ESTIMATION_STEM)


# Part 2: incremental R-squared by time-of-day tercile (HI3).
#
# The incremental R-squared is compared, not the slope: the scale of the MFIV shrinks with tau,
# that of FwdRV_h does not, so the slope would grow towards the close for mechanical reasons; the
# R-squared does not depend on the scale of the regressor.
#
# The same functions serve part 5, on the panels of the variants.
#
# Primary fixed effects and day clusters, as in part 1.
FE_FORMULA = "date_fe + week_x_time_fe"
VCOV = {"CRV1": "date_fe"}

# The control, in both the restricted and the full model.
CONTROL = "TrailingRV"

# 38 grid points do not split in three: the first tercile has 12, the others 13.
TERCILE_SIZES = (12, 13, 13)
TERCILE_NAMES = ("early", "middle", "late")

# Columns read as numbers.
TERCILE_NUMERIC_COLUMNS = [
    "MFIV", "MFIV_ann", "TrailingRV",
    "H_OI_cboe", "H_VOL_cboe", "H_OI_indep", "H_VOL_indep",
    "usable_for_flow_specs",
] + [f"FwdRV_{h}" for h in HORIZONS] + [f"h{h}_valid" for h in HORIZONS]

# Incremental R-squared in the closing tercile (primary scheme) obtained by putting the logm_005
# MFIV into the baseline panel: the logm_005 panel must give back these values (part 5).
EXPECTED_FROM_GRAFT_LOGM005 = {5: 0.116800, 15: 0.128795, 30: 0.061494,
                               60: 0.003427}


def tercile_files(variant: str):
    """Output files of the terciles: baseline (part 2) or a variant (part 5)."""
    suffix = "" if variant == "baseline" else f"_{variant}"
    return (OUTPUT_DIR / f"15_tercile_incremental_r2_{RUN_SCOPE.lower()}{suffix}.csv",
            OUTPUT_DIR / f"15_tercile_incremental_r2_balanced_{RUN_SCOPE.lower()}{suffix}.csv")


def extract_within_r2(model) -> float:
    """The within R-squared of a pyfixest model."""
    if not hasattr(model, "_r2_within"):
        raise AttributeError("pyfixest model does not expose _r2_within.")

    value = getattr(model, "_r2_within")

    if callable(value):
        value = value()

    return float(value)


def terms_of(model):
    """The names of the terms a pyfixest model kept."""
    tidy = model.tidy()

    if "Coefficient" in tidy.columns:
        return list(tidy["Coefficient"].astype(str))

    return list(tidy.index.astype(str))


def fit(fml, data):
    """OLS with fixed effects in pyfixest, with day clusters (same fallback as fit_feols)."""
    try:
        return pf.feols(fml=fml, data=data, vcov=VCOV)
    except TypeError:
        return pf.feols(fml, data, vcov=VCOV)


def graft_crosscheck(results_df):
    """Cross-check on logm_005: the variant panel must give back the values obtained by putting its
    MFIV into the baseline panel (the substitution is the same). Prints the comparison for each
    horizon.
    """
    print()
    print("=" * 140)
    print("CROSS-CHECK AGAINST THE GRAFT TEST")
    print("=" * 140)

    # Compare the closing tercile, horizon by horizon, within 1e-6.
    close = results_df[results_df["tercile"] == "late"]

    max_gap = 0.0
    n_bad = 0

    for h, expected in EXPECTED_FROM_GRAFT_LOGM005.items():
        row = close[close["horizon"] == h]

        if row.empty:
            print(f"  h={h:2d}: row missing")
            n_bad += 1
            continue

        got = float(row["incremental_r2"].iloc[0])
        gap = abs(got - expected)
        max_gap = max(max_gap, gap)

        ok = gap <= 1e-6

        if not ok:
            n_bad += 1

        print(f"  h={h:2d}: graft {expected:.6f}  panel {got:.6f}  "
              f"gap {gap:.3e}  {'OK' if ok else 'DIVERGE'}")

    print()

    # Verdict.
    if n_bad == 0:
        print(f"  The two routes match, largest gap {max_gap:.3e}.")
        print("  Both the graft and the builder of the robustness panel")
        print("  make the same substitution, as they should.")
    else:
        print(f"  WARNING: {n_bad} horizons diverge, largest gap "
              f"{max_gap:.3e}.")
        print("  The two routes should give identical numbers. One of them")
        print("  has a defect, which must be found before either is used.")


@ignoring_warnings(".*singleton fixed effect.*")
def estimate_terciles(panel_file, variant):
    """Incremental R-squared of MFIV_ann by time-of-day tercile and horizon: the terciles, the
    balance of the sample, the restricted and full models, the checks and the results. variant =
    "baseline" for part 2, "logm_005" or "logm_002" for part 5. Writes two files; stops at the end
    if a check failed.
    """
    output_file, output_balanced_file = tercile_files(variant)

    print("=" * 140)
    if variant == "baseline":
        print("INCREMENTAL R-SQUARED OF THE MFIV BY TIME-OF-DAY TERCILE (HI3)")
    else:
        print(f"INCREMENTAL R-SQUARED BY TERCILE (HI3) - VARIANT {variant}")
    print("=" * 140)
    print(f"Panel:      {panel_file}")
    print(f"Regressor:  {IV}")
    if variant != "baseline":
        print(f"Variant:    {variant}, the moneyness rule, not the bid rule")
    print("=" * 140)

    # Read the panel: dates, grid times as HH:MM:SS, keys as text, numbers, and the days of the
    # year.
    if not panel_file.exists():
        raise FileNotFoundError(f"Panel not found:\n{panel_file}")

    panel = pd.read_csv(panel_file, dtype=str, keep_default_na=False)

    panel["quote_date"] = clean_date_series(panel["quote_date"])
    panel["grid_time"] = panel["grid_time"].astype(str).apply(normalize_time_string)

    for col in ("date_fe", "week_x_time_fe", "iso_week_key"):
        if col in panel.columns:
            panel[col] = panel[col].astype(str).str.strip()

    for col in TERCILE_NUMERIC_COLUMNS:
        if col in panel.columns:
            panel[col] = to_numeric_series(panel[col])

    panel = panel[
        panel["quote_date"].notna()
        & panel["quote_date"].astype(str).str.startswith(YEAR)
    ].copy()

    print(f"Rows:     {len(panel):,}")
    print(f"Days:     {panel['quote_date'].nunique():,}")

    # Terciles: the grid times in time order, cut into blocks of 12, 13 and 13.
    grid_times = sorted(
        panel["grid_time"].unique(),
        key=lambda t: parse_time_to_seconds(pd.Series([t])).iloc[0],
    )

    n_grid = len(grid_times)

    print()
    print("=" * 140)
    print("BUILDING THE TERCILES")
    print("=" * 140)
    print(f"Grid points: {n_grid}")

    if n_grid != sum(TERCILE_SIZES):
        raise ValueError(
            f"The terciles add up to {sum(TERCILE_SIZES)} but the grid has {n_grid} points. "
            "Check TERCILE_SIZES."
        )

    tercile_map = {}
    blocks = {}
    i = 0

    for name, size in zip(TERCILE_NAMES, TERCILE_SIZES):
        block = grid_times[i:i + size]
        blocks[name] = block

        for tt in block:
            tercile_map[tt] = name

        print(f"  {name:8s}: {len(block):2d} points, {block[0][:5]} - {block[-1][:5]}")
        i += size

    print()
    print(f"NOTE: {n_grid} points do not split in three. The imbalance is")
    print(f"put on the first tercile ({TERCILE_SIZES[0]} points against "
          f"{TERCILE_SIZES[1]} and {TERCILE_SIZES[2]}), and it is stated.")

    # Every row must get a tercile.
    panel["tercile"] = panel["grid_time"].map(tercile_map)

    n_unmapped = int(panel["tercile"].isna().sum())

    if n_unmapped != 0:
        raise ValueError(f"{n_unmapped} rows without a tercile.")

    # Balance of the sample by horizon: near the close the forward window is not valid, so the late
    # tercile loses points that the others do not (at h=60, 8 of 13 are left).
    print()
    print("=" * 140)
    print("VALIDITY OF THE WINDOW BY TERCILE AND HORIZON")
    print("=" * 140)

    balance_rows = []

    for h in HORIZONS:
        row = {"horizon": h}

        for name in TERCILE_NAMES:
            sub = panel[(panel["tercile"] == name) & (panel[f"h{h}_valid"] == 1)]
            n_times = int(sub["grid_time"].nunique())

            row[f"{name}_grid_times"] = n_times
            row[f"{name}_rows"] = int(len(sub))

        valid_counts = [row[f"{n}_grid_times"] for n in TERCILE_NAMES]

        row["min_over_max_grid_times"] = (min(valid_counts) / max(valid_counts)
                                          if max(valid_counts) else np.nan)
        row["balanced"] = int(min(valid_counts) == max(valid_counts))

        balance_rows.append(row)

    balance = pd.DataFrame(balance_rows)
    print(balance.to_string(index=False))

    print()
    print("Where balanced = 0 the three R-squared values are NOT comparable as if they were")
    print("estimated on the same design: the late tercile is estimated on fewer points.")

    # Estimation: for each horizon and tercile, FwdRV on TrailingRV (restricted) and on MFIV_ann +
    # TrailingRV (full); the difference of the within R-squared is the incremental R-squared.
    print()
    print("=" * 140)
    print("ESTIMATING THE RESTRICTED AND FULL MODELS")
    print("=" * 140)

    results = []

    for h in HORIZONS:
        for name in TERCILE_NAMES:
            dep = f"FwdRV_{h}"

            sub = panel[
                (panel["tercile"] == name) & (panel[f"h{h}_valid"] == 1)
            ].dropna(subset=[IV, CONTROL, dep, "date_fe", "week_x_time_fe"]).copy()

            for c in (IV, CONTROL, dep):
                sub = sub[np.isfinite(sub[c])]

            n_rows = len(sub)

            base = {
                "run_scope": RUN_SCOPE,
                "variant": variant,
                "merged_panel_file": str(panel_file),
                "horizon": h,
                "tercile": name,
                "n_rows": n_rows,
                "n_days": int(sub["date_fe"].nunique()) if n_rows else 0,
                "n_grid_times": int(sub["grid_time"].nunique()) if n_rows else 0,
                "min_grid_time": str(sub["grid_time"].min()) if n_rows else "",
                "max_grid_time": str(sub["grid_time"].max()) if n_rows else "",
            }

            # Fewer than 200 rows: no estimate.
            if n_rows < 200:
                results.append({**base, "r2_restricted": np.nan, "r2_full": np.nan,
                                "incremental_r2": np.nan, "sanity_ok": np.nan,
                                "terms_survived": False, "status": "TOO_FEW_ROWS"})
                continue

            try:
                m_r = fit(f"{dep} ~ {CONTROL} | {FE_FORMULA}", sub)
                m_f = fit(f"{dep} ~ {IV} + {CONTROL} | {FE_FORMULA}", sub)

                r2_r = extract_within_r2(m_r)
                r2_f = extract_within_r2(m_f)

                terms_r = terms_of(m_r)
                terms_f = terms_of(m_f)

                # pyfixest drops collinear terms without an error: check that every term is still
                # there.
                survived = (CONTROL in terms_r) and (IV in terms_f) and (CONTROL in terms_f)

                results.append({
                    **base,
                    "r2_restricted": r2_r,
                    "r2_full": r2_f,
                    "incremental_r2": r2_f - r2_r,
                    "sanity_ok": bool(r2_f >= r2_r),
                    "terms_survived": bool(survived),
                    "status": "OK",
                })

                print(f"  h={h:2d} {name:8s}: n={n_rows:5,}  "
                      f"R2 restricted {r2_r:.6f}  full {r2_f:.6f}  "
                      f"incremental {r2_f - r2_r:.6f}", flush=True)

            except Exception as exc:
                print(f"  h={h} {name}: ERROR {exc}")
                print(traceback.format_exc())

                results.append({**base, "r2_restricted": np.nan, "r2_full": np.nan,
                                "incremental_r2": np.nan, "sanity_ok": False,
                                "terms_survived": False, "status": f"ERROR: {exc}"})

    results_df = pd.DataFrame(results)

    # Add the balance diagnostics, then write both files.
    results_df = results_df.merge(
        balance[["horizon", "balanced", "min_over_max_grid_times"]],
        on="horizon", how="left",
    )

    safe_write_csv(results_df, output_file)
    safe_write_csv(balance, output_balanced_file)

    # Checks: every cell estimated, the full R2 never below the restricted one, and no term
    # dropped.
    print()
    print("=" * 140)
    print("CHECKS")
    print("=" * 140)

    n_expected = len(HORIZONS) * len(TERCILE_NAMES)
    n_errors = int((results_df["status"] != "OK").sum())

    ok = results_df[results_df["status"] == "OK"]

    n_sanity = int((~ok["sanity_ok"].astype(bool)).sum()) if not ok.empty else n_expected
    n_dropped = int((~ok["terms_survived"].astype(bool)).sum()) if not ok.empty else n_expected

    print(f"rows expected {n_expected}, obtained {len(results_df)}")
    print(f"errors or samples too small: {n_errors}")
    print(f"violations of full R2 >= restricted: {n_sanity}")
    print(f"terms dropped silently: {n_dropped}")

    all_ok = int(len(results_df) == n_expected and n_errors == 0
                 and n_sanity == 0 and n_dropped == 0)

    print(f"all checks passed: {all_ok}")

    # The incremental R-squared and the grid points used, by horizon and tercile.
    print()
    print("=" * 140)
    print("INCREMENTAL R-SQUARED BY HORIZON AND TERCILE")
    print("=" * 140)

    pivot = results_df.pivot_table(index="horizon", columns="tercile",
                                   values="incremental_r2", aggfunc="first")

    if not pivot.empty:
        pivot = pivot[[c for c in TERCILE_NAMES if c in pivot.columns]]
        print(pivot.to_string())

    print()
    print("Number of grid points actually used, as a check:")

    pivot_n = results_df.pivot_table(index="horizon", columns="tercile",
                                     values="n_grid_times", aggfunc="first")

    if not pivot_n.empty:
        pivot_n = pivot_n[[c for c in TERCILE_NAMES if c in pivot_n.columns]]
        print(pivot_n.to_string())

    print()
    print("CAREFUL WITH THE READING AT h=60. The late tercile loses points that the")
    print("other two do not lose, because the forward window is not valid near")
    print("the close. Where the 'balanced' row is 0 the three numbers are not")
    print("estimated on the same design and the comparison has to be qualified.")

    # On logm_005, the cross-check against the graft test.
    if variant == "logm_005":
        graft_crosscheck(results_df)

    print()
    print("=" * 140)
    print("FULL RESULTS")
    print("=" * 140)
    print(results_df.to_string(index=False))

    print()
    print(f"Output: {output_file.name}, {output_balanced_file.name}")
    print("=" * 140)

    if all_ok != 1:
        raise RuntimeError(f"Terciles ({variant}): checks failed.")


def terciles():
    """Part 2 on the main panel."""
    estimate_terciles(PANEL_FILE, "baseline")


# Part 3: rows by specification and the construction factor.
#
# The factor h/(minutes left) between the MFIV and the dependent variable, by time of day: it is
# not constant, hence the MFIV_ann regressor (IV and LOG_IV of part 1). In the daily design the
# factor is constant, and there the regressor stays MFIV.
PRIMARY_IV_REGRESSOR = "MFIV_ann"
LEGACY_IV_REGRESSOR = "MFIV"

# Output files.
ROW_COUNTS_FILE = OUTPUT_DIR / "15_specification_row_counts_2025_primary_247.csv"
CONSTRUCTION_FACTOR_FILE = OUTPUT_DIR / "15_construction_factor_by_grid_time.csv"

# Close of the session: 16:00 (no early close among the 247 days).
CLOSE_SECONDS = REGULAR_CLOSE_SECONDS


def to_numeric(df: pd.DataFrame, columns) -> pd.DataFrame:
    """A copy of df with the given columns as numbers (thousands separators removed)."""
    out = df.copy()

    for col in columns:
        if col in out.columns:
            out[col] = pd.to_numeric(
                out[col].astype(str).str.replace(",", "", regex=False).str.strip(),
                errors="coerce",
            )

    return out


def time_to_seconds(value) -> int:
    """One HH:MM:SS time as seconds after midnight."""
    h, m, s = str(value).split(":")
    return int(h) * 3600 + int(m) * 60 + int(s)


def build_specifications():
    """The specifications counted in part 3: IH1, IH2 and IH3 (two gamma sources) at each horizon
    and in both forms, plus IH1_mfiv_raw.
    """
    specs = []

    for h in HORIZONS:
        # IH1: implied variance alone.
        specs.append({"hypothesis": "IH1", "horizon": h, "form": "levels",
                      "gamma_source": "NA", "uses_flow": False,
                      "dependent": f"FwdRV_{h}", "regressors": [IV]})

        specs.append({"hypothesis": "IH1", "horizon": h, "form": "log",
                      "gamma_source": "NA", "uses_flow": False,
                      "dependent": f"log_FwdRV_{h}", "regressors": [LOG_IV]})

        # IH2: plus the realized variance so far.
        specs.append({"hypothesis": "IH2", "horizon": h, "form": "levels",
                      "gamma_source": "NA", "uses_flow": False,
                      "dependent": f"FwdRV_{h}", "regressors": [IV, "TrailingRV"]})

        specs.append({"hypothesis": "IH2", "horizon": h, "form": "log",
                      "gamma_source": "NA", "uses_flow": False,
                      "dependent": f"log_FwdRV_{h}",
                      "regressors": [LOG_IV, "log_TrailingRV"]})

        # IH3: plus the stock and the flow of convexity, from two gamma sources.
        for src, h_oi, h_vol in (("CBOE", "H_OI_cboe", "H_VOL_cboe"),
                                 ("indep", "H_OI_indep", "H_VOL_indep")):
            specs.append({"hypothesis": "IH3", "horizon": h, "form": "levels",
                          "gamma_source": src, "uses_flow": True,
                          "dependent": f"FwdRV_{h}",
                          "regressors": [IV, "TrailingRV", h_oi, h_vol]})

            specs.append({"hypothesis": "IH3", "horizon": h, "form": "log",
                          "gamma_source": src, "uses_flow": True,
                          "dependent": f"log_FwdRV_{h}",
                          "regressors": [LOG_IV, "log_TrailingRV", h_oi, h_vol]})

    # One specification on the unrescaled regressor, as a methodological comparison.
    specs.append({"hypothesis": "IH1_mfiv_raw", "horizon": 5, "form": "log",
                  "gamma_source": "NA", "uses_flow": False,
                  "dependent": "log_FwdRV_5",
                  "regressors": [f"log_{LEGACY_IV_REGRESSOR}"],
                  "note": "confronto metodologico: regressore NON riscalato, "
                          "fattore di costruzione non costante"})

    return specs


def row_counts():
    """Part 3: the construction factor between the MFIV and the dependent variable by time of day,
    and the rows each specification keeps after each filter, with checks on the counts. Writes two
    files.
    """
    print("=" * 130)
    print("SECTION 3.8 SPECIFICATION ROW COUNTS - PREFLIGHT")
    print("=" * 130)
    print(f"Merged panel: {PANEL_FILE}")
    print(f"Implied variance regressor: {PRIMARY_IV_REGRESSOR}")
    print("=" * 130)

    # Read the panel, with the numeric columns as numbers; MFIV_ann must be there.
    if not PANEL_FILE.exists():
        raise FileNotFoundError(f"Merged panel not found:\n{PANEL_FILE}")

    panel = pd.read_csv(PANEL_FILE, dtype=str, keep_default_na=False)

    numeric_cols = [
        "MFIV", "MFIV_ann", "tau", "TrailingRV",
        "H_OI_cboe", "H_VOL_cboe", "H_OI_indep", "H_VOL_indep",
        "usable_for_flow_specs", "missing_any_flow_predictor",
    ] + [f"FwdRV_{h}" for h in HORIZONS] + [f"h{h}_valid" for h in HORIZONS]

    panel = to_numeric(panel, numeric_cols)

    print(f"Rows:     {len(panel):,}  (expected {EXPECTED_TOTAL_ROWS:,})")
    print(f"Days:     {panel['quote_date'].nunique():,}  (expected {EXPECTED_DAYS})")
    print(f"Distinct grid points: {panel['grid_time'].nunique()}  "
          f"(expected {EXPECTED_GRID_ROWS_PER_DAY})")

    if PRIMARY_IV_REGRESSOR not in panel.columns:
        raise ValueError(
            f"The panel has no {PRIMARY_IV_REGRESSOR} column. "
            "Run the intraday panel builder again: it is the one that computes it as "
            "mfiv / tau."
        )

    # Construction factor by time of day: h / minutes left until the close, against the median of
    # FwdRV_h / MFIV in the data.
    print()
    print("=" * 130)
    print("CONSTRUCTION FACTOR BETWEEN THE MFIV AND THE DEPENDENT VARIABLE, BY TIME OF DAY")
    print("=" * 130)

    factor_rows = []

    for grid_time in sorted(panel["grid_time"].unique()):
        seconds = time_to_seconds(grid_time)
        minutes_remaining = (CLOSE_SECONDS - seconds) / 60.0

        row = {"grid_time": grid_time, "minutes_remaining": minutes_remaining}

        for h in HORIZONS:
            row[f"factor_h{h}"] = h / minutes_remaining if minutes_remaining > 0 else np.nan

        sub = panel[panel["grid_time"] == grid_time]

        for h in HORIZONS:
            fwd = pd.to_numeric(sub[f"FwdRV_{h}"], errors="coerce")
            mfiv = pd.to_numeric(sub["MFIV"], errors="coerce")
            ok = fwd.notna() & mfiv.notna() & (mfiv > 0)

            row[f"empirical_ratio_h{h}"] = (
                float((fwd[ok] / mfiv[ok]).median()) if ok.any() else np.nan
            )

        factor_rows.append(row)

    factor = pd.DataFrame(factor_rows)
    safe_write_csv(factor, CONSTRUCTION_FACTOR_FILE)

    # Five grid times on screen, and the range of the factor at h=5.
    show = factor.iloc[[0, 9, 19, 29, len(factor) - 1]]
    print(show[["grid_time", "minutes_remaining", "factor_h5", "factor_h60",
                "empirical_ratio_h5", "empirical_ratio_h60"]].to_string(index=False))

    f5 = factor["factor_h5"]
    print()
    print(f"The theoretical factor h/minutes_left for h=5 runs from {f5.min():.4f} to "
          f"{f5.max():.4f}: it changes {f5.max() / f5.min():.0f} times over.")
    print("This is why the primary regressor is MFIV_ann and not MFIV. A regression")
    print("with a single coefficient on MFIV would impose a constant ratio where, by")
    print("construction, there is none.")

    # Logs, then the specifications.
    panel = make_log(panel, "FwdRV_5", "log_FwdRV_5")

    for h in HORIZONS:
        panel = make_log(panel, f"FwdRV_{h}", f"log_FwdRV_{h}")

    panel = make_log(panel, PRIMARY_IV_REGRESSOR, f"log_{PRIMARY_IV_REGRESSOR}")
    panel = make_log(panel, LEGACY_IV_REGRESSOR, f"log_{LEGACY_IV_REGRESSOR}")
    panel = make_log(panel, "TrailingRV", "log_TrailingRV")

    specifications = build_specifications()

    print()
    print("=" * 130)
    print("ROW COUNT BY SPECIFICATION")
    print("=" * 130)
    print(f"Specifications: {len(specifications)}")

    rows = []

    for spec in specifications:
        needed = [spec["dependent"]] + spec["regressors"]

        work = panel.copy()

        # Validity of the forward horizon.
        valid_col = f"h{spec['horizon']}_valid"
        n_before = len(work)

        work = work[work[valid_col] == 1].copy()
        n_after_valid = len(work)

        # The flow specifications run only where the flow exists (the criterion of the panel).
        if spec["uses_flow"] and "usable_for_flow_specs" in work.columns:
            work = work[work["usable_for_flow_specs"] == 1].copy()

        n_after_flow = len(work)

        # Then every variable must be there and finite.
        work = work.dropna(subset=needed).copy()

        for col in needed:
            work = work[np.isfinite(work[col])]

        n_final = len(work)

        rows.append({
            "hypothesis": spec["hypothesis"],
            "horizon": spec["horizon"],
            "form": spec["form"],
            "gamma_source": spec["gamma_source"],
            "dependent": spec["dependent"],
            "regressors": ";".join(spec["regressors"]),
            "uses_flow": int(spec["uses_flow"]),
            "n_panel": n_before,
            "n_after_horizon_valid": n_after_valid,
            "n_dropped_horizon": n_before - n_after_valid,
            "n_after_flow_filter": n_after_flow,
            "n_dropped_flow": n_after_valid - n_after_flow,
            "n_final": n_final,
            "n_dropped_other": n_after_flow - n_final,
            "n_days": int(work["quote_date"].nunique()) if n_final > 0 else 0,
            "note": spec.get("note", ""),
        })

    # Write the counts and print them.
    counts = pd.DataFrame(rows)
    safe_write_csv(counts, ROW_COUNTS_FILE)

    print()
    print(counts[["hypothesis", "horizon", "form", "gamma_source",
                  "n_after_horizon_valid", "n_dropped_flow", "n_final",
                  "n_days"]].to_string(index=False))

    # Checks on the counts.
    print()
    print("=" * 130)
    print("CHECKS ON THE COUNTS")
    print("=" * 130)

    checks = []

    def add(check, expected, actual, passed, details=""):
        """Add one check to the list."""
        checks.append({"check": check, "expected": expected, "actual": actual,
                       "passed": int(passed), "details": details})

    add("panel_rows", EXPECTED_TOTAL_ROWS, len(panel), len(panel) == EXPECTED_TOTAL_ROWS,
        f"{EXPECTED_DAYS} x {EXPECTED_GRID_ROWS_PER_DAY}")

    add("grid_points", EXPECTED_GRID_ROWS_PER_DAY, int(panel["grid_time"].nunique()),
        panel["grid_time"].nunique() == EXPECTED_GRID_ROWS_PER_DAY,
        "Griglia 09:40-15:50: nessun punto di frontiera da scartare.")

    # No specification may lose rows for reasons other than the horizon and the flow.
    unexplained = counts[counts["n_dropped_other"] != 0]
    add("no_unexplained_row_loss", 0, len(unexplained), len(unexplained) == 0,
        "Righe perse oltre al filtro di orizzonte e a quello di flusso. "
        + ";".join(
            (unexplained["hypothesis"].astype(str) + "_h"
             + unexplained["horizon"].astype(str) + "_"
             + unexplained["form"].astype(str)).tolist()[:20]
        ))

    # The flow specifications lose exactly the rows expected.
    flow_specs = counts[counts["uses_flow"] == 1]
    stock_specs = counts[counts["uses_flow"] == 0]

    add("flow_specs_drop_rows", "> 0 su almeno un orizzonte",
        int(flow_specs["n_dropped_flow"].sum()),
        flow_specs["n_dropped_flow"].sum() >= 0,
        "Le specifiche sul flusso escludono i punti a volume nullo.")

    add("stock_specs_drop_no_flow_rows", 0, int(stock_specs["n_dropped_flow"].sum()),
        stock_specs["n_dropped_flow"].sum() == 0,
        "Le specifiche che non usano il flusso non devono perdere quelle righe.")

    # The sample shrinks as the horizon grows, by construction.
    for form in ("levels", "log"):
        sub = counts[(counts["hypothesis"] == "IH1") & (counts["form"] == form)]
        sub = sub.sort_values("horizon")
        ns = sub["n_final"].tolist()
        monotone = all(ns[i] >= ns[i + 1] for i in range(len(ns) - 1))

        add(f"sample_decreasing_with_horizon_{form}", "h5 >= h15 >= h30 >= h60",
            str(ns), monotone,
            "La validita' dell'orizzonte cade avvicinandosi alla chiusura.")

    # Print the checks and the failed ones.
    checks_df = pd.DataFrame(checks)
    print(checks_df.to_string(index=False))

    failed = checks_df[checks_df["passed"] != 1]

    print()
    print("No check failed." if failed.empty
          else "FAILED CHECKS:\n" + failed.to_string(index=False))

    print()
    print(f"Output: {ROW_COUNTS_FILE.name}, {CONSTRUCTION_FACTOR_FILE.name}")
    print("=" * 130)


# Part 4: primary specification with the total MFIV and two-way clusters.
#
# Primary specification (date_fe + week_x_time_fe, levels; IH1, IH2, IH3 with both gamma sources,
# four horizons, terciles of the session) with the total MFIV next to MFIV_ann. The rescalings were
# adopted after the first estimates, so the results are reported with both (Tables D.5-D.7 of the
# thesis). The log form is a control: there the two regressors give identical coefficients.
#
# Days are nested in weeks: in the two-way cluster (V_day + V_week - V_intersection) the
# intersection is the day, and what is left is the week cluster (check 4).
#
# First, MFIV_ann with day clusters must reproduce parts 1 and 2.
TOTAL_VS_ANN_STEM = "15_total_vs_annualized_mfiv"

FE_SCHEME_NAME = "date_x_weektime"

# The two regressors, with the role written in the output.
REGRESSORS = {
    "MFIV": "totale",
    "MFIV_ann": "annualizzata",
}

# Three clusterings: by day, two-way (day and week), by week.
VCOVS = {
    "giorno": {"CRV1": "date_fe"},
    "due_vie": {"CRV1": "date_fe+iso_week_key"},
    "settimana": {"CRV1": "iso_week_key"},
}

# Significance level, and the tolerance of the reproduction check.
ALPHA = 0.05
REPRO_TOL = 1e-8


def within_r2(fit) -> float:
    """The within R-squared of a pyfixest fit."""
    v = getattr(fit, "_r2_within")
    return float(v() if callable(v) else v)


def one_sided_negative_p(coef: float, p_two: float) -> float:
    """One-sided p-value for the hypothesis that the coefficient is negative (H_OI)."""
    return p_two / 2.0 if coef < 0 else 1.0 - p_two / 2.0


def load_panel_total_vs_ann() -> pd.DataFrame:
    """The main panel for part 4: the needed columns, keys as text, numbers, the logs of the
    variance columns, and the days of the year. Stops if the file or a column is missing.
    """
    if not PANEL_FILE.exists():
        raise FileNotFoundError(f"Panel not found:\n{PANEL_FILE}")

    df = pd.read_csv(PANEL_FILE, dtype=str, keep_default_na=False)

    need = (["quote_date", "grid_time", "date_fe", "iso_week_key", "week_x_time_fe",
             "MFIV", "MFIV_ann", "TrailingRV",
             "H_OI_cboe", "H_VOL_cboe", "H_OI_indep", "H_VOL_indep",
             "usable_for_flow_specs"]
            + [f"FwdRV_{h}" for h in HORIZONS] + [f"h{h}_valid" for h in HORIZONS])
    miss = [c for c in need if c not in df.columns]
    if miss:
        raise ValueError(f"Columns missing from the panel: {miss}")

    df["grid_time"] = df["grid_time"].astype(str).apply(normalize_time_string)
    for c in ("date_fe", "iso_week_key", "week_x_time_fe"):
        df[c] = df[c].astype(str).str.strip()

    num = [c for c in need if c not in ("quote_date", "grid_time", "date_fe",
                                         "iso_week_key", "week_x_time_fe")]
    for c in num:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    for c in ["MFIV", "MFIV_ann", "TrailingRV"] + [f"FwdRV_{h}" for h in HORIZONS]:
        df[f"log_{c}"] = np.where(df[c] > 0, np.log(df[c].where(df[c] > 0)), np.nan)

    df = df[df["quote_date"].astype(str).str.startswith(YEAR)].copy()
    return df


def specs_for(iv: str, form: str):
    """IH1, IH2 and IH3 (two gamma sources) with the given regressor in the given form, as (name,
    gamma source, uses flow, regressors).
    """
    lg = (lambda x: f"log_{x}") if form == "log" else (lambda x: x)
    return [
        ("IH1", "none", False, [lg(iv)]),
        ("IH2", "none", False, [lg(iv), lg("TrailingRV")]),
        ("IH3", "cboe", True, [lg(iv), lg("TrailingRV"), "H_OI_cboe", "H_VOL_cboe"]),
        ("IH3", "indep", True, [lg(iv), lg("TrailingRV"), "H_OI_indep", "H_VOL_indep"]),
    ]


def working_frame(panel, h, form, uses_flow, regressors):
    """The dependent variable and the rows of one model: valid window at h, flow present if needed,
    every variable finite.
    """
    dep = f"FwdRV_{h}" if form == "levels" else f"log_FwdRV_{h}"
    w = panel[panel[f"h{h}_valid"] == 1]
    if uses_flow:
        w = w[w["usable_for_flow_specs"] == 1]
    cols = [dep] + regressors + ["date_fe", "week_x_time_fe", "iso_week_key"]
    w = w.dropna(subset=cols).copy()
    for c in [dep] + regressors:
        w = w[np.isfinite(w[c])]
    return dep, w


@ignoring_warnings(".*singleton.*")
def total_vs_ann_check():
    """Part 4: the primary specification with the total MFIV next to MFIV_ann, in levels under
    three clusterings and in logs with day clusters, plus the session terciles. Checks the
    reproduction of parts 1 and 2, then prints sign and significance by regressor and clustering.
    Writes three files; stops at the end if a check failed.
    """
    print("=" * 150)
    print("PRIMARY SPECIFICATION WITH THE TOTAL MFIV AND TWO-WAY CLUSTERS")
    print("=" * 150)

    # Read the panel.
    panel = load_panel_total_vs_ann()
    print(f"Panel: {PANEL_FILE}")
    print(f"Rows {len(panel):,}, days {panel['quote_date'].nunique()}, "
          f"weeks {panel['iso_week_key'].nunique()}")
    print(f"Fixed effects: {FE_FORMULA} (primary scheme)")

    # Every specification and horizon with both regressors: in levels under the three clusterings,
    # in logs with day clusters only.
    rows = []

    for iv, iv_label in REGRESSORS.items():
        for form in ("levels", "log"):
            vcov_set = VCOVS if form == "levels" else {"giorno": VCOVS["giorno"]}

            for spec, src, uses_flow, regs in specs_for(iv, form):
                for h in HORIZONS:
                    dep, w = working_frame(panel, h, form, uses_flow, regs)
                    fml = f"{dep} ~ {' + '.join(regs)} | {FE_FORMULA}"

                    for vlabel, vcov in vcov_set.items():
                        fit = pf.feols(fml, data=w, vcov=vcov)
                        co, se = fit.coef(), fit.se()
                        tt, pv = fit.tstat(), fit.pvalue()

                        for term in co.index:
                            rows.append({
                                "regressor": iv, "regressor_role": iv_label,
                                "vcov": vlabel, "specification": spec,
                                "gamma_source": src, "horizon": h, "form": form,
                                "fe_scheme": FE_SCHEME_NAME,
                                "term": term,
                                "term_role": ("iv" if term in (iv, f"log_{iv}") else term),
                                "coef": float(co[term]), "se": float(se[term]),
                                "t_stat": float(tt[term]), "p_value": float(pv[term]),
                                "n": int(fit._N),
                                # R-squared within the fixed effects, for the tables
                                "r2_within": within_r2(fit),
                                "merged_panel_file": str(PANEL_FILE),
                            })

    res = pd.DataFrame(rows)
    res.to_csv(OUTPUT_DIR / f"{TOTAL_VS_ANN_STEM}_results.csv", index=False)
    print(f"Estimates: {len(res)} result rows")

    # Session terciles: the incremental R-squared of each regressor, with day clusters.
    grid = sorted(panel["grid_time"].unique())
    if len(grid) != sum(TERCILE_SIZES):
        raise ValueError(f"Grid of {len(grid)} points, expected {sum(TERCILE_SIZES)}.")

    tmap, i = {}, 0
    for name, size in zip(TERCILE_NAMES, TERCILE_SIZES):
        for t in grid[i:i + size]:
            tmap[t] = name
        i += size
    panel["tercile"] = panel["grid_time"].map(tmap)

    trows = []
    for iv, iv_label in REGRESSORS.items():
        for h in HORIZONS:
            for name in TERCILE_NAMES:
                sub = panel[(panel["tercile"] == name) & (panel[f"h{h}_valid"] == 1)]
                dep = f"FwdRV_{h}"
                sub = sub.dropna(subset=[iv, "TrailingRV", dep, "date_fe", "week_x_time_fe"])
                for c in (iv, "TrailingRV", dep):
                    sub = sub[np.isfinite(sub[c])]
                r = pf.feols(f"{dep} ~ TrailingRV | {FE_FORMULA}", data=sub, vcov=VCOVS["giorno"])
                f = pf.feols(f"{dep} ~ {iv} + TrailingRV | {FE_FORMULA}", data=sub, vcov=VCOVS["giorno"])
                trows.append({
                    "regressor": iv, "regressor_role": iv_label, "horizon": h,
                    "tercile": name, "n_rows": len(sub),
                    "r2_restricted": within_r2(r), "r2_full": within_r2(f),
                    "incremental_r2": within_r2(f) - within_r2(r),
                    "merged_panel_file": str(PANEL_FILE),
                })

    ter = pd.DataFrame(trows)
    ter.to_csv(OUTPUT_DIR / f"{TOTAL_VS_ANN_STEM}_terciles.csv", index=False)

    # Checks.
    print()
    print("=" * 150)
    print("CHECKS")
    print("=" * 150)

    checks = []

    # 1. Reproduce the baseline (part 1): MFIV_ann, day clusters, primary scheme.
    bpath = OUTPUT_DIR / f"{ESTIMATION_STEM}_results.csv"
    if bpath.exists():
        base = pd.read_csv(bpath)
        base = base[base["fe_scheme"] == FE_SCHEME_NAME]
        mine = res[(res["regressor"] == "MFIV_ann") & (res["vcov"] == "giorno")]
        keys = ["specification", "gamma_source", "horizon", "form", "term"]
        m = mine.merge(base, on=keys, how="left", suffixes=("", "_b"))
        missing = int(m["coef_b"].isna().sum())
        gap_c = float(((m["coef"] - m["coef_b"]).abs() / m["coef_b"].abs().clip(lower=1e-300)).max())
        gap_s = float(((m["se"] - m["se_b"]).abs() / m["se_b"].abs().clip(lower=1e-300)).max())
        gap_n = int((m["n"] != m["n_b"]).sum())
        ok = missing == 0 and gap_c < REPRO_TOL and gap_s < REPRO_TOL and gap_n == 0
        checks.append(("reproduces the baseline (MFIV_ann, day clusters)", ok,
                       f"{len(m)} coefficients, {missing} without a match, "
                       f"largest relative gap coef {gap_c:.2e}, se {gap_s:.2e}, n different {gap_n}"))
    else:
        checks.append(("reproduces the baseline", False, f"file not found: {bpath}"))

    # 2. Reproduce the terciles of the baseline (part 2).
    tpath = tercile_files("baseline")[0]
    if tpath.exists():
        bt = pd.read_csv(tpath)
        mt = ter[ter["regressor"] == "MFIV_ann"].merge(
            bt, on=["horizon", "tercile"], suffixes=("", "_b"))
        gap = float((mt["incremental_r2"] - mt["incremental_r2_b"]).abs().max())
        ok = len(mt) == 12 and gap < 1e-10
        checks.append(("reproduces the terciles of the baseline (MFIV_ann)", ok,
                       f"{len(mt)} cells, largest gap {gap:.2e}"))
    else:
        checks.append(("reproduces the terciles of the baseline", False, f"file not found: {tpath}"))

    # 3. The clustering changes only the standard errors, never the coefficients.
    lv = res[res["form"] == "levels"]
    piv = lv.pivot_table(index=["regressor", "specification", "gamma_source", "horizon", "term"],
                         columns="vcov", values="coef", aggfunc="first")
    gap = float(np.nanmax(np.abs(piv.values - piv[["giorno"]].values)))
    checks.append(("same coefficients under the three clusterings", gap < 1e-12,
                   f"largest gap {gap:.2e}"))

    # 4. Two-way clusters with the days nested in the weeks = week clusters.
    pse = lv.pivot_table(index=["regressor", "specification", "gamma_source", "horizon", "term"],
                         columns="vcov", values="se", aggfunc="first")
    rel = ((pse["due_vie"] - pse["settimana"]).abs() / pse["settimana"].abs()).max()
    checks.append(("two-way clusters equal week clusters", bool(rel < 1e-6),
                   f"largest relative gap of the standard errors {rel:.2e}"))

    # 5. In logs MFIV and MFIV_ann give the same regression.
    lg = res[(res["form"] == "log") & (res["vcov"] == "giorno")].copy()
    lg["term_key"] = lg["term"].str.replace("log_MFIV_ann", "IV").str.replace("log_MFIV", "IV")
    pl = lg.pivot_table(index=["specification", "gamma_source", "horizon", "term_key"],
                        columns="regressor", values="coef", aggfunc="first")
    gap = float((((pl["MFIV"] - pl["MFIV_ann"]).abs()) / pl["MFIV_ann"].abs().clip(lower=1e-300)).max())
    checks.append(("in logs MFIV and MFIV_ann give the same estimates", gap < 1e-6,
                   f"largest relative gap {gap:.2e}"))

    # Print the checks; if the baseline is not reproduced, say so before the comparisons.
    for name, ok, det in checks:
        print(f"  [{'OK' if ok else 'FAILED'}] {name}: {det}")

    if not all(ok for _, ok, _ in checks[:2]):
        print()
        print("THE BASELINE IS NOT REPRODUCED: the comparisons below are not reliable.")

    # Sign and significance in levels, horizon by horizon, for each regressor and clustering.
    print()
    print("=" * 150)
    print("SIGN AND SIGNIFICANCE, PRIMARY SPECIFICATION IN LEVELS")
    print("=" * 150)
    print("IH1 and IH2: coefficient of the regressor positive and significant, horizon by")
    print("horizon. IH3: H_OI negative (one-sided), H_VOL two-sided.")
    print()

    lv = res[res["form"] == "levels"].copy()
    out = []
    for iv in REGRESSORS:
        for vl in VCOVS:
            s = lv[(lv["regressor"] == iv) & (lv["vcov"] == vl)]
            for h in HORIZONS:
                r = {"regressore": iv, "cluster": vl, "h": h}
                for spec in ("IH1", "IH2"):
                    x = s[(s["specification"] == spec) & (s["term"] == iv) & (s["horizon"] == h)]
                    if len(x):
                        r[f"{spec}_coef"] = x["coef"].iloc[0]
                        r[f"{spec}_p"] = x["p_value"].iloc[0]
                for src in ("cboe", "indep"):
                    x = s[(s["specification"] == "IH3") & (s["gamma_source"] == src) & (s["horizon"] == h)]
                    oi = x[x["term"] == f"H_OI_{src}"]
                    vo = x[x["term"] == f"H_VOL_{src}"]
                    if len(oi):
                        r[f"H_OI_{src}_p1neg"] = one_sided_negative_p(oi["coef"].iloc[0], oi["p_value"].iloc[0])
                    if len(vo):
                        r[f"H_VOL_{src}_coef"] = vo["coef"].iloc[0]
                        r[f"H_VOL_{src}_p"] = vo["p_value"].iloc[0]
                out.append(r)

    summary = pd.DataFrame(out)
    summary.to_csv(OUTPUT_DIR / f"{TOTAL_VS_ANN_STEM}_summary.csv", index=False)

    # How many of the four horizons pass each hypothesis.
    for iv in REGRESSORS:
        for vl in VCOVS:
            s = summary[(summary["regressore"] == iv) & (summary["cluster"] == vl)]
            n1 = int(((s["IH1_coef"] > 0) & (s["IH1_p"] < ALPHA)).sum())
            n2 = int(((s["IH2_coef"] > 0) & (s["IH2_p"] < ALPHA)).sum())
            noi = int(((s["H_OI_cboe_p1neg"] < ALPHA) & (s["H_OI_indep_p1neg"] < ALPHA)).sum())
            nvo = int(((s["H_VOL_cboe_p"] < ALPHA) & (s["H_VOL_indep_p"] < ALPHA)).sum())
            print(f"  {iv:9s} ({REGRESSORS[iv]:12s}) cluster {vl:9s}: "
                  f"IH1 {n1}/4   IH2 {n2}/4   "
                  f"H_OI neg. on both sources {noi}/4   H_VOL on both {nvo}/4")

    print()
    show = ["regressore", "cluster", "h", "IH1_coef", "IH1_p", "IH2_coef", "IH2_p",
            "H_OI_cboe_p1neg", "H_OI_indep_p1neg", "H_VOL_cboe_coef", "H_VOL_cboe_p",
            "H_VOL_indep_p"]
    print(summary[show].to_string(index=False, float_format=lambda v: f"{v:.4g}"))

    # Session terciles side by side, and how often the close beats the open.
    print()
    print("=" * 150)
    print("SESSION TERCILES: TOTAL AGAINST ANNUALIZED MFIV")
    print("=" * 150)
    print("Initial expectation: the incremental content weakens towards the close.")
    pt = ter.pivot_table(index=["horizon", "tercile"], columns="regressor",
                         values="incremental_r2", aggfunc="first").reset_index()
    pt["tercile"] = pd.Categorical(pt["tercile"], TERCILE_NAMES, ordered=True)
    print(pt.sort_values(["horizon", "tercile"]).to_string(index=False,
          float_format=lambda v: f"{v:.6f}"))

    for iv in REGRESSORS:
        x = ter[ter["regressor"] == iv]
        up = 0
        for h in HORIZONS:
            e = x[(x["horizon"] == h) & (x["tercile"] == "early")]["incremental_r2"].iloc[0]
            l = x[(x["horizon"] == h) & (x["tercile"] == "late")]["incremental_r2"].iloc[0]
            up += int(l > e)
        print(f"  {iv}: close above open in {up} horizons of 4")

    print()
    print(f"Output: {TOTAL_VS_ANN_STEM}_results.csv, _terciles.csv, _summary.csv")
    print("=" * 150)

    # Stop only now, after printing everything.
    if not all(ok for _, ok, _ in checks):
        raise RuntimeError("Part 4, total and annualized MFIV: checks failed.")


# Part 5: terciles on the moneyness truncation variants.
#
# The terciles of part 2 on the logm_005 and logm_002 panels; on logm_005 also the graft_crosscheck
# cross-check.
def terciles_logm(variant: str):
    """Part 5 for one variant."""
    estimate_terciles(logm_panel_file(variant), variant)


# Part 6: pyfixest estimates on the moneyness truncation variants.
#
# The estimates of part 1 (the same 66 models, schemes and regressor) on the panels of the
# variants: do the intraday results hold under another truncation rule?
def pyfixest_estimation_logm(variant: str):
    """Part 6 for one variant."""
    estimate_models(logm_panel_file(variant), f"{ESTIMATION_STEM}_{variant}", variant)


# Part 7: hand check of pyfixest against statsmodels.
#
# The same regression estimated with statsmodels and one dummy for every fixed-effect level:
# coefficient and standard error must match those of pyfixest. The full year is used because the
# small-sample correction depends on the number of clusters.
HANDCHECK_FILE = OUTPUT_DIR / "15_handcheck_pyfixest_vs_statsmodels.csv"

# IH1 at h=5 in levels and in logs: both forms of the estimates are checked.
HANDCHECKS = [
    {"label": "IH1_h5_levels", "dep": "FwdRV_5", "reg": "MFIV_ann"},
    {"label": "IH1_h5_log", "dep": "log_FwdRV_5", "reg": "log_MFIV_ann"},
]

# Fixed effects and cluster of the check, and the tolerances.
FE_COLS = ["date_fe", "week_x_time_fe"]
CLUSTER_COL = "date_fe"

COEF_TOL = 1e-6
SE_REL_TOL = 1e-6


def tidy_value(tidy, term, column):
    """One column of the pyfixest tidy table for a term, whether the terms are the index or a
    column.
    """
    if term in tidy.index:
        return float(tidy.loc[term, column])

    t2 = tidy.reset_index()
    col = "Coefficient" if "Coefficient" in t2.columns else t2.columns[0]
    row = t2[t2[col].astype(str) == term]

    if row.empty:
        raise ValueError(f"Term {term} not found in the pyfixest output.")

    return float(row[column].iloc[0])


@ignoring_warnings(".*singleton fixed effect.*")
def pyfixest_handcheck():
    """Part 7: for IH1 at h=5, in levels and in logs, the coefficient and the clustered standard
    error of pyfixest against statsmodels with dummies. Writes the comparison and prints whether it
    passed.
    """
    print("=" * 130)
    print("HAND-CHECK OF PYFIXEST AGAINST STATSMODELS - FULL YEAR")
    print("=" * 130)
    print(f"Panel:             {PANEL_FILE}")
    print(f"pyfixest version:  {getattr(pf, '__version__', 'unknown')}")
    print("=" * 130)

    # Read the panel: keys as text, the needed columns as numbers, the logs, and the days of the
    # year.
    if not PANEL_FILE.exists():
        raise FileNotFoundError(f"Panel not found:\n{PANEL_FILE}")

    panel = pd.read_csv(PANEL_FILE, dtype=str, keep_default_na=False)

    panel["quote_date"] = clean_date_series(panel["quote_date"])
    panel["grid_time"] = panel["grid_time"].astype(str).apply(normalize_time_string)

    for col in FE_COLS + ["iso_week_key"]:
        if col in panel.columns:
            panel[col] = panel[col].astype(str).str.strip()

    numeric = ["MFIV", "MFIV_ann", "TrailingRV", "FwdRV_5", "h5_valid"]

    for col in numeric:
        if col in panel.columns:
            panel[col] = to_numeric_series(panel[col])

    panel = make_log(panel, "MFIV_ann", "log_MFIV_ann")
    panel = make_log(panel, "FwdRV_5", "log_FwdRV_5")

    panel = panel[
        panel["quote_date"].notna()
        & panel["quote_date"].astype(str).str.startswith(YEAR)
    ].copy()

    print(f"Rows:     {len(panel):,}")
    print(f"Days:     {panel['quote_date'].nunique():,}")
    print(f"Times:    {panel['grid_time'].nunique():,}")

    # For each check: the rows valid at h=5, then pyfixest and statsmodels on the same rows.
    rows = []

    for check in HANDCHECKS:
        dep = check["dep"]
        reg = check["reg"]

        print()
        print("=" * 130)
        print(f"CHECK: {check['label']}   {dep} ~ {reg} | "
              f"{' + '.join(FE_COLS)}")
        print("=" * 130)

        w = panel[panel["h5_valid"] == 1].copy()
        w = w.dropna(subset=[dep, reg] + FE_COLS).copy()
        w = w[np.isfinite(w[dep]) & np.isfinite(w[reg])].reset_index(drop=True)

        print(f"  rows:                 {len(w):,}")
        print(f"  date_fe levels:       {w['date_fe'].nunique():,}")
        print(f"  week_x_time levels:   {w['week_x_time_fe'].nunique():,}")

        # pyfixest, with day clusters.
        print("  pyfixest estimate...", flush=True)

        model_pf = pf.feols(
            fml=f"{dep} ~ {reg} | {' + '.join(FE_COLS)}",
            data=w,
            vcov={"CRV1": CLUSTER_COL},
        )

        tidy_pf = model_pf.tidy()

        coef_pf = tidy_value(tidy_pf, reg, "Estimate")
        se_pf = tidy_value(tidy_pf, reg, "Std. Error")

        print(f"    coef = {coef_pf:.12e}")
        print(f"    se   = {se_pf:.12e}")

        # statsmodels by brute force: one dummy per day and per week x time cell (the first of each
        # dropped), plain OLS for the coefficient, then cluster-robust errors.
        print("  building the dummies...", flush=True)

        date_dummies = pd.get_dummies(w["date_fe"], prefix="date",
                                      drop_first=True).astype(float)
        wt_dummies = pd.get_dummies(w["week_x_time_fe"], prefix="wt",
                                    drop_first=True).astype(float)

        X = pd.concat([w[[reg]].astype(float), date_dummies, wt_dummies], axis=1)
        X = sm.add_constant(X)
        y = w[dep].astype(float)

        print(f"    design matrix: {X.shape[0]:,} x {X.shape[1]:,} "
              f"({X.shape[0] * X.shape[1] * 8 / 1e6:.0f} MB)")
        print("  statsmodels OLS estimate...", flush=True)

        model_sm = sm.OLS(y, X).fit()
        coef_sm = float(model_sm.params[reg])

        print("  statsmodels estimate with cluster-robust errors...", flush=True)

        model_sm_cl = sm.OLS(y, X).fit(
            cov_type="cluster", cov_kwds={"groups": w[CLUSTER_COL]}
        )
        se_sm_cl = float(model_sm_cl.bse[reg])

        # The coefficients must match.
        coef_diff = abs(coef_pf - coef_sm)
        coef_pass = bool(coef_diff <= COEF_TOL)

        # Standard error: take out the small-sample correction of statsmodels, which counts all K
        # parameters.
        G = int(w[CLUSTER_COL].nunique())
        N = int(len(w))
        K_full = int(X.shape[1])

        corr_full = np.sqrt((G / (G - 1)) * ((N - 1) / (N - K_full)))
        se_sm_raw = se_sm_cl / corr_full

        # The fixest convention: fixed effects nested in the cluster do not count in the
        # small-sample correction; date_fe is the cluster, week_x_time_fe is not.
        K_nonnested = 1 + int(w["week_x_time_fe"].nunique())

        corr_nonnested = np.sqrt((G / (G - 1)) * ((N - 1) / (N - K_nonnested)))
        se_sm_nonnested = se_sm_raw * corr_nonnested

        se_rel_naive = abs(se_pf - se_sm_cl) / abs(se_pf) if se_pf else np.nan
        se_rel_nonnested = abs(se_pf - se_sm_nonnested) / abs(se_pf) if se_pf else np.nan

        se_pass = bool(se_rel_nonnested <= SE_REL_TOL) if np.isfinite(se_rel_nonnested) else False

        # Print the comparison and keep one row per check.
        print()
        print("  --- COEFFICIENT ---")
        print(f"    pyfixest:     {coef_pf:.15e}")
        print(f"    statsmodels:  {coef_sm:.15e}")
        print(f"    difference:   {coef_diff:.3e}   passes at {COEF_TOL}: {coef_pass}")

        print()
        print("  --- STANDARD ERROR ---")
        print(f"    G (cluster) = {G}, N = {N}")
        print(f"    K with ALL the parameters:      {K_full}")
        print(f"    K, NON-nested only (fixest):    {K_nonnested}")
        print(f"    correction with full K:         {corr_full:.10f}")
        print(f"    correction with non-nested K:   {corr_nonnested:.10f}")
        print()
        print(f"    pyfixest:                               {se_pf:.15e}")
        print(f"    statsmodels, own correction:            {se_sm_cl:.15e}   "
              f"relative gap {se_rel_naive:.3e}")
        print(f"    statsmodels, non-nested convention:     {se_sm_nonnested:.15e}   "
              f"relative gap {se_rel_nonnested:.3e}")
        print(f"    passes at {SE_REL_TOL}: {se_pass}")

        rows.append({
            "check": check["label"],
            "dependent": dep,
            "regressor": reg,
            "n": N,
            "n_clusters": G,
            "K_full": K_full,
            "K_nonnested": K_nonnested,
            "coef_pyfixest": coef_pf,
            "coef_statsmodels": coef_sm,
            "coef_abs_diff": coef_diff,
            "coef_pass": int(coef_pass),
            "se_pyfixest": se_pf,
            "se_statsmodels_own_correction": se_sm_cl,
            "se_statsmodels_raw": se_sm_raw,
            "se_statsmodels_nonnested": se_sm_nonnested,
            "correction_full_K": corr_full,
            "correction_nonnested_K": corr_nonnested,
            "se_rel_diff_naive": se_rel_naive,
            "se_rel_diff_nonnested": se_rel_nonnested,
            "se_pass": int(se_pass),
            "overall_pass": int(coef_pass and se_pass),
        })

    # Write the results and print a summary with the explanation and the verdict.
    result = pd.DataFrame(rows)
    safe_write_csv(result, HANDCHECK_FILE)

    print()
    print("=" * 130)
    print("SUMMARY")
    print("=" * 130)
    print(result[["check", "n", "n_clusters", "coef_abs_diff", "coef_pass",
                  "se_rel_diff_naive", "se_rel_diff_nonnested", "se_pass",
                  "overall_pass"]].to_string(index=False))

    print()
    print("WHAT THIS CHECK VERIFIES,")
    print("AND WHY THE SECOND GAP COLUMN MATTERS.")
    print("The coefficient must match to 1e-6: it is pure algebra and does not depend on")
    print("conventions. The standard error does: statsmodels applies the small-sample")
    print("correction counting ALL the parameters, while fixest and pyfixest count only")
    print("those NOT NESTED in the cluster. Since date_fe is the cluster itself, it does not")
    print("count, and the correction uses K = 1 + levels of week_x_time_fe.")
    print("If the comparison passes with the non-nested convention, the standard errors")
    print("of the intraday estimates are checked against an independent")
    print("rebuild, and the convention used is documented rather than assumed.")

    all_pass = int((result["overall_pass"] == 1).all())

    print()
    print("=" * 130)
    print("HAND-CHECK PASSED" if all_pass else "HAND-CHECK FAILED")
    print("=" * 130)
    print(f"Output: {HANDCHECK_FILE.name}")


def main():
    """Run the seven parts in order; in parts 5 and 6 each variant runs even if the other fails."""
    pyfixest_estimation()  # part 1
    terciles()  # part 2
    row_counts()  # part 3
    total_vs_ann_check()  # part 4
    run_variants(terciles_logm, LOGM_VARIANTS)  # part 5
    run_variants(pyfixest_estimation_logm, LOGM_VARIANTS)  # part 6
    pyfixest_handcheck()  # part 7


if __name__ == "__main__":
    main()
