"""Step 07: the daily regression panel for 2025, one row per session (250 rows).

Each row holds the realized variance of the index and its windows, the session mean of the MFIV
and its value at 09:31, the gamma concentration from both sources (the vendor's gamma, which is
the main one, and the Black '76 gamma) and the calendar flags.

Part 1: the base panel and its checks.
Part 2: the logm_005 and logm_002 variants, where the MFIV block is computed only on the strikes
inside the |ln(K/F)| band.

Input:  CBOE/Data/03_mfiv/, CBOE/Data/04_gamma_herfindahl/, CBOE/Data/05_spx_minute_bars/
Output: CBOE/Data/07_daily_panel/
"""

import re

import numpy as np
import pandas as pd

from common import (
    DATA_DIR,
    EARLY_CLOSE_DATES,
    EARLY_CLOSE_SECONDS,
    EARLY_CLOSE_TIMES,
    REGULAR_CLOSE,
    REGULAR_CLOSE_SECONDS,
    YEAR,
    clean_date_series,
    output_dir,
)

OUTPUT_DIR = output_dir("07_daily_panel")


# Settings shared by the two parts. Only the MFIV rows flagged ok enter the daily means.
USE_ONLY_OK_MFIV_ROWS = True

# The MFIV and gamma series start at 09:31. The 09:31 value can come from a minute up to 2 minutes
# away.
SURFACE_START_TIME = "09:31:00"
SNAPSHOT_TIME = "09:31:00"
SNAPSHOT_TOLERANCE_MINUTES = 2
SNAPSHOT_TOLERANCE_SECONDS = SNAPSHOT_TOLERANCE_MINUTES * 60


def time_string_to_seconds(time_string: str) -> int:
    """One HH:MM:SS time as seconds after midnight."""
    h, m, s = str(time_string).split(":")
    return int(h) * 3600 + int(m) * 60 + int(s)


def parse_time_to_seconds(series: pd.Series) -> pd.Series:
    """HH:MM:SS times as seconds after midnight (NaN when a time cannot be read)."""
    t = pd.to_datetime(series.astype(str), format="%H:%M:%S", errors="coerce")
    return t.dt.hour * 3600 + t.dt.minute * 60 + t.dt.second


def add_time_seconds(df: pd.DataFrame, time_col: str = "quote_time") -> pd.DataFrame:
    """Copy of df with _time_seconds, the quote time in seconds after midnight."""
    out = df.copy()
    out["_time_seconds"] = parse_time_to_seconds(out[time_col])
    return out


SURFACE_START_SECONDS = time_string_to_seconds(SURFACE_START_TIME)
SNAPSHOT_SECONDS = time_string_to_seconds(SNAPSHOT_TIME)


# Part 1: the daily regression panel, one row for each trading day of 2025.
EXPECTED_ROW_COUNT = 250

# Inputs: the intraday MFIV of step 03 and the intraday gamma of step 04, from the vendor's gamma
# and from the Black '76 gamma.
MFIV_FOLDER_NAME = "03_mfiv"
MFIV_INTRADAY_FILE_NAME = "03_mfiv_intraday_2025_all.csv"

GAMMA_CBOE_FOLDER_NAME = "04_gamma_herfindahl"
GAMMA_CBOE_INTRADAY_FILE_NAME = "04_gamma_cboe_intraday_2025_all.csv"

GAMMA_INDEP_FOLDER_NAME = "04_gamma_herfindahl"
GAMMA_INDEP_INTRADAY_FILE_NAME = "04_gamma_intraday_2025_all.csv"

# Source of the gamma behind H_OI_t and H_VOL_t; the other source goes in the columns with a
# suffix. "cboe" is the vendor's gamma (column gamma), which does not depend on the thesis's own
# code; "indep" is the gamma recomputed under Black '76.
GAMMA_PRIMARY_SOURCE = "cboe"

# The one-minute bars come from the CSV files of step 05, already in New York time and labelled at
# the end of each bar, so the realized variance has a single implementation.
SPX_FOLDER_NAME = "05_spx_minute_bars"
SPX_CSV_GLOB = "05_SPX_*_RV.csv"

# Estimator of the realized variance. "consecutive" uses log(close_t / close_t-1) between bars, the
# standard in the literature; "within_bar" uses log(close / open) inside each bar, which misses the
# moves between bars and understates the variance. The estimator not chosen goes in
# RV_t_alt_estimator and the two are compared at the end of the run.
RV_ESTIMATOR = "consecutive"

# Output files.
OUTPUT_PANEL_FILE_NAME = "07_daily_regression_panel_2025.csv"
OUTPUT_VALIDATION_FILE_NAME = "07_daily_regression_panel_2025_validation.csv"

# Only the gamma rows flagged ok enter the daily means.
USE_ONLY_OK_GAMMA_ROWS = True

# The session starts at 09:30 and the opening window ends at 10:00. The close is set day by day
# (session_end_seconds_for).
SESSION_START_TIME = "09:30:00"
OPEN_WINDOW_END_TIME = "10:00:00"


# Full paths.
MFIV_FILE = DATA_DIR / MFIV_FOLDER_NAME / MFIV_INTRADAY_FILE_NAME
GAMMA_CBOE_FILE = DATA_DIR / GAMMA_CBOE_FOLDER_NAME / GAMMA_CBOE_INTRADAY_FILE_NAME
GAMMA_INDEP_FILE = DATA_DIR / GAMMA_INDEP_FOLDER_NAME / GAMMA_INDEP_INTRADAY_FILE_NAME

SPX_DIR = DATA_DIR / SPX_FOLDER_NAME

OUTPUT_PANEL_FILE = OUTPUT_DIR / OUTPUT_PANEL_FILE_NAME
OUTPUT_VALIDATION_FILE = OUTPUT_DIR / OUTPUT_VALIDATION_FILE_NAME

SESSION_START_SECONDS = time_string_to_seconds(SESSION_START_TIME)
OPEN_WINDOW_END_SECONDS = time_string_to_seconds(OPEN_WINDOW_END_TIME)


def session_end_seconds_for(quote_date) -> int:
    """Closing time of a session in seconds: 16:00, or 13:00 on the three early closes. Bloomberg
    keeps publishing bars at an almost flat price after an early close, so the close has to be set
    day by day (dates and times in common.py).
    """
    return EARLY_CLOSE_SECONDS.get(str(quote_date), REGULAR_CLOSE_SECONDS)


def require_file(file_path):
    """Stop with an error if the file is not there."""
    if not file_path.exists():
        raise FileNotFoundError(f"File not found:\n{file_path}")


def require_columns(df: pd.DataFrame, required_cols, file_label: str):
    """Stop with an error if df lacks any of the required columns."""
    missing = [c for c in required_cols if c not in df.columns]

    if missing:
        raise ValueError(f"Columns missing in {file_label}: {missing}")


def normalize_colname(name) -> str:
    """Column name in lower case with only letters and digits, for matching."""
    return re.sub(r"[^a-z0-9]", "", str(name).strip().lower())


def detect_column(columns, candidates):
    """First of the candidate names found among the columns, ignoring case and punctuation, or
    None.
    """
    normalized_map = {normalize_colname(c): c for c in columns}

    for candidate in candidates:
        key = normalize_colname(candidate)

        if key in normalized_map:
            return normalized_map[key]

    return None


def third_friday_flag(date_string: str) -> int:
    """1 if the date is the third Friday of its month (the monthly expiry), 0 otherwise."""
    d = pd.to_datetime(date_string, errors="coerce")

    if pd.isna(d):
        return 0

    if d.weekday() == 4 and 15 <= d.day <= 21:
        return 1

    return 0


def load_spx_from_trim_csv() -> pd.DataFrame:
    """Read the one-minute SPX bars written by step 05, already in New York time and labelled at
    the end of each bar (columns Underlying, Date, time, open, close, high, low, RV). Keeps the
    bars of the year after 09:30 and up to each day's close, one per minute.
    """
    if not SPX_DIR.exists():
        raise FileNotFoundError(
            f"SPX folder not found:\n{SPX_DIR}\n\n"
            "Expected CBOE/Data/05_spx_minute_bars, written by 05_SPX_minute_bars.py."
        )

    # One CSV file per month.
    files = sorted(SPX_DIR.glob(SPX_CSV_GLOB))

    if not files:
        raise FileNotFoundError(
            f"No CSV found in:\n{SPX_DIR}\nWith pattern: {SPX_CSV_GLOB}\n"
            "Run 05_SPX_minute_bars.py first."
        )

    frames = []

    for file in files:
        print(f"    Reading SPX csv: {file.name}")

        raw = pd.read_csv(file, dtype=str, keep_default_na=False)

        # Find the date, time, open and close columns, whatever their exact names.
        date_col = detect_column(raw.columns, ["Date", "quote_date", "date"])
        time_col = detect_column(raw.columns, ["time", "quote_time"])
        open_col = detect_column(raw.columns, ["open", "Open"])
        close_col = detect_column(raw.columns, ["close", "Close"])

        for col, label in ((date_col, "Date"), (time_col, "time"),
                           (open_col, "open"), (close_col, "close")):
            if col is None:
                raise ValueError(
                    f"Column {label} not found in the SPX CSV:\n{file}\n\n"
                    f"Available columns:\n{list(raw.columns)}"
                )

        # Working columns.
        work = pd.DataFrame({
            "quote_date": clean_date_series(raw[date_col]),
            "quote_time": raw[time_col].astype(str).str.strip(),
            "spx_open": pd.to_numeric(raw[open_col], errors="coerce"),
            "spx_close": pd.to_numeric(raw[close_col], errors="coerce"),
            "_source_file": file.name,
        })

        # The SPX files give the time as HH:MM; the rest of the script uses HH:MM:SS.
        work["quote_time"] = work["quote_time"].apply(
            lambda x: x if re.fullmatch(r"\d{2}:\d{2}:\d{2}", str(x)) else
            (str(x) + ":00" if re.fullmatch(r"\d{1,2}:\d{2}", str(x)) else None)
        )

        # Keep the rows with a date, a time and positive, finite prices.
        work = work[
            work["quote_date"].notna()
            & work["quote_time"].notna()
            & work["spx_open"].notna()
            & work["spx_close"].notna()
            & np.isfinite(work["spx_open"])
            & np.isfinite(work["spx_close"])
            & (work["spx_open"] > 0)
            & (work["spx_close"] > 0)
        ].copy()

        frames.append(work)

    # All months together, with the time in seconds and each day's close.
    out = pd.concat(frames, ignore_index=True)
    out = add_time_seconds(out)
    out["_session_end_seconds"] = out["quote_date"].map(session_end_seconds_for)

    # Keep the bars of the year after 09:30 and up to each day's close, and count the ones dropped.
    rows_before = len(out)

    out = out[
        out["quote_date"].astype(str).str.startswith(str(YEAR))
        & out["_time_seconds"].notna()
        & (out["_time_seconds"] > SESSION_START_SECONDS)
        & (out["_time_seconds"] <= out["_session_end_seconds"])
    ].copy()

    rows_after = len(out)

    # Sort and keep one bar per minute (the last one).
    out = (
        out.sort_values(["quote_date", "_time_seconds"])
        .drop_duplicates(subset=["quote_date", "quote_time"], keep="last")
        .reset_index(drop=True)
    )

    if out.empty:
        raise ValueError("No valid rows left after reading the SPX CSV files.")

    print(f"    SPX rows loaded: {len(out):,} "
          f"(dropped outside the session: {rows_before - rows_after:,})")
    print(f"    SPX days loaded: {out['quote_date'].nunique():,}")
    print(f"    SPX first date:  {out['quote_date'].min()}")
    print(f"    SPX last date:   {out['quote_date'].max()}")

    return out


def build_rv_block():
    """Daily realized variance: RV_t over the whole session, SpotRV_open (09:30-10:00), FwdRV_short
    (10:00 to the close), FwdRV_full (09:31 to the close), the other estimator for comparison, and
    the lags RV_lag1, RV_roll5 and RV_roll22, which use only the days before.
    """
    spx = load_spx_from_trim_csv()

    spx = spx.sort_values(["quote_date", "_time_seconds"]).reset_index(drop=True)

    # (a) Return inside the bar.
    spx["_ret_within"] = np.log(spx["spx_close"] / spx["spx_open"])

    # (b) Return between consecutive bars, within the same day.
    spx["_ret_consecutive"] = np.log(spx["spx_close"]) - np.log(
        spx.groupby("quote_date")["spx_close"].shift(1)
    )

    # Squared returns, and the estimator used for the RV columns.
    spx["_sq_within"] = spx["_ret_within"] ** 2
    spx["_sq_consecutive"] = spx["_ret_consecutive"] ** 2

    primary = "_sq_within" if RV_ESTIMATOR == "within_bar" else "_sq_consecutive"

    valid = spx[spx["_time_seconds"].notna()].copy()

    def window_sum(df, lo_exclusive, hi_col_or_value, name, count_name):
        """Sum and count of the squared returns of the main estimator in the window (lo_exclusive,
        hi], by day. hi is a time in seconds, or the name of the column with each day's close.
        """
        # The upper bound is either a column (each day's close) or a fixed time.
        if isinstance(hi_col_or_value, str):
            sel = df[(df["_time_seconds"] > lo_exclusive)
                     & (df["_time_seconds"] <= df[hi_col_or_value])]
        else:
            sel = df[(df["_time_seconds"] > lo_exclusive)
                     & (df["_time_seconds"] <= hi_col_or_value)]

        sel = sel[sel[primary].notna() & np.isfinite(sel[primary])]

        return (
            sel.groupby("quote_date", as_index=False)
            .agg(**{name: (primary, "sum"), count_name: (primary, "count")})
        )

    # RV_t is the whole session, SpotRV_open runs from 09:30 to 10:00 and FwdRV_short from 10:00 to
    # the close, so SpotRV_open + FwdRV_short = RV_t (checked in validate_panel).
    rv_t = window_sum(valid, SESSION_START_SECONDS, "_session_end_seconds",
                      "RV_t", "n_returns_full_session")

    spot_open = window_sum(valid, SESSION_START_SECONDS, OPEN_WINDOW_END_SECONDS,
                           "SpotRV_open", "n_returns_open_window")

    fwd_short = window_sum(valid, OPEN_WINDOW_END_SECONDS, "_session_end_seconds",
                           "FwdRV_short", "n_returns_fwd_short")

    # FwdRV_full runs from 09:31 to the close. With the consecutive-close estimator it equals RV_t
    # by construction: the first bar has no bar before it, so there is no 09:31 return and both
    # sums start with the 09:32 one. The strict bound is still the right definition in general.
    fwd_full_sel = valid[
        (valid["_time_seconds"] > SURFACE_START_SECONDS)
        & (valid["_time_seconds"] <= valid["_session_end_seconds"])
    ]
    fwd_full_sel = fwd_full_sel[fwd_full_sel[primary].notna()
                                & np.isfinite(fwd_full_sel[primary])]

    fwd_full_block = (
        fwd_full_sel.groupby("quote_date", as_index=False)
        .agg(FwdRV_full=(primary, "sum"), n_returns_fwd_full=(primary, "count"))
    )

    # The other estimator over the whole session, for comparison.
    alt = "_sq_consecutive" if primary == "_sq_within" else "_sq_within"

    alt_sel = valid[
        (valid["_time_seconds"] > SESSION_START_SECONDS)
        & (valid["_time_seconds"] <= valid["_session_end_seconds"])
    ]
    alt_sel = alt_sel[alt_sel[alt].notna() & np.isfinite(alt_sel[alt])]

    rv_alt = (
        alt_sel.groupby("quote_date", as_index=False)
        .agg(RV_t_alt_estimator=(alt, "sum"))
    )

    # One row per day with every window, in date order.
    out = rv_t.merge(spot_open, on="quote_date", how="outer")
    out = out.merge(fwd_short_block := fwd_short, on="quote_date", how="outer")
    out = out.merge(fwd_full_block, on="quote_date", how="outer")
    out = out.merge(rv_alt, on="quote_date", how="outer")

    out["_date_dt"] = pd.to_datetime(out["quote_date"], errors="coerce")
    out = out.sort_values("_date_dt").reset_index(drop=True)

    # Lags of RV_t: the day before, and the mean of the 5 and of the 22 days before. shift(1) keeps
    # the current day out.
    out["RV_lag1"] = out["RV_t"].shift(1)
    out["RV_roll5"] = out["RV_t"].shift(1).rolling(window=5, min_periods=5).mean()
    out["RV_roll22"] = out["RV_t"].shift(1).rolling(window=22, min_periods=22).mean()

    out = out.drop(columns=["_date_dt"])

    return out


def load_mfiv() -> pd.DataFrame:
    """Read the intraday MFIV of step 03 and add mfiv_ann = mfiv / tau, the annualized implied
    variance.
    """
    require_file(MFIV_FILE)

    df = pd.read_csv(MFIV_FILE, dtype=str, keep_default_na=False)
    require_columns(df, ["quote_date", "quote_time", "mfiv", "mfiv_flag", "tau"],
                    "MFIV intraday file")

    df["quote_date"] = clean_date_series(df["quote_date"])
    df["mfiv"] = pd.to_numeric(df["mfiv"], errors="coerce")
    df["tau"] = pd.to_numeric(df["tau"], errors="coerce")

    # Annualized implied variance, mfiv / tau. mfiv is the variance left until expiry, so its
    # session mean is about half of RV_t when volatility is constant; mfiv / tau estimates sigma^2
    # whatever the time left.
    df["mfiv_ann"] = np.where(
        df["tau"].notna() & (df["tau"] > 0) & df["mfiv"].notna(),
        df["mfiv"] / df["tau"],
        np.nan,
    )
    df = add_time_seconds(df)
    df["_session_end_seconds"] = df["quote_date"].map(session_end_seconds_for)

    return df


def build_mfiv_daily_mean(df: pd.DataFrame) -> pd.DataFrame:
    """Session means of the MFIV by day, from 09:31 to the close, on the ok rows: MFIV_t,
    MFIV_ann_t, tau_open (the largest tau, at the open), the number of rows, and MFIV_session_t.
    """
    # Rows from 09:31 to the day's close with a finite MFIV.
    mask = (
        df["quote_date"].notna()
        & df["_time_seconds"].notna()
        & (df["_time_seconds"] >= SURFACE_START_SECONDS)
        & (df["_time_seconds"] <= df["_session_end_seconds"])
        & df["mfiv"].notna()
        & np.isfinite(df["mfiv"])
    )

    if USE_ONLY_OK_MFIV_ROWS:
        mask = mask & (df["mfiv_flag"] == "ok")

    # Means by day. tau falls during the day, so its maximum is tau at the open.
    out = (
        df[mask].groupby("quote_date", as_index=False)
        .agg(MFIV_t=("mfiv", "mean"),
             MFIV_ann_t=("mfiv_ann", "mean"),
             tau_open=("tau", "max"),
             n_mfiv_ok_rows=("mfiv", "count"))
    )

    # MFIV_session_t = MFIV_ann_t * tau at the open: the implied variance on the scale of one
    # session, so the Mincer-Zarnowitz benchmark is (0, 1) in levels and in logs. On the early
    # closes the right tau comes in on its own, because tau_open is read from the data.
    out["MFIV_session_t"] = out["MFIV_ann_t"] * out["tau_open"]

    return out


def build_mfiv_0931_snapshot(df: pd.DataFrame) -> pd.DataFrame:
    """MFIV at 09:31 by day: the 09:31 minute if it is ok, otherwise the closest ok minute within 2
    minutes. mfiv_0931_status says which; a day with neither gets an empty row.
    """
    work = df.copy()
    # Distance of each minute from 09:31, in seconds.
    work["_distance_to_0931"] = (work["_time_seconds"] - SNAPSHOT_SECONDS).abs()

    rows = []

    for quote_date, day in work.groupby("quote_date", sort=True):
        # Ok minutes with a finite MFIV.
        valid = day[
            day["mfiv"].notna()
            & np.isfinite(day["mfiv"])
            & (day["mfiv_flag"] == "ok")
            & day["_time_seconds"].notna()
        ]

        # The 09:31 minute if it is there, otherwise the closest one within 2 minutes.
        exact = valid[valid["quote_time"] == SNAPSHOT_TIME]

        if not exact.empty:
            selected, status = exact.iloc[0], "exact_0931_ok"
        else:
            nearby = valid[valid["_distance_to_0931"] <= SNAPSHOT_TOLERANCE_SECONDS]

            # Nothing within 2 minutes: an empty row with its status.
            if nearby.empty:
                rows.append({
                    "quote_date": quote_date, "MFIV_0931": np.nan,
                    "MFIV_ann_0931": np.nan,
                    "mfiv_0931_quote_time": "", "mfiv_0931_status": "missing_ok_within_2min",
                    "mfiv_0931_seconds_from_0931": np.nan,
                })
                continue

            selected = nearby.sort_values("_distance_to_0931").iloc[0]
            status = "nearest_ok_within_2min"

        rows.append({
            "quote_date": quote_date,
            "MFIV_0931": float(selected["mfiv"]),
            "MFIV_ann_0931": float(selected["mfiv_ann"])
                if pd.notna(selected.get("mfiv_ann", np.nan)) else np.nan,
            "mfiv_0931_quote_time": selected["quote_time"],
            "mfiv_0931_status": status,
            "mfiv_0931_seconds_from_0931": int(selected["_time_seconds"] - SNAPSHOT_SECONDS),
        })

    return pd.DataFrame(rows)


def load_gamma(file_path, h_oi_col: str, h_vol_col: str,
               g_oi_col: str, g_vol_col: str, label: str) -> pd.DataFrame:
    """Read an intraday gamma file of step 04 (vendor or Black '76) and make the H and G columns
    numeric.
    """
    require_file(file_path)

    df = pd.read_csv(file_path, dtype=str, keep_default_na=False)
    require_columns(
        df,
        ["quote_date", "quote_time", h_oi_col, h_vol_col, g_oi_col, g_vol_col, "gamma_flag"],
        label
    )

    df["quote_date"] = clean_date_series(df["quote_date"])

    for c in (h_oi_col, h_vol_col, g_oi_col, g_vol_col):
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df = add_time_seconds(df)
    df["_session_end_seconds"] = df["quote_date"].map(session_end_seconds_for)

    return df


def gamma_daily_mean(df, h_oi_col, h_vol_col, g_oi_col, g_vol_col, suffix) -> pd.DataFrame:
    """Session means of H_OI, H_VOL, G_OI and G_VOL by day, from 09:31 to the close, on the ok
    rows. suffix is added to the column names.
    """
    # Rows from 09:31 to the day's close, only the ok ones if USE_ONLY_OK_GAMMA_ROWS.
    mask = (
        df["quote_date"].notna()
        & df["_time_seconds"].notna()
        & (df["_time_seconds"] >= SURFACE_START_SECONDS)
        & (df["_time_seconds"] <= df["_session_end_seconds"])
    )

    if USE_ONLY_OK_GAMMA_ROWS:
        mask = mask & (df["gamma_flag"] == "ok")

    return (
        df[mask].groupby("quote_date", as_index=False)
        .agg(**{
            f"H_OI_t{suffix}": (h_oi_col, "mean"),
            f"H_VOL_t{suffix}": (h_vol_col, "mean"),
            f"G_OI_raw_t{suffix}": (g_oi_col, "mean"),
            f"G_VOL_raw_t{suffix}": (g_vol_col, "mean"),
            f"n_gamma_ok_rows{suffix}": (h_oi_col, "count"),
        })
    )


def gamma_0931_snapshot(df, h_oi_col, h_vol_col, suffix) -> pd.DataFrame:
    """H_OI and H_VOL at 09:31 by day, chosen as in build_mfiv_0931_snapshot."""
    work = df.copy()
    work["_distance_to_0931"] = (work["_time_seconds"] - SNAPSHOT_SECONDS).abs()

    rows = []

    for quote_date, day in work.groupby("quote_date", sort=True):
        # Ok minutes with finite H_OI and H_VOL.
        valid = day[
            day[h_oi_col].notna() & day[h_vol_col].notna()
            & np.isfinite(day[h_oi_col]) & np.isfinite(day[h_vol_col])
            & (day["gamma_flag"] == "ok")
            & day["_time_seconds"].notna()
        ]

        # The 09:31 minute if it is there, otherwise the closest one within 2 minutes.
        exact = valid[valid["quote_time"] == SNAPSHOT_TIME]

        if not exact.empty:
            selected, status = exact.iloc[0], "exact_0931_ok"
        else:
            nearby = valid[valid["_distance_to_0931"] <= SNAPSHOT_TOLERANCE_SECONDS]

            # Nothing within 2 minutes: an empty row with its status.
            if nearby.empty:
                rows.append({
                    "quote_date": quote_date,
                    f"H_OI_0931{suffix}": np.nan, f"H_VOL_0931{suffix}": np.nan,
                    f"gamma_0931_quote_time{suffix}": "",
                    f"gamma_0931_status{suffix}": "missing_ok_within_2min",
                    f"gamma_0931_seconds_from_0931{suffix}": np.nan,
                })
                continue

            selected = nearby.sort_values("_distance_to_0931").iloc[0]
            status = "nearest_ok_within_2min"

        rows.append({
            "quote_date": quote_date,
            f"H_OI_0931{suffix}": float(selected[h_oi_col]),
            f"H_VOL_0931{suffix}": float(selected[h_vol_col]),
            f"gamma_0931_quote_time{suffix}": selected["quote_time"],
            f"gamma_0931_status{suffix}": status,
            f"gamma_0931_seconds_from_0931{suffix}": int(
                selected["_time_seconds"] - SNAPSHOT_SECONDS),
        })

    return pd.DataFrame(rows)


def build_metadata(dates: pd.Series) -> pd.DataFrame:
    """Calendar flags by day: is_early_close, and is_opex for the third Friday of the month."""
    out = pd.DataFrame({"quote_date": sorted(dates.dropna().astype(str).unique())})
    out["is_early_close"] = out["quote_date"].isin(EARLY_CLOSE_DATES).astype(int)
    out["is_opex"] = out["quote_date"].apply(third_friday_flag).astype(int)
    return out


def validate_panel(panel: pd.DataFrame) -> pd.DataFrame:
    """Checks on the finished panel: 250 rows, no day without ok MFIV or gamma rows, NaN in the
    lags only on the first days, FwdRV_full equal to RV_t, SpotRV_open + FwdRV_short equal to RV_t,
    about 210 returns on the early closes, and the days where the 09:31 value comes from a nearby
    minute or is missing.
    """
    rows = []

    def add(check, expected, actual, passed, details=""):
        """Add one check to the list."""
        rows.append({"check": check, "expected": expected, "actual": actual,
                     "passed": int(passed), "details": details})

    # 250 rows.
    add("row_count_exactly_expected", EXPECTED_ROW_COUNT, len(panel),
        len(panel) == EXPECTED_ROW_COUNT)

    # Every day has ok MFIV rows and ok gamma rows from both sources.
    for col, name in (("n_mfiv_ok_rows", "mfiv"), ("n_gamma_ok_rows", "gamma"),
                      ("n_gamma_ok_rows_indep", "gamma_indep")):
        bad = panel[panel[col].isna() | (pd.to_numeric(panel[col], errors="coerce") == 0)]
        add(f"no_day_has_zero_{name}_ok_rows", 0, len(bad), len(bad) == 0,
            ";".join(bad["quote_date"].astype(str).tolist()[:20]))

    # The lags are NaN only on the first 1, 5 and 22 days.
    ps = panel.sort_values("quote_date").reset_index(drop=True)

    for col, k in (("RV_lag1", 1), ("RV_roll5", 5), ("RV_roll22", 22)):
        expected_nan = pd.Series(False, index=ps.index)
        expected_nan.iloc[:k] = True
        bad = ps[ps[col].isna() != expected_nan]
        add(f"{col}_NaN_only_first_{k}_trading_days", 0, len(bad), len(bad) == 0,
            ";".join(bad["quote_date"].astype(str).tolist()[:20]))

    # FwdRV_full must equal RV_t (see build_rv_block): if they differ, the definition of the
    # windows has changed.
    rv = pd.to_numeric(panel["RV_t"], errors="coerce")
    fwd = pd.to_numeric(panel["FwdRV_full"], errors="coerce")
    n_ok = pd.to_numeric(panel["n_returns_full_session"], errors="coerce")
    n_fw = pd.to_numeric(panel["n_returns_fwd_full"], errors="coerce")

    diverge = panel[~np.isclose(rv, fwd, atol=1e-18, rtol=0)]
    add("FwdRV_full_identical_to_RV_t_under_consecutive_returns", 0, len(diverge),
        len(diverge) == 0,
        "attesa: identiche, perche' il rendimento delle 09:31 non esiste. "
        + ";".join(diverge["quote_date"].astype(str).tolist()[:20]))

    # The two windows also count the same number of returns.
    bad_count = panel[n_fw != n_ok]
    add("n_returns_fwd_full_equals_full_session", 0, len(bad_count),
        len(bad_count) == 0,
        ";".join(bad_count["quote_date"].astype(str).tolist()[:20]))

    # The windows add up: SpotRV_open + FwdRV_short = RV_t.
    resid = (pd.to_numeric(panel["SpotRV_open"], errors="coerce")
             + pd.to_numeric(panel["FwdRV_short"], errors="coerce") - rv).abs()
    bad_dec = panel[resid > 1e-15]
    add("SpotRV_open_plus_FwdRV_short_equals_RV_t", 0, len(bad_dec),
        len(bad_dec) == 0,
        ";".join(bad_dec["quote_date"].astype(str).tolist()[:20]))

    # Early closes: about 210 returns each, against the 230 counted when the close was fixed at
    # 16:00.
    ec = panel[panel["is_early_close"] == 1]
    n_ec = pd.to_numeric(ec["n_returns_full_session"], errors="coerce")
    add("early_close_returns_around_210", "~210",
        ";".join(n_ec.astype(str).tolist()), bool((n_ec <= 215).all()),
        "con la chiusura fissa a 16:00 erano 230")

    # Days where the 09:31 value comes from a nearby minute (diagnostic), and days where it is
    # missing (there must be none).
    for label, col in (("mfiv", "mfiv_0931_status"), ("gamma", "gamma_0931_status")):
        fb = panel[panel[col].astype(str) == "nearest_ok_within_2min"]
        ms = panel[panel[col].astype(str) == "missing_ok_within_2min"]
        add(f"{label}_0931_fallback_days", "diagnostic", len(fb), True,
            ";".join(fb["quote_date"].astype(str).tolist()[:20]))
        add(f"{label}_0931_missing_days", 0, len(ms), len(ms) == 0,
            ";".join(ms["quote_date"].astype(str).tolist()[:20]))

    return pd.DataFrame(rows)


def daily_regression_panel():
    """Part 1: build the base daily panel from the RV, MFIV and gamma blocks, check it and write it
    with its checks. Then print the two RV estimators side by side, the scale of MFIV_t against
    RV_t, the early closes and the two gamma sources.
    """
    print("=" * 120)
    print("BUILD DAILY REGRESSION PANEL 2025")
    print("=" * 120)
    print(f"DATA_DIR:            {DATA_DIR}")
    print(f"MFIV file:           {MFIV_FILE}")
    print(f"Gamma CBOE file:     {GAMMA_CBOE_FILE}")
    print(f"Gamma indep file:    {GAMMA_INDEP_FILE}")
    print(f"SPX folder:          {SPX_DIR}  (CSV files of 05_spx_minute_bars, not Excel)")
    print(f"Main gamma source:   {GAMMA_PRIMARY_SOURCE}")
    print(f"RV estimator:        {RV_ESTIMATOR}")
    print(f"Session close:       default {REGULAR_CLOSE}, "
          f"early close {sorted(EARLY_CLOSE_TIMES)}")
    print(f"Output panel:        {OUTPUT_PANEL_FILE}")
    print("=" * 120)

    # Realized variance from the SPX bars.
    print("Building RV block from the SPX minute CSV files...")
    rv_block = build_rv_block()
    print(f"RV block rows: {len(rv_block)}")

    # MFIV: session mean and 09:31 value.
    print("Loading MFIV...")
    mfiv_df = load_mfiv()
    mfiv_mean = build_mfiv_daily_mean(mfiv_df)
    mfiv_0931 = build_mfiv_0931_snapshot(mfiv_df)
    print(f"MFIV mean rows: {len(mfiv_mean)} | 09:31 rows: {len(mfiv_0931)}")

    # Gamma from both sources.
    print("Loading CBOE gamma...")
    g_cboe = load_gamma(GAMMA_CBOE_FILE, "h_oi_cboe", "h_vol_cboe",
                        "g_oi_raw_cboe", "g_vol_raw_cboe", "CBOE gamma intraday file")

    print("Loading independent gamma...")
    g_indep = load_gamma(GAMMA_INDEP_FILE, "h_oi", "h_vol",
                         "g_oi_raw", "g_vol_raw", "independent gamma intraday file")

    # The main source gets the plain column names, the other one a suffix (_indep or _cboe).
    if GAMMA_PRIMARY_SOURCE == "cboe":
        primary_mean = gamma_daily_mean(g_cboe, "h_oi_cboe", "h_vol_cboe",
                                        "g_oi_raw_cboe", "g_vol_raw_cboe", "")
        other_mean = gamma_daily_mean(g_indep, "h_oi", "h_vol",
                                      "g_oi_raw", "g_vol_raw", "_indep")
        primary_0931 = gamma_0931_snapshot(g_cboe, "h_oi_cboe", "h_vol_cboe", "")
        other_0931 = gamma_0931_snapshot(g_indep, "h_oi", "h_vol", "_indep")
    else:
        primary_mean = gamma_daily_mean(g_indep, "h_oi", "h_vol",
                                        "g_oi_raw", "g_vol_raw", "")
        other_mean = gamma_daily_mean(g_cboe, "h_oi_cboe", "h_vol_cboe",
                                      "g_oi_raw_cboe", "g_vol_raw_cboe", "_cboe")
        primary_0931 = gamma_0931_snapshot(g_indep, "h_oi", "h_vol", "")
        other_0931 = gamma_0931_snapshot(g_cboe, "h_oi_cboe", "h_vol_cboe", "_cboe")

    other_suffix = "_indep" if GAMMA_PRIMARY_SOURCE == "cboe" else "_cboe"

    print(f"Gamma primary rows: {len(primary_mean)} | other rows: {len(other_mean)}")

    # Merge everything into one row per day, with the calendar flags, in date order.
    metadata = build_metadata(rv_block["quote_date"])

    panel = rv_block.copy()

    for block in (mfiv_mean, primary_mean, other_mean, mfiv_0931, primary_0931, other_0931):
        panel = panel.merge(block, on="quote_date", how="outer")

    panel = panel.merge(metadata, on="quote_date", how="left")

    panel["_date_dt"] = pd.to_datetime(panel["quote_date"], errors="coerce")
    panel = panel.sort_values("_date_dt").drop(columns=["_date_dt"]).reset_index(drop=True)

    # Columns of the panel, in order.
    final_columns = [
        "quote_date",
        "RV_t", "RV_lag1", "RV_roll5", "RV_roll22",
        "SpotRV_open", "FwdRV_short", "FwdRV_full",
        "RV_t_alt_estimator",
        "MFIV_t", "MFIV_ann_t", "MFIV_session_t", "tau_open",
        "H_OI_t", "H_VOL_t", "G_OI_raw_t", "G_VOL_raw_t",
        f"H_OI_t{other_suffix}", f"H_VOL_t{other_suffix}",
        f"G_OI_raw_t{other_suffix}", f"G_VOL_raw_t{other_suffix}",
        "MFIV_0931", "MFIV_ann_0931", "H_OI_0931", "H_VOL_0931",
        f"H_OI_0931{other_suffix}", f"H_VOL_0931{other_suffix}",
        "is_early_close", "is_opex",
        "n_mfiv_ok_rows", "n_gamma_ok_rows", f"n_gamma_ok_rows{other_suffix}",
        "n_returns_full_session", "n_returns_open_window",
        "n_returns_fwd_short", "n_returns_fwd_full",
        "mfiv_0931_quote_time", "mfiv_0931_status", "mfiv_0931_seconds_from_0931",
        "gamma_0931_quote_time", "gamma_0931_status", "gamma_0931_seconds_from_0931",
    ]

    # validate_panel reads n_gamma_ok_rows_indep, so the column has to exist. Any other column
    # still missing is added empty.
    if other_suffix == "_indep" and "n_gamma_ok_rows_indep" not in panel.columns:
        panel["n_gamma_ok_rows_indep"] = np.nan

    for col in final_columns:
        if col not in panel.columns:
            panel[col] = np.nan

    panel = panel[final_columns].copy()

    # Checks, then the two files.
    validation = validate_panel(panel)

    panel.to_csv(OUTPUT_PANEL_FILE, index=False)
    validation.to_csv(OUTPUT_VALIDATION_FILE, index=False)

    # Summary on screen: the two RV estimators, the scale of the MFIV against RV_t, FwdRV_full
    # against RV_t, the early closes and the two gamma sources.
    rv = pd.to_numeric(panel["RV_t"], errors="coerce")
    rv_alt = pd.to_numeric(panel["RV_t_alt_estimator"], errors="coerce")

    print()
    print("=" * 120)
    print("COMPLETED DAILY REGRESSION PANEL")
    print("=" * 120)
    print(f"Rows in final panel:       {len(panel)}   (expected {EXPECTED_ROW_COUNT})")
    print()
    print("--- REALIZED VARIANCE ESTIMATOR: COMPARISON ---")
    print(f"main ({RV_ESTIMATOR}):  median {rv.median():.6e}  "
          f"annualized vol {np.sqrt(rv.median() * 252):.4f}")
    print(f"alternative:         median {rv_alt.median():.6e}  "
          f"annualized vol {np.sqrt(rv_alt.median() * 252):.4f}")
    print(f"ratio alt/main:      {rv_alt.median() / rv.median():.4f}")
    print("The return inside the bar misses the move between the close of one bar")
    print("and the open of the next, so it understates the variance. The standard in")
    print("the literature is the return between consecutive closes. If the ratio is")
    print("well above 1, the choice of estimator has to be made explicitly.")
    print()
    print("--- SCALE FACTOR BETWEEN MFIV_t AND RV_t ---")
    _m = pd.to_numeric(panel["MFIV_t"], errors="coerce")
    _ma = pd.to_numeric(panel["MFIV_ann_t"], errors="coerce")
    _r = pd.to_numeric(panel["RV_t"], errors="coerce")
    print(f"MFIV_t median       {_m.median():.4e}   RV_t median {_r.median():.4e}   "
          f"ratio {_r.median() / _m.median():.4f}")
    print(f"MFIV_ann_t median   {_ma.median():.4e}")
    _ms = pd.to_numeric(panel["MFIV_session_t"], errors="coerce")
    print(f"MFIV_session_t median {_ms.median():.4e}   ratio RV_t/MFIV_session_t "
          f"{(_r.median() / _ms.median()):.4f}")
    print("MFIV_session_t = MFIV_ann_t * tau at the open puts the implied variance")
    print("on the scale of one session: on this scale the Mincer-Zarnowitz benchmark")
    print("is (0,1) in both forms, with no adjustment.")
    print("MFIV_t is the session mean of the REMAINING variance, so its ratio")
    print("to RV_t carries a scale factor close to 2, and the benchmark for")
    print("an unbiased slope is NOT 1. MFIV_ann_t = mfiv/tau estimates sigma^2")
    print("directly and brings the benchmark back to 1.")
    print()
    print("--- FwdRV_full AGAINST RV_t ---")
    _rv = pd.to_numeric(panel["RV_t"], errors="coerce")
    _fw = pd.to_numeric(panel["FwdRV_full"], errors="coerce")
    print(f"days where they match: "
          f"{int(np.isclose(_rv, _fw, atol=1e-18, rtol=0).sum())} of {len(panel)}  "
          f"(expected: all)")
    print("With the consecutive-close estimator the two columns are identical")
    print("by construction: there is no 09:31 return, because the first bar")
    print("has no bar before it, so both windows start from the 09:32")
    print("return. Design B-full therefore has the SAME dependent variable")
    print("as Design A, and the two designs differ only in the regressor.")
    print("")
    print()
    print("--- WINDOWS ON THE EARLY CLOSES ---")
    ec = panel[panel["is_early_close"] == 1]
    print(ec[["quote_date", "n_returns_full_session", "RV_t", "MFIV_t",
              "n_mfiv_ok_rows", "n_gamma_ok_rows"]].to_string(index=False))
    print()
    print("--- THE TWO GAMMA SOURCES COMPARED ---")
    h1 = pd.to_numeric(panel["H_OI_t"], errors="coerce")
    h2 = pd.to_numeric(panel[f"H_OI_t{other_suffix}"], errors="coerce")
    print(f"H_OI_t main ({GAMMA_PRIMARY_SOURCE}): median {h1.median():.6f}")
    print(f"H_OI_t{other_suffix}: median {h2.median():.6f}")
    print(f"correlation between the two series: {h1.corr(h2):.6f}")
    print()
    print("Validation checks:")
    print(validation.to_string(index=False))
    print("=" * 120)


# Part 2: the same panel with the MFIV computed only on the strikes inside a log-moneyness band,
# |ln(K/F)| <= 0.05 or 0.02.
EXPECTED_BASELINE_ROWS = 250

# Base panel: the one written by part 1, read back from disk.
BASELINE_PANEL_FILE = OUTPUT_PANEL_FILE

# The two bands and their intraday MFIV files from step 03.
VARIANTS = [
    {
        "label": "logm_005",
        "cutoff": 0.05,
        "mfiv_folder": "03_mfiv",
        "mfiv_file": "03_mfiv_intraday_2025_all_logm_005.csv",
    },
    {
        "label": "logm_002",
        "cutoff": 0.02,
        "mfiv_folder": "03_mfiv",
        "mfiv_file": "03_mfiv_intraday_2025_all_logm_002.csv",
    },
]

# Output prefix; existing files are overwritten.
OUTPUT_FILE_PREFIX = "07_"
OVERWRITE_OUTPUTS = True

# Upper bound of the window, not a choice of the last minute: the mean takes every row up to here.
# On the early closes there are no rows after 13:00, so the fixed bound changes nothing.
SURFACE_END_TIME = REGULAR_CLOSE  # "16:00:00"
SURFACE_END_SECONDS = time_string_to_seconds(SURFACE_END_TIME)

# Columns taken from the variant. The derived ones (below) are recomputed from the variant's MFIV,
# so that no row mixes two truncation rules. tau_open stays the one of the base panel, because it
# is a property of the session.
MFIV_REPLACEMENT_COLUMNS = [
    "MFIV_t",
    "n_mfiv_ok_rows",
    "MFIV_0931",
    "mfiv_0931_quote_time",
    "mfiv_0931_status",
    "mfiv_0931_seconds_from_0931",
]

# Columns derived from the MFIV, recomputed rather than copied.
MFIV_DERIVED_COLUMNS = [
    "MFIV_ann_t",
    "MFIV_session_t",
    "MFIV_ann_0931",
]


def require_file_logm(path, label: str):
    """Stop with an error if the file is not there."""
    if not path.exists():
        raise FileNotFoundError(f"{label} not found:\n{path}")


def require_columns_logm(df: pd.DataFrame, columns: list[str], label: str):
    """Stop with an error if df lacks any of the columns, listing the ones it has."""
    missing = [col for col in columns if col not in df.columns]

    if missing:
        raise ValueError(
            f"{label} is missing required columns: {missing}\n"
            f"Available columns: {list(df.columns)}"
        )


def safe_write_csv(df: pd.DataFrame, path):
    """Write df to path. With OVERWRITE_OUTPUTS = False an existing file stops the run instead (the
    version in common.py always overwrites).
    """
    if path.exists():
        if OVERWRITE_OUTPUTS:
            path.unlink()
        else:
            raise FileExistsError(f"Output already exists: {path}")

    df.to_csv(path, index=False)


def check_unique_key(df: pd.DataFrame, columns: list[str], label: str):
    """Stop with an error, showing some examples, if the key columns repeat."""
    duplicated = df.duplicated(columns, keep=False)

    if duplicated.any():
        examples = (
            df.loc[duplicated, columns]
            .sort_values(columns)
            .head(100)
        )
        raise ValueError(
            f"{label} has duplicate keys {columns}.\n"
            f"First examples:\n{examples.to_string(index=False)}"
        )


def values_identical_as_strings(
    baseline: pd.Series,
    variant: pd.Series,
) -> pd.Series:
    """Row-by-row equality of two columns compared as text, with empty values equal to each other.
    """
    left = baseline.fillna("").astype(str)
    right = variant.fillna("").astype(str)
    return left == right


def add_validation_row(
    rows: list[dict],
    variant_label: str,
    check: str,
    expected,
    actual,
    passed: bool,
    details: str = "",
):
    """Add one check of a variant to the list."""
    rows.append({
        "variant": variant_label,
        "check": check,
        "expected": expected,
        "actual": actual,
        "passed": int(bool(passed)),
        "details": details,
    })


def load_intraday_mfiv(
    mfiv_file,
    variant_label: str,
    expected_cutoff: float,
) -> pd.DataFrame:
    """Read the intraday MFIV of a band variant and make sure it is the right file: one row per
    minute, the expected variant label and the expected cutoff on every row.
    """
    require_file_logm(mfiv_file, f"MFIV intraday variant {variant_label}")

    df = pd.read_csv(
        mfiv_file,
        dtype=str,
        keep_default_na=False,
    )

    required = [
        "quote_date",
        "quote_time",
        "mfiv",
        # tau is needed to recompute MFIV_ann: a file without it fails here instead of giving empty
        # columns.
        "tau",
        "mfiv_flag",
        "log_moneyness_cutoff_applied",
        "mfiv_variant",
    ]
    require_columns_logm(df, required, f"MFIV variant {variant_label}")

    # Types, and the time in seconds.
    df["quote_date"] = clean_date_series(df["quote_date"])
    df["quote_time"] = df["quote_time"].astype(str).str.strip()
    df["mfiv"] = pd.to_numeric(df["mfiv"], errors="coerce")
    df["tau"] = pd.to_numeric(df["tau"], errors="coerce")
    df["log_moneyness_cutoff_applied"] = pd.to_numeric(
        df["log_moneyness_cutoff_applied"],
        errors="coerce",
    )
    df = add_time_seconds(df)

    # One row per minute.
    check_unique_key(
        df,
        ["quote_date", "quote_time"],
        f"MFIV variant {variant_label}",
    )

    # The file must hold only this variant, with the expected cutoff on every row.
    labels = sorted(
        df["mfiv_variant"].astype(str).dropna().unique().tolist()
    )
    if labels != [variant_label]:
        raise ValueError(
            f"Variant label mismatch for {variant_label}: {labels}"
        )

    cutoff_values = df["log_moneyness_cutoff_applied"]
    cutoff_ok = (
        cutoff_values.notna().all()
        and np.allclose(
            cutoff_values.to_numpy(dtype=float),
            expected_cutoff,
            rtol=0.0,
            atol=1e-15,
        )
    )
    if not cutoff_ok:
        raise ValueError(
            f"Cutoff tracking mismatch for {variant_label}. "
            f"Expected {expected_cutoff}, observed "
            f"{cutoff_values.dropna().unique().tolist()}"
        )

    return df


def build_mfiv_daily_mean_logm(df: pd.DataFrame) -> pd.DataFrame:
    """Session means of a variant's MFIV by day, from 09:31 to 16:00, on the ok rows: MFIV_t, the
    number of rows, and MFIV_ann_t as the mean of mfiv / tau over the same rows.
    """
    # Rows from 09:31 to 16:00 with a finite MFIV, only the ok ones if USE_ONLY_OK_MFIV_ROWS.
    mask = (
        df["quote_date"].notna()
        & df["_time_seconds"].notna()
        & (df["_time_seconds"] >= SURFACE_START_SECONDS)
        & (df["_time_seconds"] <= SURFACE_END_SECONDS)
        & df["mfiv"].notna()
        & np.isfinite(df["mfiv"])
    )

    if USE_ONLY_OK_MFIV_ROWS:
        mask = mask & (df["mfiv_flag"] == "ok")

    clean = df[mask].copy()

    # mfiv / tau on each row; rows where it is not finite are dropped.
    clean["_mfiv_ann"] = np.where(
        clean["tau"] > 0, clean["mfiv"] / clean["tau"], np.nan
    )

    clean = clean[clean["_mfiv_ann"].notna() & np.isfinite(clean["_mfiv_ann"])]

    return (
        clean.groupby("quote_date", as_index=False)
        .agg(
            MFIV_t=("mfiv", "mean"),
            n_mfiv_ok_rows=("mfiv", "count"),
            # Mean of mfiv / tau over the same rows, as MFIV_ann_t in the base panel (not MFIV_t
            # over the mean tau: the mean of the ratios is not the ratio of the means).
            MFIV_ann_t=("_mfiv_ann", "mean"),
        )
    )


def build_mfiv_0931_snapshot_logm(df: pd.DataFrame) -> pd.DataFrame:
    """A variant's MFIV at 09:31, chosen as in build_mfiv_0931_snapshot, with MFIV_ann_0931 = mfiv
    / tau as in the base panel.
    """
    work = df.copy()
    # Distance of each minute from 09:31, in seconds.
    work["_distance_to_0931"] = (
        work["_time_seconds"] - SNAPSHOT_SECONDS
    ).abs()

    rows = []

    for quote_date, day in work.groupby("quote_date", sort=True):
        # Ok minutes with a finite MFIV.
        valid = day[
            day["mfiv"].notna()
            & np.isfinite(day["mfiv"])
            & (day["mfiv_flag"] == "ok")
            & day["_time_seconds"].notna()
        ].copy()

        # The 09:31 minute if it is there, otherwise the closest one within 2 minutes, otherwise an
        # empty row.
        exact = valid[valid["quote_time"] == SNAPSHOT_TIME].copy()

        if not exact.empty:
            selected = exact.iloc[0]
            status = "exact_0931_ok"
        else:
            nearby = valid[
                valid["_distance_to_0931"]
                <= SNAPSHOT_TOLERANCE_SECONDS
            ].copy()

            if not nearby.empty:
                nearby = nearby.sort_values("_distance_to_0931")
                selected = nearby.iloc[0]
                status = "nearest_ok_within_2min"
            else:
                rows.append({
                    "quote_date": quote_date,
                    "MFIV_0931": np.nan,
                    "MFIV_ann_0931": np.nan,
                    "mfiv_0931_quote_time": "",
                    "mfiv_0931_status": "missing_ok_within_2min",
                    "mfiv_0931_seconds_from_0931": np.nan,
                })
                continue

        _tau = float(selected["tau"]) if pd.notna(selected["tau"]) else np.nan

        rows.append({
            "quote_date": quote_date,
            "MFIV_0931": float(selected["mfiv"]),
            # Same transformation as in the base panel.
            "MFIV_ann_0931": (float(selected["mfiv"]) / _tau
                              if _tau and _tau > 0 else np.nan),
            "mfiv_0931_quote_time": selected["quote_time"],
            "mfiv_0931_status": status,
            "mfiv_0931_seconds_from_0931": int(
                selected["_time_seconds"] - SNAPSHOT_SECONDS
            ),
        })

    return pd.DataFrame(rows)


def build_daily_mfiv_block(
    intraday: pd.DataFrame,
    variant_label: str,
    cutoff: float,
) -> pd.DataFrame:
    """Daily MFIV block of a variant: the session means and the 09:31 value, one row per day, with
    the variant label and its cutoff.
    """
    daily_mean = build_mfiv_daily_mean_logm(intraday)
    snapshot = build_mfiv_0931_snapshot_logm(intraday)

    block = daily_mean.merge(
        snapshot,
        on="quote_date",
        how="outer",
        validate="one_to_one",
    )

    block["mfiv_variant"] = variant_label
    block["log_moneyness_cutoff_applied"] = cutoff
    block = block.sort_values("quote_date").reset_index(drop=True)

    check_unique_key(block, ["quote_date"], f"Daily MFIV block {variant_label}")
    return block


def build_variant_panel(
    baseline_panel: pd.DataFrame,
    daily_block: pd.DataFrame,
    variant_label: str,
) -> pd.DataFrame:
    """Base panel with the MFIV columns taken from the variant. The derived columns (MFIV_ann_t,
    MFIV_ann_0931, MFIV_session_t) are recomputed from the variant's MFIV, every other column is
    copied unchanged, and the column order of the base panel is kept.
    """
    # Column order of the base panel, restored at the end.
    baseline_columns = list(baseline_panel.columns)

    require_columns_logm(
        baseline_panel,
        ["quote_date"] + MFIV_REPLACEMENT_COLUMNS,
        "Baseline daily regression panel",
    )

    required_daily = ["quote_date"] + MFIV_REPLACEMENT_COLUMNS
    require_columns_logm(
        daily_block,
        required_daily,
        f"Daily MFIV block {variant_label}",
    )

    # The derived MFIV columns in the panel are replaced too, otherwise the same row would mix two
    # truncation rules.
    derived_present = [
        c for c in MFIV_DERIVED_COLUMNS
        if c in baseline_panel.columns
    ]

    # Base panel without the MFIV columns, and the variant's columns that take their place.
    untouched = baseline_panel.drop(
        columns=MFIV_REPLACEMENT_COLUMNS + derived_present
    ).copy()

    replacement = daily_block[required_daily].copy()

    if "MFIV_ann_t" in derived_present:
        replacement["MFIV_ann_t"] = daily_block["MFIV_ann_t"].to_numpy()

    if "MFIV_ann_0931" in derived_present:
        replacement["MFIV_ann_0931"] = daily_block["MFIV_ann_0931"].to_numpy()

    output = untouched.merge(
        replacement,
        on="quote_date",
        how="left",
        validate="one_to_one",
    )

    # MFIV_session_t = MFIV_ann_t * tau_open, with the tau_open of the base panel: it is the length
    # of the session in years and does not depend on the strikes in the integral.
    if "MFIV_session_t" in derived_present:
        if "tau_open" not in output.columns:
            raise ValueError(
                "MFIV_session_t has to be recomputed but tau_open is not in the panel."
            )

        tau_open = pd.to_numeric(output["tau_open"], errors="coerce")
        mfiv_ann = pd.to_numeric(output["MFIV_ann_t"], errors="coerce")

        output["MFIV_session_t"] = mfiv_ann * tau_open

    # Put back exactly the columns of the base panel, in the same order.
    missing_back = [c for c in baseline_columns if c not in output.columns]

    if missing_back:
        raise ValueError(
            f"Columns lost in the replacement: {missing_back}"
        )

    output = output[baseline_columns].copy()
    return output


def validate_variant_panel(
    baseline_panel: pd.DataFrame,
    variant_panel: pd.DataFrame,
    daily_block: pd.DataFrame,
    variant_label: str,
    cutoff: float,
) -> pd.DataFrame:
    """Checks on a variant panel: the same rows, dates and columns as the base panel, every column
    outside the MFIV block unchanged, derived columns that really changed, MFIV_session_t =
    MFIV_ann_t * tau_open, no negative or non-finite MFIV_t, the right cutoff, and some diagnostic
    counts.
    """
    rows = []

    # The same number of rows as the base panel, and 250.
    add_validation_row(
        rows,
        variant_label,
        "row_count_matches_baseline",
        len(baseline_panel),
        len(variant_panel),
        len(baseline_panel) == len(variant_panel),
    )

    add_validation_row(
        rows,
        variant_label,
        "row_count_matches_expected_250",
        EXPECTED_BASELINE_ROWS,
        len(variant_panel),
        len(variant_panel) == EXPECTED_BASELINE_ROWS,
    )

    # The same dates, and the same columns in the same order.
    baseline_dates = baseline_panel["quote_date"].astype(str).tolist()
    variant_dates = variant_panel["quote_date"].astype(str).tolist()
    add_validation_row(
        rows,
        variant_label,
        "quote_date_sequence_identical",
        "identical",
        "identical" if baseline_dates == variant_dates else "different",
        baseline_dates == variant_dates,
    )

    add_validation_row(
        rows,
        variant_label,
        "column_sequence_identical",
        "identical",
        (
            "identical"
            if list(baseline_panel.columns) == list(variant_panel.columns)
            else "different"
        ),
        list(baseline_panel.columns) == list(variant_panel.columns),
    )

    # Every column outside the MFIV block must match the base panel. The derived columns are left
    # out too, because the replacement recomputes them on purpose; the
    # <column>_differs_from_baseline check below makes sure they did change.
    non_mfiv_columns = [
        col for col in baseline_panel.columns
        if col not in MFIV_REPLACEMENT_COLUMNS + MFIV_DERIVED_COLUMNS
    ]

    mismatch_counts = {}
    for col in non_mfiv_columns:
        equal = values_identical_as_strings(
            baseline_panel[col],
            variant_panel[col],
        )
        mismatch_counts[col] = int((~equal).sum())

    non_mfiv_mismatches = sum(mismatch_counts.values())
    bad_columns = [
        f"{col}:{count}"
        for col, count in mismatch_counts.items()
        if count > 0
    ]
    add_validation_row(
        rows,
        variant_label,
        "all_columns_outside_mfiv_block_identical_to_baseline",
        0,
        non_mfiv_mismatches,
        non_mfiv_mismatches == 0,
        ";".join(bad_columns[:30]),
    )

    # Diagnostics: days without ok MFIV rows, days without a 09:31 value within 2 minutes, and days
    # where it comes from a nearby minute.
    n_ok_numeric = pd.to_numeric(
        variant_panel["n_mfiv_ok_rows"],
        errors="coerce",
    )
    zero_or_missing = variant_panel[
        n_ok_numeric.isna() | (n_ok_numeric == 0)
    ].copy()
    add_validation_row(
        rows,
        variant_label,
        "days_with_zero_or_missing_ok_rows",
        "diagnostic",
        len(zero_or_missing),
        True,
        ";".join(zero_or_missing["quote_date"].astype(str).tolist()[:30]),
    )

    missing_snapshot = variant_panel[
        variant_panel["mfiv_0931_status"].astype(str)
        == "missing_ok_within_2min"
    ].copy()
    add_validation_row(
        rows,
        variant_label,
        "days_missing_ok_MFIV_0931_within_2min",
        "diagnostic",
        len(missing_snapshot),
        True,
        ";".join(missing_snapshot["quote_date"].astype(str).tolist()[:30]),
    )

    fallback_snapshot = variant_panel[
        variant_panel["mfiv_0931_status"].astype(str)
        == "nearest_ok_within_2min"
    ].copy()
    add_validation_row(
        rows,
        variant_label,
        "days_using_MFIV_0931_fallback",
        "diagnostic",
        len(fallback_snapshot),
        True,
        ";".join(fallback_snapshot["quote_date"].astype(str).tolist()[:30]),
    )

    # The derived columns must come from the variant's MFIV: they must differ from the base panel,
    # and MFIV_session_t must equal MFIV_ann_t * tau_open.
    for col in MFIV_DERIVED_COLUMNS:
        if col not in variant_panel.columns:
            continue

        v = pd.to_numeric(variant_panel[col], errors="coerce")
        b = pd.to_numeric(baseline_panel[col], errors="coerce")

        n_identical = int((v.round(15) == b.round(15)).sum())

        add_validation_row(
            rows,
            variant_label,
            f"{col}_differs_from_baseline",
            "< 250",
            n_identical,
            n_identical < len(variant_panel),
            "Se la colonna derivata coincidesse riga per riga con la baseline, "
            "la sostituzione non avrebbe avuto luogo e il pannello "
            "mescolerebbe due regole di troncamento.",
        )

    if ("MFIV_session_t" in variant_panel.columns
            and "MFIV_ann_t" in variant_panel.columns
            and "tau_open" in variant_panel.columns):

        lhs = pd.to_numeric(variant_panel["MFIV_session_t"], errors="coerce")
        rhs = (pd.to_numeric(variant_panel["MFIV_ann_t"], errors="coerce")
               * pd.to_numeric(variant_panel["tau_open"], errors="coerce"))

        gap = (lhs - rhs).abs()
        n_bad = int((gap > 1e-18).sum())

        add_validation_row(
            rows,
            variant_label,
            "MFIV_session_equals_ann_times_tau_open",
            0,
            n_bad,
            n_bad == 0,
            f"Scarto massimo {float(gap.max()):.3e}." if len(gap) else "",
        )

    # No negative or non-finite MFIV_t.
    mfiv_t = pd.to_numeric(variant_panel["MFIV_t"], errors="coerce")
    invalid_mfiv_t = variant_panel[
        mfiv_t.notna() & (~np.isfinite(mfiv_t) | (mfiv_t < 0))
    ]
    add_validation_row(
        rows,
        variant_label,
        "no_nonfinite_or_negative_daily_MFIV_t",
        0,
        len(invalid_mfiv_t),
        len(invalid_mfiv_t) == 0,
        ";".join(invalid_mfiv_t["quote_date"].astype(str).tolist()[:30]),
    )

    # The daily block carries the right cutoff.
    daily_cutoffs = pd.to_numeric(
        daily_block["log_moneyness_cutoff_applied"],
        errors="coerce",
    )
    cutoff_ok = (
        daily_cutoffs.notna().all()
        and np.allclose(
            daily_cutoffs.to_numpy(dtype=float),
            cutoff,
            rtol=0.0,
            atol=1e-15,
        )
    )
    add_validation_row(
        rows,
        variant_label,
        "daily_block_cutoff_tracking_correct",
        cutoff,
        daily_cutoffs.dropna().unique().tolist(),
        cutoff_ok,
    )

    return pd.DataFrame(rows)


def build_daily_comparison(
    baseline_panel: pd.DataFrame,
    variant_panel: pd.DataFrame,
    variant_label: str,
    cutoff: float,
) -> pd.DataFrame:
    """Day-by-day comparison of a variant with the base panel: MFIV_t, the number of ok rows and
    the 09:31 value, with the differences.
    """
    out = pd.DataFrame({
        "quote_date": baseline_panel["quote_date"].astype(str),
        "variant": variant_label,
        "log_moneyness_cutoff": cutoff,
        "MFIV_t_baseline": pd.to_numeric(
            baseline_panel["MFIV_t"],
            errors="coerce",
        ),
        "MFIV_t_variant": pd.to_numeric(
            variant_panel["MFIV_t"],
            errors="coerce",
        ),
        "n_mfiv_ok_rows_baseline": pd.to_numeric(
            baseline_panel["n_mfiv_ok_rows"],
            errors="coerce",
        ),
        "n_mfiv_ok_rows_variant": pd.to_numeric(
            variant_panel["n_mfiv_ok_rows"],
            errors="coerce",
        ),
        "MFIV_0931_baseline": pd.to_numeric(
            baseline_panel["MFIV_0931"],
            errors="coerce",
        ),
        "MFIV_0931_variant": pd.to_numeric(
            variant_panel["MFIV_0931"],
            errors="coerce",
        ),
        "mfiv_0931_status_baseline": (
            baseline_panel["mfiv_0931_status"].astype(str)
        ),
        "mfiv_0931_status_variant": (
            variant_panel["mfiv_0931_status"].astype(str)
        ),
    })

    # Differences: signed, absolute and in percent of the base value (where it is not zero), and
    # the change in the number of ok rows.
    out["MFIV_t_signed_diff"] = (
        out["MFIV_t_variant"] - out["MFIV_t_baseline"]
    )
    out["MFIV_t_abs_diff"] = out["MFIV_t_signed_diff"].abs()
    out["MFIV_t_pct_diff"] = np.nan
    nonzero = out["MFIV_t_baseline"].abs() > 0
    out.loc[nonzero, "MFIV_t_pct_diff"] = (
        out.loc[nonzero, "MFIV_t_abs_diff"]
        / out.loc[nonzero, "MFIV_t_baseline"].abs()
        * 100.0
    )
    out["n_ok_rows_change"] = (
        out["n_mfiv_ok_rows_variant"]
        - out["n_mfiv_ok_rows_baseline"]
    )

    return out


def daily_panel_logm():
    """Part 2: for each band, build the daily panel from the base panel written by part 1, check
    it, and write the panel, the MFIV block, the checks and the comparison. Stops at the end if a
    structural check failed.
    """
    require_file_logm(BASELINE_PANEL_FILE, "Final validated baseline daily panel")

    # Base panel of part 1, read as text, so the columns copied unchanged keep exactly the same
    # text.
    baseline_panel = pd.read_csv(
        BASELINE_PANEL_FILE,
        dtype=str,
        keep_default_na=False,
    )
    baseline_panel["quote_date"] = clean_date_series(
        baseline_panel["quote_date"]
    )
    check_unique_key(
        baseline_panel,
        ["quote_date"],
        "Final validated baseline daily panel",
    )
    require_columns_logm(
        baseline_panel,
        ["quote_date"] + MFIV_REPLACEMENT_COLUMNS,
        "Final validated baseline daily panel",
    )

    print("=" * 130)
    print("BUILD DAILY REGRESSION PANELS - MFIV LOG-MONEYNESS ROBUSTNESS")
    print("=" * 130)
    print(f"DATA_DIR:                  {DATA_DIR}")
    print(f"Baseline panel:            {BASELINE_PANEL_FILE}")
    print(f"Baseline rows:             {len(baseline_panel)}")
    print(f"Output folder:             {OUTPUT_DIR}")
    print(f"Daily mean window:         {SURFACE_START_TIME} to {SURFACE_END_TIME}")
    print(f"Use only MFIV flag ok:     {USE_ONLY_OK_MFIV_ROWS}")
    print(f"09:31 fallback tolerance:  +/- {SNAPSHOT_TOLERANCE_MINUTES} minutes")
    print("Non-MFIV panel columns:    copied unchanged from validated baseline")
    print("=" * 130)

    # Results of every variant, and whether a structural check failed.
    all_validations = []
    all_comparisons = []
    structural_failure = False

    # For each band: read its intraday MFIV, build the daily block and the panel, check it and
    # compare it with the base panel.
    for variant in VARIANTS:
        label = variant["label"]
        cutoff = float(variant["cutoff"])
        mfiv_file = (
            DATA_DIR
            / variant["mfiv_folder"]
            / variant["mfiv_file"]
        )

        print()
        print("=" * 130)
        print(f"BUILDING DAILY PANEL: {label}")
        print("=" * 130)
        print(f"MFIV intraday input: {mfiv_file}")
        print(f"Cutoff:              |ln(K/F)| <= {cutoff}")

        intraday = load_intraday_mfiv(
            mfiv_file=mfiv_file,
            variant_label=label,
            expected_cutoff=cutoff,
        )

        daily_block = build_daily_mfiv_block(
            intraday=intraday,
            variant_label=label,
            cutoff=cutoff,
        )

        variant_panel = build_variant_panel(
            baseline_panel=baseline_panel,
            daily_block=daily_block,
            variant_label=label,
        )

        validation = validate_variant_panel(
            baseline_panel=baseline_panel,
            variant_panel=variant_panel,
            daily_block=daily_block,
            variant_label=label,
            cutoff=cutoff,
        )

        comparison = build_daily_comparison(
            baseline_panel=baseline_panel,
            variant_panel=variant_panel,
            variant_label=label,
            cutoff=cutoff,
        )

        # Output files of the variant.
        panel_output = (
            OUTPUT_DIR
            / f"{OUTPUT_FILE_PREFIX}daily_regression_panel_{YEAR}_{label}.csv"
        )
        daily_block_output = (
            OUTPUT_DIR
            / f"{OUTPUT_FILE_PREFIX}daily_mfiv_block_{YEAR}_{label}.csv"
        )
        validation_output = (
            OUTPUT_DIR
            / f"{OUTPUT_FILE_PREFIX}daily_regression_panel_{YEAR}_{label}_validation.csv"
        )
        comparison_output = (
            OUTPUT_DIR
            / f"{OUTPUT_FILE_PREFIX}daily_mfiv_comparison_vs_baseline_{YEAR}_{label}.csv"
        )

        safe_write_csv(variant_panel, panel_output)
        safe_write_csv(daily_block, daily_block_output)
        safe_write_csv(validation, validation_output)
        safe_write_csv(comparison, comparison_output)

        all_validations.append(validation)
        all_comparisons.append(comparison)

        # Every check except the diagnostic ones must pass.
        hard_checks = validation[
            validation["expected"].astype(str) != "diagnostic"
        ]
        passed = bool((hard_checks["passed"] == 1).all())
        structural_failure = structural_failure or (not passed)

        # Counts for the summary on screen.
        n_zero = int(
            pd.to_numeric(
                variant_panel["n_mfiv_ok_rows"],
                errors="coerce",
            ).isna().sum()
        )
        n_missing_0931 = int(
            (
                variant_panel["mfiv_0931_status"].astype(str)
                == "missing_ok_within_2min"
            ).sum()
        )

        print(f"Intraday rows loaded:       {len(intraday):,}")
        print(f"Daily MFIV block rows:      {len(daily_block):,}")
        print(f"Daily panel rows:           {len(variant_panel):,}")
        print(f"Days with missing daily MFIV mean: {n_zero}")
        print(f"Days missing MFIV_0931:     {n_missing_0931}")
        print(f"Structural validation pass: {int(passed)}")
        print(f"Panel output:               {panel_output}")
        print(f"Daily block output:         {daily_block_output}")
        print(f"Comparison output:          {comparison_output}")
        print(f"Validation output:          {validation_output}")
        print()
        print(validation.to_string(index=False))
        print("=" * 130)

    # Checks and comparisons of both variants, one file each.
    combined_validation = pd.concat(all_validations, ignore_index=True)
    combined_comparison = pd.concat(all_comparisons, ignore_index=True)

    safe_write_csv(
        combined_validation,
        OUTPUT_DIR / f"{OUTPUT_FILE_PREFIX}daily_logm_robustness_validation_all_variants.csv",
    )
    safe_write_csv(
        combined_comparison,
        OUTPUT_DIR / f"{OUTPUT_FILE_PREFIX}daily_mfiv_comparison_vs_baseline_all_variants.csv",
    )

    print()
    print("=" * 130)
    print("ALL DAILY LOG-MONEYNESS ROBUSTNESS PANELS COMPLETED")
    print("=" * 130)
    print(combined_validation.to_string(index=False))
    print(f"Output folder: {OUTPUT_DIR}")
    print("=" * 130)

    if structural_failure:
        raise SystemExit(
            "Part 2: at least one structural check of the "
            "log-moneyness panels failed (see the checks above)."
        )


def main():
    """Part 1, then part 2."""
    daily_regression_panel()
    daily_panel_logm()


if __name__ == "__main__":
    main()
