"""Step 11: diagnostics of the MFIV strip (Chapter 3 and Appendix B.1).

Part 1: strikes integrated at each grid point and in each tercile, baseline against |k| <= 0.05.
Part 2: Table 3.1, the validity rule at 15:55, tau, Appendix B.1, the log-moneyness bands, the
intraday panel and the "zero ask" counterfactual, compared with the thesis.

Input:  CBOE/Data/03_mfiv/, 07_daily_panel/, 08_intraday_panel/, 09_appendix_a_checks/,
        02_black76_iv_greeks/ (only the days with zero-ask OTM quotes)
Output: CBOE/Data/11_mfiv_diagnostics/
"""

import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

from common import (DATA_DIR, EARLY_CLOSE_DATES, YEAR, output_dir, path, require,
                    safe_write_csv, to_numeric_series)

OUTPUT_DIR = output_dir("11_mfiv_diagnostics")


# Part 1: how many strikes the MFIV integrates, grid point by grid point.
#
# Near expiry the truncation at zero bids leaves few strikes in the strip. For each grid point and
# tercile this counts how many strikes the baseline integrates against the |k| <= 0.05 variant, to
# see whether the drop affects the whole closing tercile or only the last minutes.
BASELINE_FILE = DATA_DIR / "03_mfiv" / "03_mfiv_intraday_2025_all.csv"
VARIANT_FILE = DATA_DIR / "03_mfiv" / "03_mfiv_intraday_2025_all_logm_005.csv"

OUTPUT_STEM = "11_mfiv_strike_count_by_time"

# Terciles of the day on the 10-minute grid, from 09:40 to 15:50.
TERCILE_BOUNDS = [
    ("apertura", "09:40", "11:30"),
    ("meta_giornata", "11:40", "13:40"),
    ("chiusura", "13:50", "15:50"),
]

# Only the points of the 10-minute grid enter the intraday regressions.
GRID_START = "09:40"
GRID_END = "15:50"
GRID_STEP_MINUTES = 10


def hhmm(series: pd.Series) -> pd.Series:
    """HH:MM from a column of times."""
    return series.astype(str).str.strip().str[:5]


def load(path: Path, label: str) -> pd.DataFrame:
    """One MFIV file of step 03, with dates as YYYY-MM-DD, times as HH:MM, the strike counts, tau
    and mfiv as numbers, and only the days of the year. label names the file in the error if it is
    missing.
    """
    if not path.exists():
        raise FileNotFoundError(f"{label} not found:\n{path}")

    df = pd.read_csv(path, dtype=str, keep_default_na=False)

    df["quote_date"] = pd.to_datetime(
        df["quote_date"].astype(str).str[:10], errors="coerce"
    ).dt.strftime("%Y-%m-%d")

    df["_hhmm"] = hhmm(df["quote_time"])

    for col in ("n_otm_strikes", "n_otm_put_strikes", "n_otm_call_strikes",
                "tau", "mfiv"):
        if col in df.columns:
            df[col] = to_numeric_series(df[col])

    df = df[df["quote_date"].astype(str).str.startswith(str(YEAR))].copy()

    return df


def grid_times() -> list[str]:
    """The grid times as HH:MM, from GRID_START to GRID_END every GRID_STEP_MINUTES minutes."""
    start = pd.Timestamp(f"2000-01-01 {GRID_START}:00")
    end = pd.Timestamp(f"2000-01-01 {GRID_END}:00")

    out = []
    cur = start

    while cur <= end:
        out.append(cur.strftime("%H:%M"))
        cur += pd.Timedelta(minutes=GRID_STEP_MINUTES)

    return out


def tercile_of(hhmm_value: str) -> str:
    """The tercile of an HH:MM time, or fuori_griglia outside the grid."""
    for name, lo, hi in TERCILE_BOUNDS:
        if lo <= hhmm_value <= hi:
            return name

    return "fuori_griglia"


def strike_count_by_time():
    """Part 1: on the ok rows at the grid times, the strikes in the strip of the baseline and of
    the |k| <= 0.05 variant, by grid time and by tercile, and where the median falls in the closing
    tercile. Writes two tables and prints them with a short guide to reading them.
    """
    print("=" * 140)
    print("PART 1: STRIKES IN THE MFIV, GRID POINT BY GRID POINT")
    print("=" * 140)

    baseline = load(BASELINE_FILE, "Baseline MFIV")
    variant = load(VARIANT_FILE, "Variante logm_005")

    print(f"Baseline: {len(baseline):,} rows, "
          f"{baseline['quote_date'].nunique()} days")
    print(f"Variant:  {len(variant):,} rows")

    gt = grid_times()

    print(f"Grid points used: {len(gt)} from {gt[0]} to {gt[-1]}")

    # Only the ok rows, and only the grid times.
    b_ok = baseline[baseline["mfiv_flag"] == "ok"].copy()
    v_ok = variant[variant["mfiv_flag"] == "ok"].copy()

    b_grid = b_ok[b_ok["_hhmm"].isin(gt)].copy()
    v_grid = v_ok[v_ok["_hhmm"].isin(gt)].copy()

    print()
    print(f"ok rows on the grid, baseline: {len(b_grid):,}")
    print(f"ok rows on the grid, variant:  {len(v_grid):,}")

    # Profile by grid time: quantiles of the strike count, baseline against the variant.
    print()
    print("=" * 140)
    print("PROFILE BY GRID POINT")
    print("=" * 140)

    rows = []

    for tt in gt:
        b = b_grid[b_grid["_hhmm"] == tt]
        v = v_grid[v_grid["_hhmm"] == tt]

        bs = b["n_otm_strikes"].dropna()
        vs = v["n_otm_strikes"].dropna()

        rows.append({
            "grid_time": tt,
            "tercile": tercile_of(tt),
            "n_days_baseline_ok": int(len(b)),
            "n_days_variant_ok": int(len(v)),
            "strikes_baseline_p10": float(bs.quantile(0.10)) if len(bs) else np.nan,
            "strikes_baseline_median": float(bs.median()) if len(bs) else np.nan,
            "strikes_baseline_p90": float(bs.quantile(0.90)) if len(bs) else np.nan,
            "strikes_baseline_min": float(bs.min()) if len(bs) else np.nan,
            "strikes_variant_median": float(vs.median()) if len(vs) else np.nan,
            "ratio_baseline_over_variant": (float(bs.median() / vs.median())
                                            if len(bs) and len(vs)
                                            and vs.median() > 0 else np.nan),
            "tau_median": float(b["tau"].median()) if len(b) else np.nan,
        })

    profile = pd.DataFrame(rows)
    safe_write_csv(profile, OUTPUT_DIR / f"{OUTPUT_STEM}_by_grid_point.csv")

    print(profile[["grid_time", "tercile", "n_days_baseline_ok",
                   "strikes_baseline_min", "strikes_baseline_p10",
                   "strikes_baseline_median", "strikes_baseline_p90",
                   "strikes_variant_median",
                   "ratio_baseline_over_variant"]].to_string(index=False))

    # Summary by tercile.
    print()
    print("=" * 140)
    print("SUMMARY BY TERCILE")
    print("=" * 140)

    b_grid["tercile"] = b_grid["_hhmm"].apply(tercile_of)
    v_grid["tercile"] = v_grid["_hhmm"].apply(tercile_of)

    terc_rows = []

    for name, lo, hi in TERCILE_BOUNDS:
        b = b_grid[b_grid["tercile"] == name]
        v = v_grid[v_grid["tercile"] == name]

        bs = b["n_otm_strikes"].dropna()

        terc_rows.append({
            "tercile": name,
            "intervallo": f"{lo}-{hi}",
            "n_righe": int(len(b)),
            "strikes_min": float(bs.min()) if len(bs) else np.nan,
            "strikes_p10": float(bs.quantile(0.10)) if len(bs) else np.nan,
            "strikes_median": float(bs.median()) if len(bs) else np.nan,
            "strikes_p90": float(bs.quantile(0.90)) if len(bs) else np.nan,
            "pct_righe_sotto_20_strike": float((bs < 20).mean() * 100) if len(bs) else np.nan,
            "pct_righe_sotto_50_strike": float((bs < 50).mean() * 100) if len(bs) else np.nan,
            "strikes_variant_median": float(v["n_otm_strikes"].median()) if len(v) else np.nan,
        })

    terciles = pd.DataFrame(terc_rows)
    safe_write_csv(terciles, OUTPUT_DIR / f"{OUTPUT_STEM}_by_tercile.csv")

    print(terciles.to_string(index=False))

    # Where the drop is: the closing tercile point by point, and the first time the median falls
    # below half of its value at the first point.
    print()
    print("=" * 140)
    print("WHERE THE DROP IS")
    print("=" * 140)

    close_tercile = profile[profile["tercile"] == "chiusura"].copy()

    print("Closing tercile, point by point:")
    print(close_tercile[["grid_time", "strikes_baseline_median",
                         "strikes_baseline_p10", "strikes_variant_median",
                         "ratio_baseline_over_variant"]].to_string(index=False))

    med = close_tercile["strikes_baseline_median"]

    if len(med) and med.notna().any():
        first = float(med.iloc[0])
        last = float(med.iloc[-1])

        print()
        print(f"  first point of the tercile ({close_tercile['grid_time'].iloc[0]}): "
              f"median {first:.0f} strikes")
        print(f"  last point ({close_tercile['grid_time'].iloc[-1]}): "
              f"median {last:.0f} strikes")

        half = close_tercile[close_tercile["strikes_baseline_median"] < first / 2]

        if not half.empty:
            print(f"  the median falls below HALF of the first point from "
                  f"{half['grid_time'].iloc[0]} on")
        else:
            print("  the median NEVER falls below half of the first point")

    # How to read the tables.
    print()
    print("=" * 140)
    print("HOW TO READ IT")
    print("=" * 140)
    print("The closing tercile runs from 13:50 to 15:50 and is the one where HI3")
    print("has the highest incremental R-squared, 0.1158 against 0.00025")
    print("at the open.")
    print()
    print("IF the strike count stays high for almost all of the tercile and")
    print("drops only at the last two or three points, the incremental R-squared")
    print("rests mostly on adequate surfaces and the problem is limited")
    print("to a few points out of thirteen.")
    print()
    print("IF instead the count falls steadily from the start of the tercile, the")
    print("surface behind the strongest result of the thesis is systematically")
    print("poorer than the one used elsewhere, and HI3 should be checked again with")
    print("the MFIV built with the moneyness rule.")
    print()
    print("The column ratio_baseline_over_variant says how much of the surface")
    print("available within five per cent the bid rule keeps.")

    print()
    print(f"Output: {OUTPUT_STEM}_by_grid_point.csv, {OUTPUT_STEM}_by_tercile.csv")
    print("=" * 140)


# Part 2: diagnostics of the strip, Table 3.1, Appendix B.1.
#
# Figures across sessions on the outputs of 03_MFIV.py, compared with the values in the thesis: OK
# if the value rounded to the printed precision matches. A DIVERSO does not stop the script; only
# problems with the integrity of the data do.
#
# Table 3.1: 247 regular sessions, nearest-rank percentiles. The within-session median of the
# number of strikes counts the minutes without a strip as empty strips (the value without them is
# written next to it); the listed OTM strikes include those with a zero bid.
#
# The "zero ask" counterfactual: on the minutes with zero-ask OTM quotes the walk of 03_MFIV.py is
# run again, first unchanged (to check that it reproduces step 03) and then treating zero asks as a
# stopping condition, like the Cboe rule described in the thesis.
#
# Input files.
MFIV_INTRADAY = ("03_mfiv", "03_mfiv_intraday_2025_all.csv")
MFIV_DIAGNOSTICS = ("03_mfiv", "03_mfiv_diagnostics_2025_all.csv")
MFIV_TRUNCATION = ("03_mfiv", "03_mfiv_daily_truncation_2025_appendix_D.csv")
LOGM_INTRADAY = {
    "0.05": ("03_mfiv", "03_mfiv_intraday_2025_all_logm_005.csv"),
    "0.02": ("03_mfiv", "03_mfiv_intraday_2025_all_logm_002.csv"),
}
DAILY_PANEL = ("07_daily_panel", "07_daily_regression_panel_2025.csv")
INTRADAY_PANEL = ("08_intraday_panel", "08_merged_intraday_panel_2025_primary_247.csv")
ZERO_ASK_LIST = ("09_appendix_a_checks", "09_zero_ask_quotes_2025.csv")
BLACK76_FOLDER = "02_black76_iv_greeks"
BLACK76_PATTERN = "02_0DTE_{y}_{m}_{d}_black76_365.csv"

# Output files.
OUT_TABLE_3_1 = "11_table_3_1_2025.csv"
OUT_TEXT_NUMBERS = "11_text_numbers_2025.csv"
OUT_TAU_BY_DAY = "11_tau_ratio_by_day_2025.csv"
OUT_REPRO = "11_zero_ask_walk_reproduction_check_2025.csv"
OUT_COUNTERFACTUAL = "11_zero_ask_counterfactual_2025.csv"
OUT_THESIS = "11_thesis_check.csv"

# Constants of 03_MFIV.py, copied rather than imported so that this script stands on its own.
YEAR_BASIS = 365
MINUTES_PER_YEAR = YEAR_BASIS * 24 * 60  # 525600
NEAR_EXPIRY_MINUTES = 5
NEAR_EXPIRY_TAU = NEAR_EXPIRY_MINUTES * 60 / (YEAR_BASIS * 24.0 * 60.0 * 60.0)
MIN_OTM_EACH_SIDE = 5
COVERAGE_K_SD = 2.0
ATM_IV_CEILING = 5.0

# Early closes, and the sessions expected.
EARLY_CLOSES = set(EARLY_CLOSE_DATES)
REGULAR_SESSIONS_EXPECTED = 247
ALL_SESSIONS_EXPECTED = 250

# Time of the validity check, start of the surface, expiry minute of regular and early-close
# sessions, and the percentiles of Table 3.1.
CHECK_TIME = "15:55:00"
SURFACE_START_TIME = "09:31:00"
REGULAR_EXPIRY_MINUTE = 16 * 60
EARLY_EXPIRY_MINUTE = 13 * 60
PERCENTILES = (50, 5, 95)

# Intraday panel: closing tercile and horizons (Table 5.5).
CLOSING_TERCILE = ("13:50:00", "15:50:00")
HORIZONS = [5, 15, 30, 60]

# Columns of the step 02 per-contract files read for the walk (only on the days concerned).
BLACK76_COLUMNS = [
    "quote_date", "quote_time", "strike", "option_type", "bid", "ask",
    "black76_bid", "black76_mid", "black76_F_365", "black76_T_365", "black76_r",
    "black76_implied_volatility_365", "black76_solver_success_365",
    "black76_iv_at_bound_365", "black76_near_expiry_flag_365",
]

# Possible column names in the zero-ask list (09_Appendix_A_checks.py).
ZERO_ASK_COLUMN_CANDIDATES = {
    "date": ["quote_date", "date"],
    "time": ["quote_time", "time"],
    "strike": ["strike"],
    "type": ["option_type", "type", "cp", "call_put"],
    "bid": ["bid"],
    "ask": ["ask"],
    "otm": ["is_otm", "otm", "otm_flag", "black76_is_otm_365", "OTM"],
    "F": ["F", "forward", "black76_F_365", "F_365"],
}

# Relative tolerance when the rebuilt MFIV is compared with step 03.
REL_TOL_MFIV = 1e-10


class IntegrityError(RuntimeError):
    """Raised when the input data fail an integrity check."""
    pass


def integrity(cond: bool, message: str):
    """Stop with IntegrityError(message) if cond is false."""
    if not cond:
        raise IntegrityError(message)


# Statistical helpers.
def nearest_rank(values, p: float) -> float:
    """Nearest-rank percentile: the value of rank ceil(p/100 * N) among the finite values."""
    x = np.sort(np.asarray(values, dtype=float))
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan
    k = max(1, math.ceil(p / 100.0 * len(x)))
    return float(x[k - 1])


def time_to_minute(s: str) -> int:
    """Minutes after midnight of an HH:MM or HH:MM:SS time."""
    h, m, *_ = str(s).split(":")
    return int(h) * 60 + int(m)


def minute_to_hhmm(m: float) -> str:
    """Minutes after midnight as HH:MM."""
    m = int(round(m))
    return f"{m // 60:02d}:{m % 60:02d}"


# MFIV functions, copied from 03_MFIV.py with the same logic.
def compute_delta_k(strikes: np.ndarray) -> np.ndarray:
    """Strike spacing in the MFIV sum: half the distance between the two neighbours, and the
    distance to the only neighbour at the two ends.
    """
    n = len(strikes)
    delta_k = np.full(n, np.nan, dtype=float)
    if n < 2:
        return delta_k
    delta_k[0] = strikes[1] - strikes[0]
    delta_k[-1] = strikes[-1] - strikes[-2]
    if n > 2:
        delta_k[1:-1] = (strikes[2:] - strikes[:-2]) / 2.0
    return delta_k


def truncate_side(strip: pd.DataFrame, side: str) -> pd.DataFrame:
    """The walk of step 03 (cboe_truncate_side) with an explicit _zero column.

    From the strike closest to F outwards: a strike with _zero true is left out, and two _zero in a
    row stop the walk. In step 03 _zero means a bid that is not finite or is <= 0; in the Cboe
    variant it also holds for the zero-ask strikes added to the walk.
    """
    if strip.empty:
        return strip.iloc[0:0]
    ordered = strip.sort_values("_strike", ascending=(side == "C")).reset_index(drop=True)
    zero = ordered["_zero"].to_numpy(dtype=bool)
    keep = []
    consecutive_zeros = 0
    for i in range(len(ordered)):
        if zero[i]:
            consecutive_zeros += 1
            if consecutive_zeros >= 2:
                break
        else:
            consecutive_zeros = 0
            keep.append(i)
    return ordered.loc[keep].sort_values("_strike").reset_index(drop=True)


def atm_sigma(valid: pd.DataFrame, F: float) -> float:
    """ATM volatility: the mean IV of the four strikes closest to F, among those with an IV between
    0 and ATM_IV_CEILING.
    """
    a = valid[valid["_iv"].notna() & (valid["_iv"] > 0) & (valid["_iv"] < ATM_IV_CEILING)]
    if a.empty:
        return np.nan
    a = a.assign(_dist=(a["_strike"] - F).abs())
    return float(a.nsmallest(4, "_dist")["_iv"].mean())


def safe_median(series: pd.Series):
    """Median of the finite values, or NaN."""
    values = pd.to_numeric(series, errors="coerce")
    values = values[np.isfinite(values)]
    if values.empty:
        return np.nan
    return float(values.median())


def compute_strip_mfiv(strip: pd.DataFrame, r: float, tau: float):
    """MFIV of a strip: 2 e^(r tau) times the sum of price / K^2 x delta K, with one price per
    strike (the median) and only positive prices. NaN with fewer than two strikes or if the result
    is not a finite non-negative number.
    """
    if strip.empty:
        return np.nan
    clean = strip[["_strike", "_mid"]].copy()
    clean = clean[np.isfinite(clean["_strike"]) & np.isfinite(clean["_mid"])
                  & (clean["_strike"] > 0) & (clean["_mid"] > 0)]
    clean = (clean.groupby("_strike", as_index=False).agg({"_mid": "median"})
             .sort_values("_strike").reset_index(drop=True))
    if len(clean) < 2:
        return np.nan
    strikes = clean["_strike"].to_numpy(dtype=float)
    prices = clean["_mid"].to_numpy(dtype=float)
    delta_k = compute_delta_k(strikes)
    ok = np.isfinite(delta_k) & (delta_k > 0)
    if not np.any(ok):
        return np.nan
    mfiv = 2.0 * np.exp(r * tau) * np.sum(prices[ok] / strikes[ok] ** 2 * delta_k[ok])
    if not np.isfinite(mfiv) or mfiv < 0:
        return np.nan
    return float(mfiv)


def prepare_black76_day(df: pd.DataFrame) -> pd.DataFrame:
    """The columns of a step 02 file that the walk needs, renamed and as numbers."""
    out = pd.DataFrame({
        "quote_date": df["quote_date"].astype(str).str.strip(),
        "quote_time": df["quote_time"].astype(str).str.strip(),
        "_strike": pd.to_numeric(df["strike"], errors="coerce"),
        "_option_type": df["option_type"].astype(str).str.strip().str.upper().str[0],
        "_mid": pd.to_numeric(df["black76_mid"], errors="coerce"),
        "_bid": pd.to_numeric(df["black76_bid"], errors="coerce"),
        "_raw_bid": pd.to_numeric(df["bid"], errors="coerce"),
        "_raw_ask": pd.to_numeric(df["ask"], errors="coerce"),
        "_F": pd.to_numeric(df["black76_F_365"], errors="coerce"),
        "_tau": pd.to_numeric(df["black76_T_365"], errors="coerce"),
        "_r": pd.to_numeric(df["black76_r"], errors="coerce"),
        "_iv": pd.to_numeric(df["black76_implied_volatility_365"], errors="coerce"),
        "_solver_success": pd.to_numeric(df["black76_solver_success_365"], errors="coerce").fillna(0).astype(int),
        "_iv_at_bound": pd.to_numeric(df["black76_iv_at_bound_365"], errors="coerce").fillna(0).astype(int),
        "_near_expiry": pd.to_numeric(df["black76_near_expiry_flag_365"], errors="coerce").fillna(0).astype(int),
    })
    return out


def strip_for_minute(group: pd.DataFrame, extra_zero: dict) -> dict:
    """Rebuild the strip of step 03 for one minute.

    extra_zero: {"P": set of strikes, "C": set of strikes} treated as a stopping condition (the
    Cboe variant); an empty dict gives the rule of step 03. Returns F, tau, the strikes on each
    side and in all, the MFIV, the flag, and how many zero-ask strikes were already among the valid
    quotes.
    """
    F = safe_median(group["_F"])
    tau = safe_median(group["_tau"])
    r = safe_median(group["_r"])
    res = {"F": F, "tau": tau, "n_put": 0, "n_call": 0, "n_strikes": 0,
           "mfiv": np.nan, "flag": "", "n_overlap_zero_ask_valid": 0}
    # No forward or no rate, or too close to expiry: no strip.
    if not np.isfinite(F) or F <= 0 or not np.isfinite(r):
        res["flag"] = "missing_F"
        return res
    if not np.isfinite(tau) or tau <= 0 or tau < NEAR_EXPIRY_TAU:
        res["flag"] = "near_expiry"
        return res

    # Quotes the MFIV can use: solver success, not near expiry, finite and positive strike, mid, F,
    # tau and r, and a call or a put.
    valid = group[
        (group["_solver_success"] == 1) & (group["_near_expiry"] == 0)
        & np.isfinite(group["_strike"]) & np.isfinite(group["_mid"])
        & np.isfinite(group["_F"]) & np.isfinite(group["_tau"]) & np.isfinite(group["_r"])
        & (group["_strike"] > 0) & (group["_mid"] > 0) & (group["_F"] > 0) & (group["_tau"] > 0)
        & group["_option_type"].isin(["C", "P"])
    ].copy()
    if valid.empty:
        res["flag"] = "no_valid_options"
        return res

    # ATM volatility, and one quote per strike and type (the medians).
    sigma = atm_sigma(valid, F)
    collapsed = (valid[["_strike", "_option_type", "_mid", "_bid", "_iv_at_bound"]]
                 .groupby(["_strike", "_option_type"], as_index=False)
                 .agg({"_mid": "median", "_bid": "median", "_iv_at_bound": "max"}))

    # Each side, OTM only: zero bids are marked _zero and the extra zero-ask strikes join the walk
    # as _zero; after the walk, quotes with the IV at its bound are dropped.
    sides = {}
    for side in ("P", "C"):
        raw = collapsed[(collapsed["_option_type"] == side)
                        & ((collapsed["_strike"] < F) if side == "P" else (collapsed["_strike"] > F))
                        ][["_strike", "_mid", "_bid", "_iv_at_bound"]].copy()
        raw["_zero"] = ~(np.isfinite(raw["_bid"]) & (raw["_bid"] > 0))
        extra = set(extra_zero.get(side, set()))
        overlap = extra & set(raw["_strike"])
        res["n_overlap_zero_ask_valid"] += len(overlap)
        add = sorted(extra - set(raw["_strike"]))
        if add:
            raw = pd.concat([raw, pd.DataFrame({
                "_strike": add, "_mid": np.nan, "_bid": 0.0, "_iv_at_bound": 0, "_zero": True})],
                ignore_index=True)
        kept = truncate_side(raw, side)
        kept = kept[kept["_iv_at_bound"] != 1].reset_index(drop=True)
        sides[side] = kept

    # The strip: both sides, plus a strike exactly at F if there is one.
    puts, calls = sides["P"], sides["C"]
    parts = [d[["_strike", "_mid"]] for d in (puts, calls) if not d.empty]
    exact_atm = collapsed[np.isclose(collapsed["_strike"], F, rtol=0.0, atol=1e-8)]
    if not exact_atm.empty:
        atm_price = exact_atm["_mid"].mean()
        if np.isfinite(atm_price) and atm_price > 0:
            parts.append(pd.DataFrame({"_strike": [F], "_mid": [atm_price]}))
    if not parts:
        res["flag"] = "no_valid_options"
        return res
    full = (pd.concat(parts, ignore_index=True).groupby("_strike", as_index=False)
            .agg({"_mid": "median"}).sort_values("_strike").reset_index(drop=True))
    strikes = full["_strike"].to_numpy(dtype=float)
    res["n_put"] = int(puts["_strike"].nunique()) if not puts.empty else 0
    res["n_call"] = int(calls["_strike"].nunique()) if not calls.empty else 0
    res["n_strikes"] = int(len(strikes))
    if len(strikes) == 0:
        res["flag"] = "no_valid_options"
        return res
    # Validity rule: at least MIN_OTM_EACH_SIDE strikes on each side, and a reach of COVERAGE_K_SD
    # standard deviations on both sides of F.
    sd_points = sigma * np.sqrt(tau) * F if np.isfinite(sigma) else np.nan
    if np.isfinite(sd_points) and sd_points > 0:
        coverage_fails = ((F - strikes.min()) < COVERAGE_K_SD * sd_points
                          or (strikes.max() - F) < COVERAGE_K_SD * sd_points)
    else:
        coverage_fails = False
    thin = (res["n_put"] < MIN_OTM_EACH_SIDE) or (res["n_call"] < MIN_OTM_EACH_SIDE) or coverage_fails
    res["mfiv"] = compute_strip_mfiv(full, r, tau)
    if not np.isfinite(res["mfiv"]):
        res["flag"] = "no_valid_options"
    else:
        res["flag"] = "thin_otm" if thin else "ok"
    return res


def _norm(s: str) -> str:
    """A number written as text, without thousands separators, plus signs or the typographic minus.
    """
    return str(s).replace(",", "").replace("−", "-").replace("+", "").strip()


def mfiv_strip_diagnostics():
    """Part 2: Table 3.1, the validity rule at 15:55, tau, Appendix B.1, the log-moneyness bands,
    the intraday panel and the zero-ask counterfactual, each compared with the thesis. Only
    problems with the integrity of the data stop the script; a value that differs from the thesis
    is reported.
    """
    # Comparison with the thesis, and the numbers of the text.
    thesis_rows = []

    def check(pagina, voce, valore_tesi, valore_calcolato, precisione, nota="", esito=None):
        """Add one item to the comparison with the thesis. precisione is 'dN' (N decimals),
        'intero', 'HH:MM' or 'testo'; with 'testo' the outcome esito has to be given.
        """
        if esito is None:
            if precisione == "intero":
                ok = int(round(float(valore_calcolato))) == int(float(_norm(valore_tesi)))
                shown = f"{int(round(float(valore_calcolato))):,}"
            elif precisione.startswith("d"):
                nd = int(precisione[1:])
                shown = f"{float(valore_calcolato):.{nd}f}"
                ok = _norm(shown) == _norm(valore_tesi)
                if not ok and float(_norm(shown)) == 0.0 and float(_norm(valore_tesi)) == 0.0:
                    ok = True
            elif precisione == "HH:MM":
                shown = str(valore_calcolato)
                ok = shown == str(valore_tesi)
            else:
                raise ValueError("With precision 'testo' pass esito explicitly.")
        else:
            ok = bool(esito)
            shown = str(valore_calcolato)
        thesis_rows.append({
            "pagina": pagina, "voce": voce, "valore_tesi": valore_tesi,
            "valore_calcolato": shown, "precisione": precisione,
            "esito": "OK" if ok else "DIVERSO", "nota": nota,
        })

    text_rows = []

    def record(sezione, voce, valore, nota=""):
        """Add one number of the text, with its section and a note."""
        text_rows.append({"sezione": sezione, "voce": voce, "valore": valore, "nota": nota})

    # Reading.
    t0 = time.time()
    print("=" * 130)
    print("PART 2: MFIV STRIP DIAGNOSTICS: TABLE 3.1, TEXT OF CHAPTER 3, APPENDIX B.1, ZERO ASK COUNTERFACTUAL")
    print("=" * 130)

    for p in (path(MFIV_INTRADAY), path(MFIV_DIAGNOSTICS), path(MFIV_TRUNCATION),
              path(DAILY_PANEL), path(INTRADAY_PANEL), *[path(v) for v in LOGM_INTRADAY.values()]):
        require(p)

    zero_ask_path = path(ZERO_ASK_LIST)  # written by 09_Appendix_A_checks.py
    require(zero_ask_path)

    intraday = pd.read_csv(path(MFIV_INTRADAY), usecols=[
        "quote_date", "quote_time", "tau", "F", "n_otm_strikes", "n_otm_put_strikes",
        "n_otm_call_strikes", "coverage_low_sd", "coverage_high_sd", "truncation_ratio",
        "n_otm_strikes_raw", "mfiv", "mfiv_flag"])
    diag = pd.read_csv(path(MFIV_DIAGNOSTICS))
    trunc = pd.read_csv(path(MFIV_TRUNCATION))
    panel = pd.read_csv(path(DAILY_PANEL))
    ipanel = pd.read_csv(path(INTRADAY_PANEL), usecols=[
        "quote_date", "grid_time", "mfiv_flag", "h5_valid", "h15_valid", "h30_valid", "h60_valid"])

    for df in (intraday, diag, trunc, panel, ipanel):
        df["quote_date"] = df["quote_date"].astype(str).str.strip()
    intraday["quote_time"] = intraday["quote_time"].astype(str).str.strip()

    # Integrity: 250 days, one diagnostics row per day, no duplicate minute, the same early closes
    # as the daily panel, 247 regular sessions.
    integrity(intraday["quote_date"].nunique() == ALL_SESSIONS_EXPECTED,
              f"03 intraday: {intraday['quote_date'].nunique()} days, expected {ALL_SESSIONS_EXPECTED}")
    integrity(len(diag) == ALL_SESSIONS_EXPECTED and diag["quote_date"].is_unique,
              "03 diagnostics: one row per day expected")
    integrity(int(diag["n_intraday_rows"].sum()) == len(intraday),
              "03: the sum of n_intraday_rows differs from the number of intraday rows")
    integrity(not intraday.duplicated(["quote_date", "quote_time"]).any(),
              "03 intraday: duplicate date-minute pairs")
    panel_early = set(panel.loc[pd.to_numeric(panel["is_early_close"], errors="coerce") == 1, "quote_date"])
    integrity(panel_early == EARLY_CLOSES,
              f"early closes in the 07 panel {sorted(panel_early)} differ from {sorted(EARLY_CLOSES)}")

    regular_dates = sorted(set(diag["quote_date"]) - EARLY_CLOSES)
    integrity(len(regular_dates) == REGULAR_SESSIONS_EXPECTED,
              f"regular sessions {len(regular_dates)}, expected {REGULAR_SESSIONS_EXPECTED}")

    # The daily figures of the diagnostics file must come back from the intraday file.
    recomp = intraday.groupby("quote_date").agg(
        med=("n_otm_strikes", "median"), mx=("n_otm_strikes", "max"),
        tr=("truncation_ratio", "median"))
    d_idx = diag.set_index("quote_date")
    integrity(np.allclose(recomp.loc[d_idx.index, "med"], d_idx["n_otm_strikes_median"]) and
              np.allclose(recomp.loc[d_idx.index, "mx"], d_idx["n_otm_strikes_max"]) and
              np.allclose(recomp.loc[d_idx.index, "tr"], d_idx["truncation_ratio_median"], equal_nan=True),
              "03: the daily figures of the diagnostics file do not come back from the intraday file")

    # 1. Table 3.1.
    reg_diag = diag[diag["quote_date"].isin(regular_dates)].copy()
    at_check = intraday[(intraday["quote_time"] == CHECK_TIME) & intraday["quote_date"].isin(regular_dates)].copy()
    integrity(len(at_check) == REGULAR_SESSIONS_EXPECTED and at_check["quote_date"].is_unique,
              f"rows at {CHECK_TIME}: {len(at_check)}, expected {REGULAR_SESSIONS_EXPECTED}")
    integrity(at_check["mfiv"].notna().all(), f"MFIV missing at {CHECK_TIME} on some regular session")

    # Variant: the within-session median without the minutes that have no strip.
    computed_rows = intraday[intraday["mfiv"].notna() & intraday["quote_date"].isin(regular_dates)]
    med_without_empty = computed_rows.groupby("quote_date")["n_otm_strikes"].median()

    last_ok_min = reg_diag["last_ok_quote_time"].map(time_to_minute)

    # Rows of the table: key, label in the thesis, values, source and convention.
    table_spec = [
        ("strike_nello_strip_mediana_nella_sessione", "Strikes in the strip, median within the session",
         reg_diag["n_otm_strikes_median"], "03 diagnostiche: n_otm_strikes_median",
         "mediana per giornata su tutte le righe, compresi i 5 minuti senza strip (n_otm_strikes = 0)"),
        ("strike_nello_strip_massimo_nella_sessione", "Strikes in the strip, maximum over the session",
         reg_diag["n_otm_strikes_max"], "03 diagnostiche: n_otm_strikes_max", ""),
        ("strike_nello_strip_1555", "Strikes in the strip at 15:55",
         at_check["n_otm_strikes"], "03 intraday 15:55: n_otm_strikes", ""),
        ("di_cui_put_1555", "of which puts", at_check["n_otm_put_strikes"],
         "03 intraday 15:55: n_otm_put_strikes", ""),
        ("di_cui_call_1555", "of which calls", at_check["n_otm_call_strikes"],
         "03 intraday 15:55: n_otm_call_strikes", ""),
        ("strike_otm_quotati_1555", "Listed OTM strikes at 15:55", at_check["n_otm_strikes_raw"],
         "03 intraday 15:55: n_otm_strikes_raw",
         "strike OTM con quota valida (solver riuscito, mid > 0), bid a zero inclusi"),
        ("copertura_sotto_F_1555_sd", "Reach below the forward at 15:55, standard deviations",
         at_check["coverage_low_sd"], "03 intraday 15:55: coverage_low_sd", "1 sd = sigma_ATM sqrt(tau) F"),
        ("copertura_sopra_F_1555_sd", "Reach above the forward at 15:55, standard deviations",
         at_check["coverage_high_sd"], "03 intraday 15:55: coverage_high_sd", "1 sd = sigma_ATM sqrt(tau) F"),
        ("quota_somma_non_troncata_mediana_nella_sessione", "Share of the untruncated sum kept, median within the session",
         reg_diag["truncation_ratio_median"], "03 diagnostiche: truncation_ratio_median", ""),
        ("quota_somma_non_troncata_1555", "Share of the untruncated sum kept at 15:55",
         at_check["truncation_ratio"], "03 intraday 15:55: truncation_ratio", ""),
        ("ultimo_minuto_valido", "Last valid minute", last_ok_min,
         "03 diagnostiche: last_ok_quote_time", "minuti dalla mezzanotte, riportati come HH:MM"),
    ]

    # Nearest-rank median, 5th and 95th percentile of each row, plus the variant (not in the
    # thesis).
    table_rows = []
    for key, label, values, source, conv in table_spec:
        v = pd.to_numeric(values, errors="coerce")
        integrity(v.notna().sum() == REGULAR_SESSIONS_EXPECTED, f"Table 3.1, {key}: missing values")
        row = {"riga": key, "riga_tesi": label, "n_sessioni": int(v.notna().sum()),
               "fonte": source, "convenzione": conv}
        for p in PERCENTILES:
            row[{50: "mediana", 5: "p05", 95: "p95"}[p]] = nearest_rank(v, p)
        table_rows.append(row)

    table_rows.append({
        "riga": "variante_strike_mediana_senza_minuti_senza_strip",
        "riga_tesi": "(non in tesi) come la prima riga, escludendo i minuti senza strip",
        "n_sessioni": int(med_without_empty.notna().sum()),
        "fonte": "03 intraday: n_otm_strikes sulle righe con MFIV calcolata",
        "convenzione": "variante informativa",
        "mediana": nearest_rank(med_without_empty, 50), "p05": nearest_rank(med_without_empty, 5),
        "p95": nearest_rank(med_without_empty, 95),
    })
    table = pd.DataFrame(table_rows)[["riga", "riga_tesi", "mediana", "p05", "p95", "n_sessioni", "fonte", "convenzione"]]
    table.to_csv(OUTPUT_DIR / OUT_TABLE_3_1, index=False)

    print()
    print("TABLE 3.1 (nearest-rank percentiles, 247 regular sessions)")
    for r in table_rows:
        if r["riga"] == "ultimo_minuto_valido":
            print(f"  {r['riga_tesi']:<62s} {minute_to_hhmm(r['mediana'])} {minute_to_hhmm(r['p05'])} {minute_to_hhmm(r['p95'])}")
        else:
            print(f"  {r['riga_tesi']:<62s} {r['mediana']:.4g} {r['p05']:.4g} {r['p95']:.4g}")

    # Values printed in Table 3.1: (value, precision) for the median, the 5th and the 95th
    # percentile.
    T31_THESIS = {
        "strike_nello_strip_mediana_nella_sessione": (("64", "intero"), ("40.5", "d1"), ("114", "intero")),
        "strike_nello_strip_massimo_nella_sessione": (("97", "intero"), ("62", "intero"), ("151", "intero")),
        "strike_nello_strip_1555": (("7", "intero"), ("4", "intero"), ("16", "intero")),
        "di_cui_put_1555": (("4", "intero"), ("2", "intero"), ("8", "intero")),
        "di_cui_call_1555": (("3", "intero"), ("1", "intero"), ("8", "intero")),
        "strike_otm_quotati_1555": (("222", "intero"), ("193", "intero"), ("464", "intero")),
        "copertura_sotto_F_1555_sd": (("2.57", "d2"), ("1.61", "d2"), ("4.00", "d2")),
        "copertura_sopra_F_1555_sd": (("2.15", "d2"), ("1.21", "d2"), ("3.34", "d2")),
        "quota_somma_non_troncata_mediana_nella_sessione": (("0.50", "d2"), ("0.20", "d2"), ("0.87", "d2")),
        "quota_somma_non_troncata_1555": (("0.049", "d3"), ("0.018", "d3"), ("0.229", "d3")),
        "ultimo_minuto_valido": (("15:48", "HH:MM"), ("15:25", "HH:MM"), ("15:55", "HH:MM")),
    }
    for r in table_rows:
        if r["riga"] not in T31_THESIS:
            continue
        for (tv, prec), col, lab in zip(T31_THESIS[r["riga"]], ("mediana", "p05", "p95"),
                                        ("mediana", "5o pct", "95o pct")):
            calc = minute_to_hhmm(r[col]) if prec == "HH:MM" else r[col]
            nota = r["convenzione"]
            if r["riga"] == "strike_nello_strip_mediana_nella_sessione" and col == "p05":
                nota += f"; senza i minuti senza strip sarebbe {nearest_rank(med_without_empty, 5):g}"
            check(22, f"Tab. 3.1: {r['riga_tesi']}, {lab}", tv, calc, prec, nota)

    # 2. The validity rule at 15:55.
    n_fail = int((at_check["mfiv_flag"] != "ok").sum())
    trunc_reg = trunc[trunc["quote_date"].isin(regular_dates)]
    integrity((trunc_reg["eod_quote_time"].astype(str) == CHECK_TIME).all(),
              "03 truncation: the last minute with an MFIV is not always 15:55 on the regular sessions")
    n_fail_trunc = int((trunc_reg["eod_mfiv_flag"] != "ok").sum())
    integrity(n_fail == n_fail_trunc, "03: the failures at 15:55 differ between the intraday and the truncation files")
    record("validita_1555", "sessioni regolari in cui la regola fallisce alle 15:55", n_fail,
           f"su {len(at_check)}; flag {at_check['mfiv_flag'].value_counts().to_dict()}")
    check(21, "at 15:55 the validity rule fails on 205 of the 247 regular sessions (sessioni)", "205", n_fail, "intero")
    check(21, "... of the 247 regular sessions (denominatore)", "247", len(at_check), "intero")

    # 3. tau: horizon, ratio, factor, benchmark.
    intraday["_tau_min"] = intraday["tau"] * MINUTES_PER_YEAR
    reg_intr = intraday[intraday["quote_date"].isin(regular_dates)]
    tau_0940 = reg_intr.loc[reg_intr["quote_time"] == "09:40:00", "_tau_min"].round(6)
    tau_1550 = reg_intr.loc[reg_intr["quote_time"] == "15:50:00", "_tau_min"].round(6)
    integrity(tau_0940.nunique() == 1 and tau_1550.nunique() == 1,
              "tau at 09:40 or at 15:50 is not the same on every regular session")
    m0940, m1550 = float(tau_0940.iloc[0]), float(tau_1550.iloc[0])
    record("tau", "minuti residui alle 09:40", m0940)
    record("tau", "minuti residui alle 15:50", m1550)
    record("tau", "rapporto 09:40 / 15:50", m0940 / m1550)
    check(22, "remaining horizon at 09:40 (minutes)", "380", m0940, "intero")
    check(22, "remaining horizon at 15:50 (minutes)", "10", m1550, "intero")
    check(22, "total implied variance would fall 38-fold", "38", m0940 / m1550, "intero")

    # tau_open from the daily panel (07), checked against tau at 09:31 in step 03.
    p_idx = panel.set_index("quote_date")
    tau_0931 = intraday[intraday["quote_time"] == SURFACE_START_TIME].set_index("quote_date")["tau"]
    integrity(set(tau_0931.index) == set(p_idx.index), "the days of step 03 and of the 07 panel differ")
    integrity(np.allclose(p_idx.loc[tau_0931.index, "tau_open"], tau_0931),
              "tau_open of the 07 panel differs from tau at 09:31 in step 03")
    open_min = (p_idx["tau_open"] * MINUTES_PER_YEAR).round(6)
    open_reg = open_min[~open_min.index.isin(EARLY_CLOSES)]
    open_early = open_min[open_min.index.isin(EARLY_CLOSES)]
    integrity(open_reg.nunique() == 1 and open_early.nunique() == 1, "tau_open is not constant within each kind of session")
    tau_open_reg, tau_open_early = float(open_reg.iloc[0]), float(open_early.iloc[0])
    check(23, "tau_open = tau(09:31), regular session (minutes)", "389", tau_open_reg, "intero")
    check(23, "tau_open on early closes (minutes)", "209", tau_open_early, "intero")

    # Average tau over the valid minutes, with the same mask as 07_Daily_panel.py.
    intraday["_minute"] = intraday["quote_time"].map(time_to_minute)
    end_minute = intraday["quote_date"].map(lambda d: EARLY_EXPIRY_MINUTE if d in EARLY_CLOSES else REGULAR_EXPIRY_MINUTE)
    mask_ok = ((intraday["mfiv_flag"] == "ok") & intraday["mfiv"].notna()
               & (intraday["_minute"] >= time_to_minute(SURFACE_START_TIME))
               & (intraday["_minute"] <= end_minute))
    tau_bar = intraday[mask_ok].groupby("quote_date")["tau"].mean()
    by_day = pd.DataFrame({"tau_medio_minuti": tau_bar * MINUTES_PER_YEAR})
    by_day["tau_open_minuti"] = p_idx.loc[by_day.index, "tau_open"] * MINUTES_PER_YEAR
    by_day["n_minuti_validi"] = intraday[mask_ok].groupby("quote_date").size()
    by_day["rapporto_tau_medio_su_tau_open"] = by_day["tau_medio_minuti"] / by_day["tau_open_minuti"]
    by_day["fattore_tau_open_su_tau_medio"] = 1.0 / by_day["rapporto_tau_medio_su_tau_open"]
    by_day["chiusura_anticipata"] = by_day.index.isin(EARLY_CLOSES).astype(int)
    integrity(len(by_day) == ALL_SESSIONS_EXPECTED and by_day.notna().all().all(), "average tau missing on some day")
    by_day.reset_index().to_csv(OUTPUT_DIR / OUT_TAU_BY_DAY, index=False)

    # Percentiles of the ratio and median and mean of the factor, over all 250 sessions and over
    # the 247 regular ones.
    stats = {}
    for lab, sub in (("250", by_day), ("247", by_day[by_day["chiusura_anticipata"] == 0])):
        rr, ff = sub["rapporto_tau_medio_su_tau_open"], sub["fattore_tau_open_su_tau_medio"]
        stats[lab] = {"p05": nearest_rank(rr, 5), "p95": nearest_rank(rr, 95),
                      "fattore_mediana": float(ff.median()), "fattore_media": float(ff.mean()), "n": len(sub)}
        for k, v in stats[lab].items():
            record("tau", f"{k} (sessioni {lab})", v, "percentili per rango piu' vicino")
    print()
    print("AVERAGE TAU / TAU OPEN (valid minutes)")
    for lab, s in stats.items():
        print(f"  {lab} sessions: p05 {s['p05']:.4f}, p95 {s['p95']:.4f}; factor median {s['fattore_mediana']:.4f}, mean {s['fattore_media']:.4f}")

    s250, s247 = stats["250"], stats["247"]
    check(23, "tau_bar/tau_open, 5th percentile", "0.506", s250["p05"], "d3",
          f"tutte le 250 sessioni; sulle 247 regolari {s247['p05']:.4f}")
    check(23, "tau_bar/tau_open, 95th percentile", "0.551", s250["p95"], "d3",
          f"tutte le 250 sessioni; sulle 247 regolari {s247['p95']:.4f}")
    check(23, "the factor is about 1.935", "1.935", s250["fattore_mediana"], "d3",
          f"e' la MEDIANA di tau_open/tau_medio (247 regolari: {s247['fattore_mediana']:.4f}); "
          f"la media e' {s250['fattore_media']:.3f} (247: {s247['fattore_media']:.3f}); la tesi non dice 'mediana'")

    # The median last valid minute, and how long before expiry it comes.
    med_last = nearest_rank(last_ok_min, 50)
    mins_before = REGULAR_EXPIRY_MINUTE - med_last
    record("tau", "ultimo minuto valido mediano (247 regolari)", minute_to_hhmm(med_last))
    record("tau", "minuti dall'ultimo minuto valido mediano alla scadenza", mins_before)
    check(23, "valid minutes end a median of 12 minutes before expiry", "12", mins_before, "intero",
          f"mediana di last_ok_quote_time = {minute_to_hhmm(med_last)}")

    # Benchmark slope: tau_open in years, and its log.
    slope = tau_open_reg / MINUTES_PER_YEAR
    logint = math.log(tau_open_reg / MINUTES_PER_YEAR)
    record("benchmark", "tau_open in anni (389/525600)", slope)
    record("benchmark", "ln(389/525600)", logint)
    check(23, "slope benchmark tau_open (years), 7.4e-4", "7.4", slope * 1e4, "d1", "valore in unita' di 1e-4")
    check(23, "ln(389/525,600)", "-7.209", logint, "d3")

    # 4. Appendix B.1: minute rows by flag.
    flags = intraday["mfiv_flag"].value_counts().to_dict()
    n_rows, n_ok, n_thin = len(intraday), flags.get("ok", 0), flags.get("thin_otm", 0)
    n_rest = n_rows - n_ok - n_thin
    rest_flags = {k: v for k, v in flags.items() if k not in ("ok", "thin_otm")}
    integrity(int(diag["n_ok"].sum()) == n_ok and int(diag["n_thin_otm"].sum()) == n_thin,
              "03: the ok/thin counts differ between the intraday and diagnostics files")
    for k, v in flags.items():
        record("appendice_B1", f"righe con mfiv_flag = {k}", v)
    check(68, "minute rows", "96,960", n_rows, "intero")
    check(68, "rows satisfying the validity rule", "92,828", n_ok, "intero")
    check(68, "rows falling below it", "2,881", n_thin, "intero")
    check(68, "the rest have no forward or are flagged near expiry", "solo missing_F e near_expiry",
          f"{n_rest:,} righe: {rest_flags}", "testo",
          "missing_F: 16:00 delle sessioni regolari, 13:00 delle chiusure anticipate, 30 luglio 11:23",
          esito=set(rest_flags) <= {"missing_F", "near_expiry"})

    # 5. Log-moneyness bands (variants of 03_MFIV.py): every computed minute must satisfy the rule.
    for band, pair in LOGM_INTRADAY.items():
        b = pd.read_csv(path(pair), usecols=["quote_date", "quote_time", "mfiv", "mfiv_flag"])
        integrity(len(b) == n_rows, f"03 band {band}: {len(b)} rows, expected {n_rows}")
        computed = b["mfiv"].notna()
        n_comp = int(computed.sum())
        n_bad = int((computed & (b["mfiv_flag"] != "ok")).sum())
        record("bande", f"|k|<={band}: minuti calcolati", n_comp)
        record("bande", f"|k|<={band}: minuti calcolati che non soddisfano la regola", n_bad)
        check(21, f"band |k|<={band}: every computed minute satisfies the rule (minuti non validi)", "0", n_bad,
              "intero", f"{n_comp:,} minuti calcolati; flag {b['mfiv_flag'].value_counts().to_dict()}")

    # 6. Intraday panel (08_Intraday_panel.py): the thin_otm rows it keeps, and those in the
    # closing tercile for each horizon (Table 5.5).
    thin_panel = ipanel["mfiv_flag"] == "thin_otm"
    record("pannello_intraday", "righe thin_otm conservate nel pannello", int(thin_panel.sum()),
           f"flag {ipanel['mfiv_flag'].value_counts().to_dict()}")
    check(21, "the intraday panel retains every computed grid value (righe thin_otm nel pannello)",
          "righe non valide conservate", f"{int(thin_panel.sum())} righe thin_otm", "testo",
          esito=int(thin_panel.sum()) > 0)
    gt = ipanel["grid_time"].astype(str).str.strip()
    gt = gt.where(gt.str.len() > 5, gt + ":00")
    closing = (gt >= CLOSING_TERCILE[0]) & (gt <= CLOSING_TERCILE[1])
    TAB55 = {5: "262", 15: "125", 30: "49", 60: "0"}
    for h in HORIZONS:
        n = int((thin_panel & closing & (pd.to_numeric(ipanel[f"h{h}_valid"], errors="coerce") == 1)).sum())
        record("pannello_intraday", f"righe di chiusura che falliscono la regola, h = {h}", n)
        check(46, f"Tab. 5.5 note: closing rows failing the baseline strip-validity rule, h = {h}",
              TAB55[h], n, "intero",
              f"thin_otm fuori dal terzile di chiusura: {int((thin_panel & ~closing).sum())}")

    # 7. The zero-ask counterfactual. First the zero-ask list of step 09: find its columns, read
    # them, and check the OTM flag.
    print()
    print("ZERO ASK COUNTERFACTUAL")
    za_raw = pd.read_csv(zero_ask_path)
    colmap = {}
    for key, cands in ZERO_ASK_COLUMN_CANDIDATES.items():
        found = [c for c in cands if c in za_raw.columns]
        integrity(bool(found), f"zero ask list: column '{key}' missing (looked for {cands}); columns {list(za_raw.columns)}")
        colmap[key] = found[0]
    za = pd.DataFrame({k: za_raw[v] for k, v in colmap.items()})
    za["date"] = pd.to_datetime(za["date"].astype(str)).dt.strftime("%Y-%m-%d")
    za["time"] = za["time"].astype(str).str.strip()
    za["time"] = za["time"].where(za["time"].str.len() > 5, za["time"] + ":00")
    za["type"] = za["type"].astype(str).str.strip().str.upper().str[0]
    za["strike"] = pd.to_numeric(za["strike"], errors="coerce")
    za["ask"] = pd.to_numeric(za["ask"], errors="coerce")
    za["bid"] = pd.to_numeric(za["bid"], errors="coerce")
    za["F"] = pd.to_numeric(za["F"], errors="coerce")
    otm_txt = za["otm"].astype(str).str.strip().str.lower()
    integrity(otm_txt.isin(["0", "1", "0.0", "1.0", "true", "false"]).all(),
              f"zero ask list: unexpected values in the OTM flag {sorted(otm_txt.unique())[:10]}")
    za["otm"] = otm_txt.isin(["1", "1.0", "true"]).astype(int)
    integrity(((za["ask"] <= 0) | za["ask"].isna()).all(), "zero ask list: holds quotes with ask > 0")
    # The OTM flag of the list must agree with the list's own strike and forward.
    otm_from_F = (((za["type"] == "P") & (za["strike"] < za["F"]))
                  | ((za["type"] == "C") & (za["strike"] > za["F"]))).astype(int)
    n_flag_disagree = int((otm_from_F != za["otm"]).sum())
    record("zero_ask", "quote in cui il flag OTM della lista non concorda con strike e forward", n_flag_disagree)
    integrity(n_flag_disagree == 0,
              f"zero ask list: the OTM flag disagrees with strike and forward on {n_flag_disagree} quotes")
    record("zero_ask", "quote con ask nullo nel 2025", len(za))
    record("zero_ask", "di cui OTM (flag della lista)", int(za["otm"].sum()))
    record("zero_ask", "di cui con bid > 0 (quote incrociate)", int((za["bid"] > 0).sum()))
    print(f"  zero-ask quotes: {len(za):,}; OTM {int(za['otm'].sum()):,}; with bid > 0 {int((za['bid'] > 0).sum()):,}")

    # The minutes with zero-ask OTM quotes.
    affected = (za[za["otm"] == 1][["date", "time"]].drop_duplicates()
                .sort_values(["date", "time"]).reset_index(drop=True))
    print(f"  minutes with zero-ask OTM quotes: {len(affected)} on {affected['date'].nunique()} days "
          f"({affected.groupby('date').size().to_dict()})")

    # Only the days concerned: read the step 02 file, then minute by minute rebuild the strip with
    # the step 03 rule and with the Cboe rule.
    intr_idx = intraday.set_index(["quote_date", "quote_time"])
    repro_rows, cf_rows = [], []
    for day, mins in affected.groupby("date", sort=True):
        y, m, d = day.split("-")
        f = DATA_DIR / BLACK76_FOLDER / BLACK76_PATTERN.format(y=y, m=m, d=d)
        require(f)
        raw = pd.read_csv(f, usecols=BLACK76_COLUMNS, dtype={"quote_date": str, "quote_time": str})
        bd = prepare_black76_day(raw)
        del raw
        for t in mins["time"]:
            g = bd[bd["quote_time"] == t]
            integrity(not g.empty, f"{day} {t}: minute missing from the step 02 file")
            F = safe_median(g["_F"])
            # Zero-ask quotes of that minute in the step 02 file, OTM against that minute's F; they
            # must be the same as in the list.
            zg = g[(g["_raw_ask"] <= 0) | g["_raw_ask"].isna()]
            z_otm = zg[((zg["_option_type"] == "P") & (zg["_strike"] < F))
                       | ((zg["_option_type"] == "C") & (zg["_strike"] > F))]
            zl = za[(za["date"] == day) & (za["time"] == t) & (za["otm"] == 1)]
            same_list = (sorted(zip(zl["type"], zl["strike"])) == sorted(zip(z_otm["_option_type"], z_otm["_strike"])))
            extra = {s: set(z_otm.loc[z_otm["_option_type"] == s, "_strike"]) for s in ("P", "C")}

            # The step 03 rule must reproduce the intraday file exactly (strikes, flag, and the
            # MFIV within REL_TOL_MFIV).
            base = strip_for_minute(g, {})
            cboe = strip_for_minute(g, extra)
            ref = intr_idx.loc[(day, t)]
            mf_ref, mf_base = float(ref["mfiv"]), base["mfiv"]
            mf_ok = (np.isfinite(mf_ref) and np.isfinite(mf_base)
                     and abs(mf_base - mf_ref) <= REL_TOL_MFIV * abs(mf_ref))
            repro = (int(ref["n_otm_put_strikes"]) == base["n_put"] and int(ref["n_otm_call_strikes"]) == base["n_call"]
                     and int(ref["n_otm_strikes"]) == base["n_strikes"] and str(ref["mfiv_flag"]) == base["flag"] and mf_ok)
            repro_rows.append({
                "quote_date": day, "quote_time": t,
                "n_put_05": int(ref["n_otm_put_strikes"]), "n_put_ricostruito": base["n_put"],
                "n_call_05": int(ref["n_otm_call_strikes"]), "n_call_ricostruito": base["n_call"],
                "n_strike_05": int(ref["n_otm_strikes"]), "n_strike_ricostruito": base["n_strikes"],
                "flag_05": str(ref["mfiv_flag"]), "flag_ricostruito": base["flag"],
                "mfiv_05": mf_ref, "mfiv_ricostruita": mf_base,
                "esito": "OK" if repro else "DIVERSO",
            })
            # Counterfactual: how far the zero-ask quotes are from F, and whether the strip or the
            # flag changes.
            dist = (z_otm["_strike"] - F).abs()
            cf_rows.append({
                "quote_date": day, "quote_time": t, "F": F,
                "n_zero_ask_otm_put": len(extra["P"]), "n_zero_ask_otm_call": len(extra["C"]),
                "distanza_min_zero_ask_da_F": float(dist.min()) if len(dist) else np.nan,
                "distanza_mediana_zero_ask_da_F": float(dist.median()) if len(dist) else np.nan,
                "lista_50_coincide_con_file_04": int(same_list),
                "n_strike_zero_ask_gia_validi": cboe["n_overlap_zero_ask_valid"],
                "base_n_put": base["n_put"], "base_n_call": base["n_call"], "base_flag": base["flag"],
                "base_mfiv": base["mfiv"],
                "cboe_n_put": cboe["n_put"], "cboe_n_call": cboe["n_call"], "cboe_flag": cboe["flag"],
                "cboe_mfiv": cboe["mfiv"],
                "strip_cambia": int((base["n_put"], base["n_call"], base["n_strikes"]) != (cboe["n_put"], cboe["n_call"], cboe["n_strikes"])
                                    or not (np.isfinite(base["mfiv"]) and np.isfinite(cboe["mfiv"])
                                            and abs(base["mfiv"] - cboe["mfiv"]) <= REL_TOL_MFIV * abs(base["mfiv"]))),
                "da_valido_a_non_valido": int(base["flag"] == "ok" and cboe["flag"] != "ok"),
            })
        del bd

    # Write the reproduction check and the counterfactual; stop if the reproduction is not exact.
    repro_df = pd.DataFrame(repro_rows)
    repro_df.to_csv(OUTPUT_DIR / OUT_REPRO, index=False)
    cf = pd.DataFrame(cf_rows)
    cf.to_csv(OUTPUT_DIR / OUT_COUNTERFACTUAL, index=False)

    n_repro_ok = int((repro_df["esito"] == "OK").sum()) if len(repro_df) else 0
    print(f"  reproduction of the step 03 walk: {n_repro_ok}/{len(repro_df)} minutes identical "
          f"(put, call and total strikes, flag, MFIV within a relative tolerance of {REL_TOL_MFIV:g})")
    integrity(n_repro_ok == len(repro_df),
              "the rebuilt walk does not reproduce step 03 on some minute: the counterfactual cannot be trusted "
              f"(see {OUT_REPRO})")
    integrity(int(cf["lista_50_coincide_con_file_04"].sum()) == len(cf) if len(cf) else True,
              "the zero-ask OTM quotes of the list do not match those of the step 02 file")

    # How many minutes change, and the comparison with the thesis.
    n_aff, n_changed = len(cf), int(cf["strip_cambia"].sum()) if len(cf) else 0
    to_invalid = cf.groupby("quote_date")["da_valido_a_non_valido"].sum().to_dict() if len(cf) else {}
    record("zero_ask", "minuti con quote OTM ad ask nullo", n_aff)
    record("zero_ask", "minuti in cui lo strip cambia con la regola Cboe", n_changed)
    record("zero_ask", "minuti validi che diventano non validi, per giornata", str({k: int(v) for k, v in to_invalid.items()}))
    record("zero_ask", "strike ad ask nullo gia' presenti fra le quote valide", int(cf["n_strike_zero_ask_gia_validi"].sum()) if len(cf) else 0)
    print(f"  the strip changes in {n_changed} minutes of {n_aff}; valid minutes that become not valid: "
          f"{ {k: int(v) for k, v in to_invalid.items()} }")
    if len(cf):
        print(cf[["quote_date", "quote_time", "base_n_put", "cboe_n_put", "base_n_call", "cboe_n_call",
                  "base_flag", "cboe_flag"]].to_string(index=False))
    check(21, "in 2025 the two rules [zero bid only vs zero bid or zero ask] give the same strips",
          "stessi strip (0 minuti diversi)", f"strip diversi in {n_changed} minuti su {n_aff}", "testo",
          f"minuti con quote OTM ad ask nullo per giornata {affected.groupby('date').size().to_dict()}; "
          f"validi che diventano non validi {({k: int(v) for k, v in to_invalid.items()})}; "
          "regola Cboe come descritta nella tesi (si ferma anche sugli ask nulli)",
          esito=(n_changed == 0))

    # Output and verdict.
    pd.DataFrame(text_rows).to_csv(OUTPUT_DIR / OUT_TEXT_NUMBERS, index=False)
    th = pd.DataFrame(thesis_rows)[["pagina", "voce", "valore_tesi", "valore_calcolato", "precisione", "esito", "nota"]]
    th.to_csv(OUTPUT_DIR / OUT_THESIS, index=False)

    n_ok_t = int((th["esito"] == "OK").sum())
    n_diff = int((th["esito"] == "DIVERSO").sum())
    print()
    print("=" * 130)
    print(f"COMPARISON WITH THE THESIS: {n_ok_t} OK, {n_diff} DIFFERENT of {len(th)} items")
    for _, r in th[th["esito"] == "DIVERSO"].iterrows():
        print(f"  DIFFERENT p. {r['pagina']}: {r['voce']} | thesis {r['valore_tesi']} | computed {r['valore_calcolato']} | {r['nota']}")
    print(f"VERDICT: {'all values match' if n_diff == 0 else 'some values are DIFFERENT (see above)'}")
    print(f"Output in {OUTPUT_DIR}")
    print(f"Time: {time.time() - t0:.1f} s")


def main():
    """Run the two parts in order."""
    strike_count_by_time()
    mfiv_strip_diagnostics()


if __name__ == "__main__":
    main()
