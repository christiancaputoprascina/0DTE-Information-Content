"""Step 03: model-free implied variance (MFIV, BJN/JT) at every minute of the SPXW 0DTE options.

Part 1: baseline MFIV, with the Cboe truncation of the zero-bid tails and the variants of
Appendix D.
Part 2: robustness MFIV with a cut at |ln(K/F)| <= 0.05 and then <= 0.02, without the Cboe
truncation.

Input:  CBOE/Data/02_black76_iv_greeks/
Output: CBOE/Data/03_mfiv/ (intraday, end of session, diagnostics, Appendix D; the part 2 files
        carry the extra label _logm_005 or _logm_002)
"""

import re
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from common import (
    DATA_DIR,
    EARLY_CLOSE_SECONDS,
    EARLY_CLOSE_TIMES,
    REGULAR_CLOSE,
    REGULAR_CLOSE_SECONDS,
    YEAR,
    output_dir,
)

# Input and output folders.
BLACK76_DIR = DATA_DIR / "02_black76_iv_greeks"

OUTPUT_DIR = output_dir("03_mfiv")

DAILY_INTRADAY_DIR = OUTPUT_DIR / "intraday_by_day"
DAILY_INTRADAY_DIR.mkdir(parents=True, exist_ok=True)

YEAR_BASIS = 365

# Quotes with less than 5 minutes to expiry are left out.
NEAR_EXPIRY_MINUTES = 5
NEAR_EXPIRY_SECONDS = NEAR_EXPIRY_MINUTES * 60
NEAR_EXPIRY_TAU = NEAR_EXPIRY_SECONDS / (YEAR_BASIS * 24.0 * 60.0 * 60.0)

# Minimum coverage: OTM strikes on each side.
MIN_OTM_EACH_SIDE = 5

# One intraday CSV per day, as well as the single file for the whole year.
WRITE_DAILY_INTRADAY_FILES = True
WRITE_COMBINED_INTRADAY_FILE = True

OVERWRITE_EXISTING = True

filename_pattern = re.compile(
    r"02_0DTE_(\d{4})_(\d{2})_(\d{2})_black76_365\.csv$"
)


def file_to_date(file_path: Path):
    """Date YYYY-MM-DD from the name of a step 02 file, or None if the name does not match."""
    match = filename_pattern.match(file_path.name)

    if not match:
        return None

    y, m, d = match.groups()
    return f"{y}-{m}-{d}"


def normalize_option_type(series: pd.Series) -> pd.Series:
    """Option type as "C" or "P" (empty for anything else)."""
    s = series.astype(str).str.strip().str.upper()

    out = pd.Series("", index=series.index, dtype=str)
    out.loc[s.isin(["C", "CALL"])] = "C"
    out.loc[s.isin(["P", "PUT"])] = "P"

    return out


def parse_time_to_seconds(series: pd.Series) -> pd.Series:
    """HH:MM:SS times as seconds after midnight."""
    t = pd.to_datetime(series.astype(str), format="%H:%M:%S", errors="coerce")
    return t.dt.hour * 3600 + t.dt.minute * 60 + t.dt.second


def compute_delta_k(strikes: np.ndarray) -> np.ndarray:
    """Strike spacing dK for the MFIV sum: half the distance between the two neighbours, and the
    one-sided distance at the two ends.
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


def safe_median(series: pd.Series):
    """Median of the finite values, or NaN."""
    values = pd.to_numeric(series, errors="coerce")
    values = values[np.isfinite(values)]

    if values.empty:
        return np.nan

    return float(values.median())


def safe_divide(numerator, denominator):
    """numerator / denominator, or NaN when either is missing or the denominator is zero."""
    if (
        numerator is None
        or denominator is None
        or not np.isfinite(numerator)
        or not np.isfinite(denominator)
        or denominator == 0
    ):
        return np.nan

    return float(numerator / denominator)


def compute_strip_mfiv(strip: pd.DataFrame, r: float, tau: float):
    """MFIV of an OTM strip as total variance to expiry: 2 exp(r tau) times the sum of mid(K) / K^2
    * dK. A strike quoted twice takes the median mid, and strikes or prices that are not positive
    are dropped. NaN with fewer than two strikes.
    """
    if strip.empty:
        return np.nan

    clean = strip[["_strike", "_mid"]].copy()
    clean["_strike"] = pd.to_numeric(clean["_strike"], errors="coerce")
    clean["_mid"] = pd.to_numeric(clean["_mid"], errors="coerce")

    # Positive strikes and prices only; a strike quoted twice takes the median mid.
    clean = clean[
        clean["_strike"].notna()
        & clean["_mid"].notna()
        & np.isfinite(clean["_strike"])
        & np.isfinite(clean["_mid"])
        & (clean["_strike"] > 0)
        & (clean["_mid"] > 0)
    ].copy()

    clean = (
        clean.groupby("_strike", as_index=False)
        .agg({"_mid": "median"})
        .sort_values("_strike")
        .reset_index(drop=True)
    )

    if len(clean) < 2:
        return np.nan

    strikes = clean["_strike"].to_numpy(dtype=float)
    prices = clean["_mid"].to_numpy(dtype=float)

    delta_k = compute_delta_k(strikes)

    valid = (
        np.isfinite(strikes)
        & np.isfinite(prices)
        & np.isfinite(delta_k)
        & (strikes > 0)
        & (prices > 0)
        & (delta_k > 0)
    )

    if not np.any(valid):
        return np.nan

    integral_sum = np.sum(
        prices[valid]
        / (strikes[valid] ** 2)
        * delta_k[valid]
    )

    mfiv = 2.0 * np.exp(r * tau) * integral_sum

    if not np.isfinite(mfiv) or mfiv < 0:
        return np.nan

    return float(mfiv)


def select_input_files() -> list:
    """Daily Black '76 files of the year, in date order."""
    if not BLACK76_DIR.exists():
        raise FileNotFoundError(f"Input folder not found: {BLACK76_DIR}")

    all_files = sorted(BLACK76_DIR.glob("02_0DTE_*_black76_365.csv"))

    input_files = []

    for file in all_files:
        match = filename_pattern.match(file.name)

        if not match:
            continue

        y, _, _ = match.groups()

        if y == str(YEAR):
            input_files.append(file)

    if not input_files:
        raise FileNotFoundError(
            f"No Black76 files found in {BLACK76_DIR} for year {YEAR}."
        )

    return input_files


# Minimum coverage in standard deviations of the terminal distribution, k * sigma_atm * sqrt(tau) *
# F on each side. The natural width of the strip shrinks with sqrt(tau), and a fixed threshold as a
# share of F would mostly drop the low-volatility sessions.
COVERAGE_K_SD = 2.0

def close_seconds_for_date(quote_date: str) -> int:
    """Closing time of a session in seconds (13:00 on the early closes, from common.py)."""
    return EARLY_CLOSE_SECONDS.get(str(quote_date), REGULAR_CLOSE_SECONDS)


def cboe_truncate_side(strip: pd.DataFrame, side: str) -> pd.DataFrame:
    """Cboe truncation of one side of the strip, as in the VIX white paper. Without it, far puts
    quoted 0.00/0.05 (mid 0.025) dominate the sum through the dK/K^2 weight.

    Starting from the strike closest to F and moving outwards ('P' towards lower strikes, 'C'
    towards higher ones), the walk stops at the first two consecutive strikes whose bid is not
    positive: that pair and everything beyond it are dropped. Isolated zero-bid strikes met before
    the stop are dropped too, but do not stop the walk. Needs the columns _strike, _mid and _bid.
    """
    if strip.empty:
        return strip.iloc[0:0]

    ordered = strip.sort_values(
        "_strike", ascending=(side == "C")
    ).reset_index(drop=True)

    bids = pd.to_numeric(ordered["_bid"], errors="coerce").to_numpy(dtype=float)

    keep = []
    consecutive_zeros = 0

    # Walk outwards: a single zero bid is skipped, two in a row end the walk.
    for i in range(len(ordered)):
        b = bids[i]

        if not np.isfinite(b) or b <= 0.0:
            consecutive_zeros += 1
            if consecutive_zeros >= 2:
                break
        else:
            consecutive_zeros = 0
            keep.append(i)

    return ordered.loc[keep].sort_values("_strike").reset_index(drop=True)


def drop_zero_bid(strip: pd.DataFrame) -> pd.DataFrame:
    """Robustness variant of Appendix D: drop every strike whose bid is not positive, wherever it
    is, with no stopping rule.
    """
    if strip.empty:
        return strip.iloc[0:0]

    b = pd.to_numeric(strip["_bid"], errors="coerce")
    return strip[b.notna() & (b > 0)].sort_values("_strike").reset_index(drop=True)


def atm_sigma(valid: pd.DataFrame, F: float) -> float:
    """Mean Black '76 IV of the four strikes closest to F, leaving out values at the solver cap.
    Used only for the coverage threshold, never in a reported measure.
    """
    if valid.empty or "_iv" not in valid.columns:
        return np.nan

    a = valid[valid["_iv"].notna() & (valid["_iv"] > 0) & (valid["_iv"] < 5.0)]

    if a.empty:
        return np.nan

    a = a.assign(_dist=(a["_strike"] - F).abs())
    return float(a.nsmallest(4, "_dist")["_iv"].mean())


def prepare_input_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Working columns for the MFIV: strike, mid, F, tau, r, option type, time in seconds, bid, IV
    and the step 02 flags. A flag missing from the file is rebuilt from the other columns.
    """
    out = df.copy()

    # quote_date and quote_time, split from a single timestamp column if needed.
    if "quote_date" not in out.columns or "quote_time" not in out.columns:
        if "quote_datetime" in out.columns:
            out["quote_date"] = out["quote_datetime"].astype(str).str[:10]
            out["quote_time"] = out["quote_datetime"].astype(str).str[11:19]
        elif "quoted_datetime" in out.columns:
            out["quote_date"] = out["quoted_datetime"].astype(str).str[:10]
            out["quote_time"] = out["quoted_datetime"].astype(str).str[11:19]
        else:
            raise ValueError(
                "Columns quote_date/quote_time or quote_datetime/quoted_datetime not found."
            )

    # Columns that must be there.
    required_base_columns = [
        "quote_date",
        "quote_time",
        "strike",
        "option_type",
        "black76_mid",
        "black76_F_365",
        "black76_T_365",
        "black76_r",
    ]

    missing = [
        col for col in required_base_columns
        if col not in out.columns
    ]

    if missing:
        raise ValueError(f"Columns missing in the input file: {missing}")

    # Working columns.
    out["_strike"] = pd.to_numeric(out["strike"], errors="coerce")
    out["_mid"] = pd.to_numeric(out["black76_mid"], errors="coerce")
    out["_F"] = pd.to_numeric(out["black76_F_365"], errors="coerce")
    out["_tau"] = pd.to_numeric(out["black76_T_365"], errors="coerce")
    out["_r"] = pd.to_numeric(out["black76_r"], errors="coerce")
    out["_option_type"] = normalize_option_type(out["option_type"])
    out["_time_seconds"] = parse_time_to_seconds(out["quote_time"])

    # Bid, needed by the truncation rule.
    if "black76_bid" in out.columns:
        out["_bid"] = pd.to_numeric(out["black76_bid"], errors="coerce")
    elif "bid" in out.columns:
        out["_bid"] = pd.to_numeric(out["bid"], errors="coerce")
    else:
        raise ValueError(
            "No bid column found (black76_bid or bid): the CBOE truncation "
            "rule cannot be applied without the bid."
        )

    # Black '76 IV, used only for the ATM sigma of the coverage threshold.
    if "black76_implied_volatility_365" in out.columns:
        out["_iv"] = pd.to_numeric(
            out["black76_implied_volatility_365"], errors="coerce"
        )
    else:
        out["_iv"] = np.nan

    # Solver success from step 02, or rebuilt when the column is missing.
    if "black76_solver_success_365" in out.columns:
        out["_solver_success"] = pd.to_numeric(
            out["black76_solver_success_365"],
            errors="coerce"
        ).fillna(0).astype(int)
    else:
        iv = pd.to_numeric(
            out.get("black76_implied_volatility_365", np.nan),
            errors="coerce"
        )

        gamma = pd.to_numeric(
            out.get("black76_gamma_365", np.nan),
            errors="coerce"
        )

        out["_solver_success"] = np.where(
            out["_mid"].notna()
            & out["_F"].notna()
            & out["_tau"].notna()
            & iv.notna()
            & gamma.notna()
            & np.isfinite(out["_mid"])
            & np.isfinite(out["_F"])
            & np.isfinite(out["_tau"])
            & np.isfinite(iv)
            & np.isfinite(gamma)
            & (out["_mid"] > 0)
            & (out["_F"] > 0)
            & (out["_tau"] > 0)
            & (iv > 0),
            1,
            0
        )

    # IV at the solver bound: used by the secondary filter after the truncation and to count the
    # saturated strikes.
    if "black76_iv_at_bound_365" in out.columns:
        out["_iv_at_bound"] = pd.to_numeric(
            out["black76_iv_at_bound_365"], errors="coerce"
        ).fillna(0).astype(int)
    else:
        out["_iv_at_bound"] = 0

    # Near-expiry flag from step 02, or rebuilt from tau.
    if "black76_near_expiry_flag_365" in out.columns:
        out["_near_expiry"] = pd.to_numeric(
            out["black76_near_expiry_flag_365"],
            errors="coerce"
        ).fillna(0).astype(int)
    else:
        out["_near_expiry"] = np.where(
            out["_tau"].notna()
            & np.isfinite(out["_tau"])
            & (out["_tau"] > 0)
            & (out["_tau"] < NEAR_EXPIRY_TAU),
            1,
            0
        )

    return out


def compute_mfiv_for_timestamp(group: pd.DataFrame) -> dict:
    """MFIV and its diagnostics at one quote time. F, tau and r are the medians over the rows. The
    strip takes the OTM puts below F and the OTM calls above F, truncated the Cboe way, without the
    strikes whose IV is at the solver bound, plus a strike exactly at F when there is one. The
    result also holds the put and call parts, the coverage in standard deviations, the Appendix D
    variants (no truncation, no zero bids) and a flag: ok, thin_otm, near_expiry, missing_F or
    no_valid_options.
    """
    quote_date = str(group["quote_date"].iloc[0])
    quote_time = str(group["quote_time"].iloc[0])

    F = safe_median(group["_F"])
    tau = safe_median(group["_tau"])
    r = safe_median(group["_r"])

    # Every field starts empty; when a check fails, the result is returned early with its flag.
    base_result = {
        "quote_date": quote_date,
        "quote_time": quote_time,
        "tau": tau,
        "F": F,
        "r": r,
        "sigma_atm": np.nan,
        "n_otm_strikes": 0,
        "n_otm_put_strikes": 0,
        "n_otm_call_strikes": 0,
        "strike_min": np.nan,
        "strike_max": np.nan,
        "put_strike_min": np.nan,
        "put_strike_max": np.nan,
        "call_strike_min": np.nan,
        "call_strike_max": np.nan,
        "strike_coverage_low": np.nan,
        "strike_coverage_high": np.nan,
        "coverage_low_sd": np.nan,
        "coverage_high_sd": np.nan,
        "mfiv": np.nan,
        "mfiv_put_only": np.nan,
        "mfiv_call_only": np.nan,
        "mfiv_put_share_of_full": np.nan,
        "mfiv_call_share_of_full": np.nan,
        "mfiv_tail_imbalance": np.nan,
        "mfiv_annualized_vol": np.nan,
        "mfiv_put_annualized_vol": np.nan,
        "mfiv_call_annualized_vol": np.nan,
        # Appendix D truncation variants and diagnostics.
        "mfiv_raw_no_truncation": np.nan,
        "mfiv_nozero_bid": np.nan,
        "truncation_ratio": np.nan,
        "n_otm_strikes_raw": 0,
        "n_otm_put_strikes_raw": 0,
        "n_otm_call_strikes_raw": 0,
        "strike_min_raw": np.nan,
        "strike_max_raw": np.nan,
        "n_zero_bid_dropped": 0,
        "n_iv_at_bound_before": 0,
        "n_iv_at_bound_after": 0,
        "mfiv_flag": "",
    }

    # Early exits: no usable forward or rate, or too close to expiry.
    if not np.isfinite(F) or F <= 0:
        base_result["mfiv_flag"] = "missing_F"
        return base_result

    if not np.isfinite(tau) or tau <= 0:
        base_result["mfiv_flag"] = "near_expiry"
        return base_result

    if tau < NEAR_EXPIRY_TAU:
        base_result["mfiv_flag"] = "near_expiry"
        return base_result

    if not np.isfinite(r):
        base_result["mfiv_flag"] = "missing_F"
        return base_result

    # Options that can enter the strip: solved by Black '76, not near expiry, with a positive
    # strike, mid, F and tau.
    valid = group[
        (group["_solver_success"] == 1)
        & (group["_near_expiry"] == 0)
        & group["_strike"].notna()
        & group["_mid"].notna()
        & group["_F"].notna()
        & group["_tau"].notna()
        & group["_r"].notna()
        & np.isfinite(group["_strike"])
        & np.isfinite(group["_mid"])
        & np.isfinite(group["_F"])
        & np.isfinite(group["_tau"])
        & np.isfinite(group["_r"])
        & (group["_strike"] > 0)
        & (group["_mid"] > 0)
        & (group["_F"] > 0)
        & (group["_tau"] > 0)
        & (group["_option_type"].isin(["C", "P"]))
    ].copy()

    if valid.empty:
        base_result["mfiv_flag"] = "no_valid_options"
        return base_result

    if "_iv_at_bound" not in valid.columns:
        valid["_iv_at_bound"] = 0

    sigma = atm_sigma(valid, F)
    base_result["sigma_atm"] = sigma

    # One row per strike and option type (median mid and bid, flagged if any quote has its IV at
    # the bound), then the OTM puts below F and the OTM calls above F.
    collapsed = (
        valid[["_strike", "_option_type", "_mid", "_bid", "_iv_at_bound"]]
        .groupby(["_strike", "_option_type"], as_index=False)
        .agg({"_mid": "median", "_bid": "median", "_iv_at_bound": "max"})
    )

    puts_raw = collapsed[
        (collapsed["_option_type"] == "P")
        & (collapsed["_strike"] < F)
    ][["_strike", "_mid", "_bid", "_iv_at_bound"]].copy()

    calls_raw = collapsed[
        (collapsed["_option_type"] == "C")
        & (collapsed["_strike"] > F)
    ][["_strike", "_mid", "_bid", "_iv_at_bound"]].copy()

    # Cboe truncation. puts_raw and calls_raw are kept for the Appendix D variants.
    puts = cboe_truncate_side(puts_raw, "P")
    calls = cboe_truncate_side(calls_raw, "C")

    # Secondary filter: after the truncation, the strikes with the IV at the solver bound are
    # dropped too. It rarely happens (a far strike with a bid left and no computable IV), but
    # without it those minutes show isolated volatility spikes.
    if "_iv_at_bound" in puts.columns:
        puts = puts[puts["_iv_at_bound"] != 1].reset_index(drop=True)

    if "_iv_at_bound" in calls.columns:
        calls = calls[calls["_iv_at_bound"] != 1].reset_index(drop=True)

    # Appendix D variant without any zero-bid strike.
    puts_nz = drop_zero_bid(puts_raw)
    calls_nz = drop_zero_bid(calls_raw)

    # Strikes with a saturated IV before the truncation, and how many of them are left in the final
    # strip.
    if "_iv_at_bound" in valid.columns:
        bound_before = valid[
            (valid["_iv_at_bound"] == 1)
            & (
                ((valid["_option_type"] == "P") & (valid["_strike"] < F))
                | ((valid["_option_type"] == "C") & (valid["_strike"] > F))
            )
        ]
        bound_strikes = set(bound_before["_strike"].unique())
        kept = set(puts["_strike"].tolist()) | set(calls["_strike"].tolist())
        base_result["n_iv_at_bound_before"] = int(len(bound_strikes))
        base_result["n_iv_at_bound_after"] = int(len(bound_strikes & kept))

    # A strike exactly at F, if there is one, enters with the mean of its call and put mids.
    exact_atm = collapsed[
        np.isclose(collapsed["_strike"], F, rtol=0.0, atol=1e-8)
    ]

    atm_strip = pd.DataFrame(columns=["_strike", "_mid"])

    if not exact_atm.empty:
        atm_price = exact_atm["_mid"].mean()

        if np.isfinite(atm_price) and atm_price > 0:
            atm_strip = pd.DataFrame({
                "_strike": [F],
                "_mid": [atm_price],
            })

    n_put_strikes = int(puts["_strike"].nunique()) if not puts.empty else 0
    n_call_strikes = int(calls["_strike"].nunique()) if not calls.empty else 0

    strip_parts = []

    if not puts.empty:
        strip_parts.append(puts[["_strike", "_mid"]])

    if not atm_strip.empty:
        strip_parts.append(atm_strip)

    if not calls.empty:
        strip_parts.append(calls[["_strike", "_mid"]])

    if not strip_parts:
        base_result["mfiv_flag"] = "no_valid_options"
        return base_result

    # Final strip: puts, ATM strike, calls. A strike that appears twice takes the median mid.
    full_strip = pd.concat(strip_parts, ignore_index=True)

    full_strip = (
        full_strip.groupby("_strike", as_index=False)
        .agg({"_mid": "median"})
        .sort_values("_strike")
        .reset_index(drop=True)
    )

    strikes = full_strip["_strike"].to_numpy(dtype=float)

    n_strikes = len(strikes)

    base_result["n_otm_strikes"] = int(n_strikes)
    base_result["n_otm_put_strikes"] = n_put_strikes
    base_result["n_otm_call_strikes"] = n_call_strikes
    base_result["strike_min"] = float(np.nanmin(strikes)) if n_strikes > 0 else np.nan
    base_result["strike_max"] = float(np.nanmax(strikes)) if n_strikes > 0 else np.nan

    if n_put_strikes > 0:
        base_result["put_strike_min"] = float(puts["_strike"].min())
        base_result["put_strike_max"] = float(puts["_strike"].max())

    if n_call_strikes > 0:
        base_result["call_strike_min"] = float(calls["_strike"].min())
        base_result["call_strike_max"] = float(calls["_strike"].max())

    if n_strikes == 0:
        base_result["mfiv_flag"] = "no_valid_options"
        return base_result

    strike_min = base_result["strike_min"]
    strike_max = base_result["strike_max"]

    # Coverage of the strip as a share of F.
    coverage_low = strike_min / F - 1.0
    coverage_high = strike_max / F - 1.0

    base_result["strike_coverage_low"] = float(coverage_low)
    base_result["strike_coverage_high"] = float(coverage_high)

    # Coverage in standard deviations of the terminal distribution.
    sd_points = sigma * np.sqrt(tau) * F if np.isfinite(sigma) else np.nan

    if np.isfinite(sd_points) and sd_points > 0:
        base_result["coverage_low_sd"] = float((F - strike_min) / sd_points)
        base_result["coverage_high_sd"] = float((strike_max - F) / sd_points)
        coverage_fails = (
            (F - strike_min) < COVERAGE_K_SD * sd_points
            or (strike_max - F) < COVERAGE_K_SD * sd_points
        )
    else:
        # No sigma: only the minimum number of strikes applies, and the coverage_*_sd columns stay
        # empty.
        coverage_fails = False

    # Too few OTM strikes on either side, or not enough coverage: flagged as thin_otm.
    thin_otm = (
        (n_put_strikes < MIN_OTM_EACH_SIDE)
        or (n_call_strikes < MIN_OTM_EACH_SIDE)
        or coverage_fails
    )

    # MFIV of the full strip and of each side, the share of each side, and the annualized
    # volatility sqrt(MFIV / tau).
    mfiv_full = compute_strip_mfiv(full_strip, r, tau)
    mfiv_put = compute_strip_mfiv(puts, r, tau)
    mfiv_call = compute_strip_mfiv(calls, r, tau)

    base_result["mfiv"] = mfiv_full
    base_result["mfiv_put_only"] = mfiv_put
    base_result["mfiv_call_only"] = mfiv_call
    base_result["mfiv_put_share_of_full"] = safe_divide(mfiv_put, mfiv_full)
    base_result["mfiv_call_share_of_full"] = safe_divide(mfiv_call, mfiv_full)

    if (
        np.isfinite(base_result["mfiv_put_share_of_full"])
        and np.isfinite(base_result["mfiv_call_share_of_full"])
    ):
        base_result["mfiv_tail_imbalance"] = float(
            base_result["mfiv_call_share_of_full"]
            - base_result["mfiv_put_share_of_full"]
        )

    if np.isfinite(mfiv_full) and mfiv_full >= 0 and tau > 0:
        base_result["mfiv_annualized_vol"] = float(np.sqrt(mfiv_full / tau))

    if np.isfinite(mfiv_put) and mfiv_put >= 0 and tau > 0:
        base_result["mfiv_put_annualized_vol"] = float(np.sqrt(mfiv_put / tau))

    if np.isfinite(mfiv_call) and mfiv_call >= 0 and tau > 0:
        base_result["mfiv_call_annualized_vol"] = float(np.sqrt(mfiv_call / tau))

    # Appendix D variants: the strip without truncation and the strip without any zero bid.
    strip_raw = pd.concat(
        [d for d in (puts_raw[["_strike", "_mid"]], calls_raw[["_strike", "_mid"]])
         if not d.empty],
        ignore_index=True
    ) if (not puts_raw.empty or not calls_raw.empty) else pd.DataFrame(
        columns=["_strike", "_mid"])

    strip_nz = pd.concat(
        [d for d in (puts_nz[["_strike", "_mid"]], calls_nz[["_strike", "_mid"]])
         if not d.empty],
        ignore_index=True
    ) if (not puts_nz.empty or not calls_nz.empty) else pd.DataFrame(
        columns=["_strike", "_mid"])

    if not strip_raw.empty:
        strip_raw = (strip_raw.groupby("_strike", as_index=False)
                     .agg({"_mid": "median"})
                     .sort_values("_strike").reset_index(drop=True))

    if not strip_nz.empty:
        strip_nz = (strip_nz.groupby("_strike", as_index=False)
                    .agg({"_mid": "median"})
                    .sort_values("_strike").reset_index(drop=True))

    mfiv_raw = compute_strip_mfiv(strip_raw, r, tau)
    mfiv_nozero = compute_strip_mfiv(strip_nz, r, tau)

    base_result["mfiv_raw_no_truncation"] = mfiv_raw
    base_result["mfiv_nozero_bid"] = mfiv_nozero
    base_result["truncation_ratio"] = safe_divide(mfiv_full, mfiv_raw)
    base_result["n_otm_strikes_raw"] = int(len(strip_raw))
    base_result["n_otm_put_strikes_raw"] = int(puts_raw["_strike"].nunique()) \
        if not puts_raw.empty else 0
    base_result["n_otm_call_strikes_raw"] = int(calls_raw["_strike"].nunique()) \
        if not calls_raw.empty else 0
    base_result["strike_min_raw"] = float(strip_raw["_strike"].min()) \
        if not strip_raw.empty else np.nan
    base_result["strike_max_raw"] = float(strip_raw["_strike"].max()) \
        if not strip_raw.empty else np.nan
    base_result["n_zero_bid_dropped"] = int(len(strip_raw) - n_strikes)

    # Final flag.
    if not np.isfinite(mfiv_full):
        base_result["mfiv_flag"] = "no_valid_options"
    elif thin_otm:
        base_result["mfiv_flag"] = "thin_otm"
    else:
        base_result["mfiv_flag"] = "ok"

    return base_result


def process_one_day(input_file: Path) -> pd.DataFrame:
    """MFIV at every quote time of one day, in time order."""
    df_raw = pd.read_csv(input_file, dtype=str, keep_default_na=False)
    df = prepare_input_frame(df_raw)

    # One MFIV row per quote time.
    grouped = df.groupby(["quote_date", "quote_time"], sort=True, dropna=False)

    rows = []

    for (_, _), group in grouped:
        rows.append(compute_mfiv_for_timestamp(group))

    out = pd.DataFrame(rows)

    out["_time_seconds"] = parse_time_to_seconds(out["quote_time"])
    out = out.sort_values(["quote_date", "_time_seconds"]).drop(columns=["_time_seconds"])

    return out


def build_end_of_session(intraday: pd.DataFrame) -> pd.DataFrame:
    """One row per day: the last minute before the close that has an MFIV, outside the near-expiry
    window. If no minute has one, the last minute before the close (or, failing that, of the day)
    is taken.
    """
    rows = []

    tmp = intraday.copy()
    tmp["_time_seconds"] = parse_time_to_seconds(tmp["quote_time"])
    tmp["_mfiv_numeric"] = pd.to_numeric(tmp["mfiv"], errors="coerce")

    # The last minute before the close with an MFIV, outside the near-expiry window.
    for quote_date, day in tmp.groupby("quote_date", sort=True):
        close_s = close_seconds_for_date(quote_date)

        before_1600 = day[
            day["_time_seconds"].notna()
            & (day["_time_seconds"] < close_s)
            & (day["mfiv_flag"] != "near_expiry")
        ].copy()

        with_mfiv = before_1600[
            before_1600["_mfiv_numeric"].notna()
            & np.isfinite(before_1600["_mfiv_numeric"])
        ].copy()

        # Fallbacks when no minute has an MFIV.
        if not with_mfiv.empty:
            selected = with_mfiv.sort_values("_time_seconds").iloc[-1].copy()
        elif not before_1600.empty:
            selected = before_1600.sort_values("_time_seconds").iloc[-1].copy()
        else:
            selected = day.sort_values("_time_seconds").iloc[-1].copy()

        rows.append(selected)

    out = pd.DataFrame(rows)

    drop_cols = [
        "_time_seconds",
        "_mfiv_numeric",
    ]

    out = out.drop(columns=[col for col in drop_cols if col in out.columns])

    return out.reset_index(drop=True)


def build_diagnostics(intraday: pd.DataFrame) -> pd.DataFrame:
    """Daily summary of the intraday MFIV: count of each flag, last ok minute, strikes in the
    strip, MFIV range, truncation ratio, zero-bid strikes dropped, saturated strikes, ATM sigma,
    and the put and call shares.
    """
    rows = []

    for quote_date, day in intraday.groupby("quote_date", sort=True):
        n_otm = pd.to_numeric(day["n_otm_strikes"], errors="coerce")
        mfiv = pd.to_numeric(day["mfiv"], errors="coerce")
        put_share = pd.to_numeric(day["mfiv_put_share_of_full"], errors="coerce")
        call_share = pd.to_numeric(day["mfiv_call_share_of_full"], errors="coerce")
        imbalance = pd.to_numeric(day["mfiv_tail_imbalance"], errors="coerce")
        tratio = pd.to_numeric(day["truncation_ratio"], errors="coerce")
        ndrop = pd.to_numeric(day["n_zero_bid_dropped"], errors="coerce")
        smin_raw = pd.to_numeric(day["strike_min_raw"], errors="coerce")
        avol = pd.to_numeric(day["mfiv_annualized_vol"], errors="coerce")

        # Last minute of the day with an ok flag.
        ok_day = day[day["mfiv_flag"] == "ok"].copy()

        if not ok_day.empty:
            ok_day["_ts"] = parse_time_to_seconds(ok_day["quote_time"])
            last_ok = ok_day.sort_values("_ts")["quote_time"].iloc[-1]
        else:
            last_ok = ""

        row = {
            "quote_date": quote_date,
            "n_intraday_rows": len(day),
            "n_ok": int((day["mfiv_flag"] == "ok").sum()),
            "n_thin_otm": int((day["mfiv_flag"] == "thin_otm").sum()),
            "n_missing_F": int((day["mfiv_flag"] == "missing_F").sum()),
            "n_near_expiry": int((day["mfiv_flag"] == "near_expiry").sum()),
            "n_no_valid_options": int((day["mfiv_flag"] == "no_valid_options").sum()),
            "last_ok_quote_time": last_ok,
            "n_otm_strikes_min": int(n_otm.min()) if n_otm.notna().any() else 0,
            "n_otm_strikes_median": float(n_otm.median()) if n_otm.notna().any() else np.nan,
            "n_otm_strikes_max": int(n_otm.max()) if n_otm.notna().any() else 0,
            "mfiv_min": mfiv.min(),
            "mfiv_median": mfiv.median(),
            "mfiv_max": mfiv.max(),
            "annualized_vol_median": avol.median(),
            "truncation_ratio_median": tratio.median(),
            "n_zero_bid_dropped_median": ndrop.median(),
            "n_iv_at_bound_before_median": float(
                pd.to_numeric(day["n_iv_at_bound_before"], errors="coerce").median()),
            "n_iv_at_bound_after_max": float(
                pd.to_numeric(day["n_iv_at_bound_after"], errors="coerce").max()),
            "strike_min_raw": smin_raw.min(),
            "sigma_atm_mean": pd.to_numeric(day["sigma_atm"], errors="coerce").mean(),
            "put_share_mean": put_share.mean(),
            "put_share_median": put_share.median(),
            "call_share_mean": call_share.mean(),
            "call_share_median": call_share.median(),
            "tail_imbalance_mean": imbalance.mean(),
            "tail_imbalance_median": imbalance.median(),
        }

        rows.append(row)

    return pd.DataFrame(rows)


def build_daily_truncation(end_of_session: pd.DataFrame, intraday: pd.DataFrame) -> pd.DataFrame:
    """One row per day for Appendix D: the end-of-session MFIV with its truncation variants,
    coverage, strike counts and tail shares, next to the intraday medians and means of the same
    shares and the count of each flag.
    """
    rows = []

    eod = end_of_session.copy()

    for quote_date, eod_row in eod.groupby("quote_date", sort=True):
        day = intraday[intraday["quote_date"] == quote_date].copy()

        put_share = pd.to_numeric(day["mfiv_put_share_of_full"], errors="coerce")
        call_share = pd.to_numeric(day["mfiv_call_share_of_full"], errors="coerce")
        imbalance = pd.to_numeric(day["mfiv_tail_imbalance"], errors="coerce")
        tratio = pd.to_numeric(day["truncation_ratio"], errors="coerce")

        selected = eod_row.iloc[0]

        row = {
            "quote_date": quote_date,
            "eod_quote_time": selected.get("quote_time", ""),
            "eod_mfiv_flag": selected.get("mfiv_flag", ""),
            "eod_tau": selected.get("tau", np.nan),
            "eod_F": selected.get("F", np.nan),
            "eod_mfiv": selected.get("mfiv", np.nan),
            "eod_mfiv_put_only": selected.get("mfiv_put_only", np.nan),
            "eod_mfiv_call_only": selected.get("mfiv_call_only", np.nan),
            # Appendix D truncation variants.
            "eod_mfiv_raw_no_truncation": selected.get("mfiv_raw_no_truncation", np.nan),
            "eod_mfiv_nozero_bid": selected.get("mfiv_nozero_bid", np.nan),
            "eod_truncation_ratio": selected.get("truncation_ratio", np.nan),
            "eod_n_zero_bid_dropped": selected.get("n_zero_bid_dropped", np.nan),
            "eod_strike_min": selected.get("strike_min", np.nan),
            "eod_strike_min_raw": selected.get("strike_min_raw", np.nan),
            "eod_coverage_low_sd": selected.get("coverage_low_sd", np.nan),
            "eod_coverage_high_sd": selected.get("coverage_high_sd", np.nan),
            "eod_put_share_of_full": selected.get("mfiv_put_share_of_full", np.nan),
            "eod_call_share_of_full": selected.get("mfiv_call_share_of_full", np.nan),
            "eod_tail_imbalance": selected.get("mfiv_tail_imbalance", np.nan),
            "eod_n_otm_strikes": selected.get("n_otm_strikes", np.nan),
            "eod_n_otm_put_strikes": selected.get("n_otm_put_strikes", np.nan),
            "eod_n_otm_call_strikes": selected.get("n_otm_call_strikes", np.nan),
            "intraday_truncation_ratio_median": tratio.median(),
            "intraday_put_share_mean": put_share.mean(),
            "intraday_put_share_median": put_share.median(),
            "intraday_call_share_mean": call_share.mean(),
            "intraday_call_share_median": call_share.median(),
            "intraday_tail_imbalance_mean": imbalance.mean(),
            "intraday_tail_imbalance_median": imbalance.median(),
            "intraday_n_ok": int((day["mfiv_flag"] == "ok").sum()),
            "intraday_n_thin_otm": int((day["mfiv_flag"] == "thin_otm").sum()),
        }

        rows.append(row)

    return pd.DataFrame(rows)


def mfiv_baseline():
    """Part 1: baseline MFIV for every day of the year. Writes the intraday files (one per day and
    one for the year), the end-of-session file, the daily diagnostics and the Appendix D truncation
    file, then prints the totals and the consistency checks.
    """
    input_files = select_input_files()

    # Settings of the run.
    print("=" * 120)
    print("MFIV FULL YEAR - BJN/JT TOTAL INTEGRATED VARIANCE + CBOE ZERO-BID TRUNCATION")
    print("=" * 120)
    print(f"Input folder:             {BLACK76_DIR}")
    print(f"Output folder:            {OUTPUT_DIR}")
    print(f"Files found:              {len(input_files)}")
    print(f"Year:                     {YEAR}")
    print(f"Near-expiry cutoff:       tau < {NEAR_EXPIRY_MINUTES} minutes")
    print(f"Minimum OTM each side:    {MIN_OTM_EACH_SIDE}")
    print(f"Coverage threshold:       {COVERAGE_K_SD} x sigma_atm x sqrt(tau) x F each side")
    print("Tail truncation:          Cboe rule, stop at first pair of consecutive zero bids")
    print("Appendix D variants:      raw (no truncation) and drop-all-zero-bid, per timestamp")
    print("=" * 120)

    start = time.time()

    all_intraday = []

    # Day by day: MFIV at every minute, the day's intraday file, a progress line.
    for index, input_file in enumerate(input_files, start=1):
        date_string = file_to_date(input_file)

        day_intraday = process_one_day(input_file)
        all_intraday.append(day_intraday)

        if WRITE_DAILY_INTRADAY_FILES:
            daily_output_file = DAILY_INTRADAY_DIR / f"03_mfiv_intraday_{date_string}.csv"

            if daily_output_file.exists() and OVERWRITE_EXISTING:
                daily_output_file.unlink()

            day_intraday.to_csv(daily_output_file, index=False)

        thin_count = int((day_intraday["mfiv_flag"] == "thin_otm").sum())
        ok_count = int((day_intraday["mfiv_flag"] == "ok").sum())

        n_otm = pd.to_numeric(day_intraday["n_otm_strikes"], errors="coerce")
        tr = pd.to_numeric(day_intraday["truncation_ratio"], errors="coerce")

        n_min = int(n_otm.min()) if n_otm.notna().any() else 0
        n_max = int(n_otm.max()) if n_otm.notna().any() else 0

        elapsed_so_far = time.time() - start
        eta = elapsed_so_far / index * (len(input_files) - index) / 60.0

        print(
            f"[{index:3d}/{len(input_files)}] {date_string} | "
            f"rows={len(day_intraday):,} | ok={ok_count:,} | thin={thin_count:,} | "
            f"n_otm=[{n_min},{n_max}] | trunc_ratio_med={tr.median():.3f} | "
            f"ETA {eta:4.1f} min",
            flush=True
        )

    # Files for the whole year: intraday, end of session, diagnostics, Appendix D truncation.
    intraday_all = pd.concat(all_intraday, ignore_index=True)

    intraday_output_file = OUTPUT_DIR / f"03_mfiv_intraday_{YEAR}_all.csv"
    eod_output_file = OUTPUT_DIR / f"03_mfiv_end_of_session_{YEAR}_all.csv"
    diagnostics_output_file = OUTPUT_DIR / f"03_mfiv_diagnostics_{YEAR}_all.csv"
    truncation_output_file = OUTPUT_DIR / f"03_mfiv_daily_truncation_{YEAR}_appendix_D.csv"

    if WRITE_COMBINED_INTRADAY_FILE:
        if intraday_output_file.exists() and OVERWRITE_EXISTING:
            intraday_output_file.unlink()

        intraday_all.to_csv(intraday_output_file, index=False)

    end_of_session = build_end_of_session(intraday_all)

    if eod_output_file.exists() and OVERWRITE_EXISTING:
        eod_output_file.unlink()

    end_of_session.to_csv(eod_output_file, index=False)

    diagnostics = build_diagnostics(intraday_all)

    if diagnostics_output_file.exists() and OVERWRITE_EXISTING:
        diagnostics_output_file.unlink()

    diagnostics.to_csv(diagnostics_output_file, index=False)

    daily_truncation = build_daily_truncation(end_of_session, intraday_all)

    if truncation_output_file.exists() and OVERWRITE_EXISTING:
        truncation_output_file.unlink()

    daily_truncation.to_csv(truncation_output_file, index=False)

    # Totals, and consistency checks against the values of the run used in the thesis.
    elapsed = time.time() - start

    ok_mask = intraday_all["mfiv_flag"] == "ok"
    tr_all = pd.to_numeric(intraday_all["truncation_ratio"], errors="coerce")
    vol_ok = pd.to_numeric(intraday_all.loc[ok_mask, "mfiv_annualized_vol"], errors="coerce")

    print()
    print("=" * 120)
    print("COMPLETED MFIV FULL YEAR")
    print("=" * 120)
    print(f"Files processed:                 {len(input_files)}")
    print(f"Intraday rows:                   {len(intraday_all):,}")
    print(f"End-of-session rows:             {len(end_of_session):,}")
    print(f"Total ok rows:                   {int(ok_mask.sum()):,}")
    print(f"Total thin_otm rows:             {int((intraday_all['mfiv_flag'] == 'thin_otm').sum()):,}")
    print(f"Total missing_F rows:            {int((intraday_all['mfiv_flag'] == 'missing_F').sum()):,}")
    print(f"Total near_expiry rows:          {int((intraday_all['mfiv_flag'] == 'near_expiry').sum()):,}")
    print(f"Total no_valid_options rows:     {int((intraday_all['mfiv_flag'] == 'no_valid_options').sum()):,}")
    print(f"Elapsed time:                    {elapsed / 60:.2f} minutes")
    print()
    print("--- CONSISTENCY CHECKS ---")
    print(f"ok rows expected 92828, found {int(ok_mask.sum())}  "
          f"{'MATCH' if int(ok_mask.sum()) == 92828 else 'DIFFERENT'}")
    print(f"truncation_ratio  p25 {tr_all.quantile(.25):.3f} (expected 0.291) | "
          f"median {tr_all.median():.3f} (expected 0.492) | "
          f"p75 {tr_all.quantile(.75):.3f} (expected 0.677)")
    print(f"annualized vol on ok rows: p05 {vol_ok.quantile(.05):.3f} | "
          f"median {vol_ok.median():.3f} (expected ~0.249) | max {vol_ok.max():.3f}")
    print(f"days without any ok timestamp: "
          f"{int((diagnostics['n_ok'] == 0).sum())} (expected 0)")
    # IV-saturated strikes: where the two rules (zero bid and IV at the bound) disagree.
    bb = pd.to_numeric(intraday_all["n_iv_at_bound_before"], errors="coerce")
    ba = pd.to_numeric(intraday_all["n_iv_at_bound_after"], errors="coerce")
    print()
    print("--- ROWS WITH A SATURATED IV: WHERE THE TWO RULES DISAGREE ---")
    print(f"strikes with a saturated IV before the truncation, median: {bb.median():.1f}")
    print(f"strikes the CBOE truncation alone would have let through: "
          f"max {int(ba.max())}, total {int(ba.sum())}")
    print("HOW TO READ THIS. The counter measures how many saturated strikes the")
    print("ECONOMIC rule (zero bid) alone would NOT have dropped, not how many")
    print("are left in the strip: those rows are removed anyway")
    print("by the secondary filter on saturation, applied after the")
    print("truncation. A total above zero therefore marks the timestamps where the")
    print("two rules disagree, not a flaw left in the data. Measured on 2025: three")
    print("timestamps out of 96,960 (2025-04-09 13:21 and 13:28, 2025-10-14 15:39), one")
    print("of which carried the highest implied volatility of the year.")
    print()
    print(f"Intraday output:                 {intraday_output_file}")
    print(f"End-of-session output:           {eod_output_file}")
    print(f"Diagnostics output:              {diagnostics_output_file}")
    print(f"Daily truncation Appendix D:     {truncation_output_file}")
    print("=" * 120)


# Part 2: MFIV with a log-moneyness cut. One variant per cut, in this order; the files go to
# 03_mfiv/ next to those of part 1, labelled _logm_005 or _logm_002.
LOG_MONEYNESS_VARIANTS = (0.05, 0.02)

# Part 2 coverage rule: the strip must reach at least 1% of F below and above the forward.
MIN_STRIKE_COVERAGE_PCT = 0.01

def session_close_seconds_for(quote_date) -> int:
    """Closing time of a session in seconds (13:00 on the early closes, from common.py)."""
    text = EARLY_CLOSE_TIMES.get(str(quote_date), REGULAR_CLOSE)
    h, m, s = text.split(":")
    return int(h) * 3600 + int(m) * 60 + int(s)


def mfiv_variant_label(log_moneyness_cutoff: float) -> str:
    """File label of a part 2 variant. Only the cuts 0.05 and 0.02 are allowed."""
    if np.isclose(log_moneyness_cutoff, 0.05, rtol=0.0, atol=1e-12):
        return "logm_005"
    elif np.isclose(log_moneyness_cutoff, 0.02, rtol=0.0, atol=1e-12):
        return "logm_002"
    else:
        raise ValueError(
            "LOG_MONEYNESS_CUTOFF must be exactly 0.05 or 0.02. "
            "The validated baseline (no cutoff) is part 1 of this script."
        )


def prepare_input_frame_logm(df: pd.DataFrame):
    """Like prepare_input_frame of part 1, but without bid and ATM IV, and with the saturated-IV
    flag looked up under several names. Also returns the name of the flag column found (None if
    there is none).
    """
    out = df.copy()

    if "quote_date" not in out.columns or "quote_time" not in out.columns:
        if "quote_datetime" in out.columns:
            out["quote_date"] = out["quote_datetime"].astype(str).str[:10]
            out["quote_time"] = out["quote_datetime"].astype(str).str[11:19]
        elif "quoted_datetime" in out.columns:
            out["quote_date"] = out["quoted_datetime"].astype(str).str[:10]
            out["quote_time"] = out["quoted_datetime"].astype(str).str[11:19]
        else:
            raise ValueError(
                "Columns quote_date/quote_time or quote_datetime/quoted_datetime not found."
            )

    required_base_columns = [
        "quote_date",
        "quote_time",
        "strike",
        "option_type",
        "black76_mid",
        "black76_F_365",
        "black76_T_365",
        "black76_r",
    ]

    missing = [
        col for col in required_base_columns
        if col not in out.columns
    ]

    if missing:
        raise ValueError(f"Columns missing in the input file: {missing}")

    out["_strike"] = pd.to_numeric(out["strike"], errors="coerce")
    out["_mid"] = pd.to_numeric(out["black76_mid"], errors="coerce")
    out["_F"] = pd.to_numeric(out["black76_F_365"], errors="coerce")
    out["_tau"] = pd.to_numeric(out["black76_T_365"], errors="coerce")
    out["_r"] = pd.to_numeric(out["black76_r"], errors="coerce")
    out["_option_type"] = normalize_option_type(out["option_type"])

    # Saturated-IV flag, to drop the same rows as the baseline MFIV. Several names are tried; if
    # none is there, the filter is not applied and the final summary says so.
    iv_bound_col = None

    for candidate in ("black76_iv_at_bound_365", "iv_at_bound",
                      "black76_iv_at_bound", "iv_bound",
                      "black76_iv_bound", "iv_saturated"):
        if candidate in out.columns:
            iv_bound_col = candidate
            break

    if iv_bound_col is not None:
        out["_iv_at_bound"] = pd.to_numeric(
            out[iv_bound_col], errors="coerce"
        ).fillna(0).astype(int)
    else:
        out["_iv_at_bound"] = 0
    out["_time_seconds"] = parse_time_to_seconds(out["quote_time"])

    # Solver success from step 02, or rebuilt when the column is missing.
    if "black76_solver_success_365" in out.columns:
        out["_solver_success"] = pd.to_numeric(
            out["black76_solver_success_365"],
            errors="coerce"
        ).fillna(0).astype(int)
    else:
        iv = pd.to_numeric(
            out.get("black76_implied_volatility_365", np.nan),
            errors="coerce"
        )

        gamma = pd.to_numeric(
            out.get("black76_gamma_365", np.nan),
            errors="coerce"
        )

        out["_solver_success"] = np.where(
            out["_mid"].notna()
            & out["_F"].notna()
            & out["_tau"].notna()
            & iv.notna()
            & gamma.notna()
            & np.isfinite(out["_mid"])
            & np.isfinite(out["_F"])
            & np.isfinite(out["_tau"])
            & np.isfinite(iv)
            & np.isfinite(gamma)
            & (out["_mid"] > 0)
            & (out["_F"] > 0)
            & (out["_tau"] > 0)
            & (iv > 0),
            1,
            0
        )

    # Near-expiry flag from step 02, or rebuilt from tau.
    if "black76_near_expiry_flag_365" in out.columns:
        out["_near_expiry"] = pd.to_numeric(
            out["black76_near_expiry_flag_365"],
            errors="coerce"
        ).fillna(0).astype(int)
    else:
        out["_near_expiry"] = np.where(
            out["_tau"].notna()
            & np.isfinite(out["_tau"])
            & (out["_tau"] > 0)
            & (out["_tau"] < NEAR_EXPIRY_TAU),
            1,
            0
        )

    return out, iv_bound_col


def compute_mfiv_for_timestamp_logm(group: pd.DataFrame, log_moneyness_cutoff: float,
                                    variant_label: str) -> dict:
    """Part 2 MFIV at one quote time. The OTM strip is cut at |ln(K/F)| <= log_moneyness_cutoff,
    with no Cboe truncation, and strikes with a saturated IV are dropped as in part 1. The row has
    the fields of part 1 except the Appendix D variants and the coverage in standard deviations,
    plus the cut used and the number of saturated strikes dropped. Here thin_otm means fewer than
    MIN_OTM_EACH_SIDE strikes on a side, or a strip that does not reach 1% of F on both sides.
    """
    quote_date = str(group["quote_date"].iloc[0])
    quote_time = str(group["quote_time"].iloc[0])

    F = safe_median(group["_F"])
    tau = safe_median(group["_tau"])
    r = safe_median(group["_r"])

    # Every field starts empty; when a check fails, the result is returned early with its flag.
    base_result = {
        "quote_date": quote_date,
        "quote_time": quote_time,
        "tau": tau,
        "F": F,
        "r": r,
        "log_moneyness_cutoff_applied": float(log_moneyness_cutoff),
        "n_saturated_iv_strikes_dropped": 0,
        "mfiv_variant": variant_label,
        "n_otm_strikes": 0,
        "n_otm_put_strikes": 0,
        "n_otm_call_strikes": 0,
        "strike_min": np.nan,
        "strike_max": np.nan,
        "put_strike_min": np.nan,
        "put_strike_max": np.nan,
        "call_strike_min": np.nan,
        "call_strike_max": np.nan,
        "strike_coverage_low": np.nan,
        "strike_coverage_high": np.nan,
        "mfiv": np.nan,
        "mfiv_put_only": np.nan,
        "mfiv_call_only": np.nan,
        "mfiv_put_share_of_full": np.nan,
        "mfiv_call_share_of_full": np.nan,
        "mfiv_tail_imbalance": np.nan,
        "mfiv_annualized_vol": np.nan,
        "mfiv_put_annualized_vol": np.nan,
        "mfiv_call_annualized_vol": np.nan,
        "mfiv_flag": "",
    }

    # Early exits: no usable forward or rate, or too close to expiry.
    if not np.isfinite(F) or F <= 0:
        base_result["mfiv_flag"] = "missing_F"
        return base_result

    if not np.isfinite(tau) or tau <= 0:
        base_result["mfiv_flag"] = "near_expiry"
        return base_result

    if tau < NEAR_EXPIRY_TAU:
        base_result["mfiv_flag"] = "near_expiry"
        return base_result

    if not np.isfinite(r):
        base_result["mfiv_flag"] = "missing_F"
        return base_result

    # Options that can enter the strip, with the same rules as part 1.
    valid = group[
        (group["_solver_success"] == 1)
        & (group["_near_expiry"] == 0)
        & group["_strike"].notna()
        & group["_mid"].notna()
        & group["_F"].notna()
        & group["_tau"].notna()
        & group["_r"].notna()
        & np.isfinite(group["_strike"])
        & np.isfinite(group["_mid"])
        & np.isfinite(group["_F"])
        & np.isfinite(group["_tau"])
        & np.isfinite(group["_r"])
        & (group["_strike"] > 0)
        & (group["_mid"] > 0)
        & (group["_F"] > 0)
        & (group["_tau"] > 0)
        & (group["_option_type"].isin(["C", "P"]))
    ].copy()

    if valid.empty:
        base_result["mfiv_flag"] = "no_valid_options"
        return base_result

    # The saturated-IV flag is per row. For a strike the maximum is taken: a strike is saturated if
    # any of its rows is.
    collapsed = (
        valid[["_strike", "_option_type", "_mid", "_iv_at_bound"]]
        .groupby(["_strike", "_option_type"], as_index=False)
        .agg({"_mid": "median", "_iv_at_bound": "max"})
    )

    # OTM puts below F and OTM calls above F.
    puts = collapsed[
        (collapsed["_option_type"] == "P")
        & (collapsed["_strike"] < F)
    ][["_strike", "_mid", "_iv_at_bound"]].copy()

    calls = collapsed[
        (collapsed["_option_type"] == "C")
        & (collapsed["_strike"] > F)
    ][["_strike", "_mid", "_iv_at_bound"]].copy()

    # Log-moneyness cut, on top of the OTM rule.
    puts = puts[
        np.abs(np.log(puts["_strike"] / F)) <= log_moneyness_cutoff
    ].copy()

    calls = calls[
        np.abs(np.log(calls["_strike"] / F)) <= log_moneyness_cutoff
    ].copy()

    # Saturated IVs are dropped after the cut, as part 1 does after the truncation. It changes
    # little, but keeps the variant comparable with the baseline MFIV.
    n_saturated_dropped = int(
        (puts["_iv_at_bound"] == 1).sum() + (calls["_iv_at_bound"] == 1).sum()
    )

    puts = puts[puts["_iv_at_bound"] == 0].copy()
    calls = calls[calls["_iv_at_bound"] == 0].copy()

    # A strike exactly at F, if there is one, enters with the mean of its call and put mids.
    exact_atm = collapsed[
        np.isclose(collapsed["_strike"], F, rtol=0.0, atol=1e-8)
    ]

    atm_strip = pd.DataFrame(columns=["_strike", "_mid"])

    if not exact_atm.empty:
        atm_price = exact_atm["_mid"].mean()

        if np.isfinite(atm_price) and atm_price > 0:
            atm_strip = pd.DataFrame({
                "_strike": [F],
                "_mid": [atm_price],
            })

    n_put_strikes = int(puts["_strike"].nunique())
    n_call_strikes = int(calls["_strike"].nunique())

    strip_parts = []

    if not puts.empty:
        strip_parts.append(puts[["_strike", "_mid"]])

    if not atm_strip.empty:
        strip_parts.append(atm_strip)

    if not calls.empty:
        strip_parts.append(calls[["_strike", "_mid"]])

    if not strip_parts:
        base_result["mfiv_flag"] = "no_valid_options"
        return base_result

    # Final strip: puts, ATM strike, calls.
    full_strip = pd.concat(strip_parts, ignore_index=True)

    full_strip = (
        full_strip.groupby("_strike", as_index=False)
        .agg({"_mid": "median"})
        .sort_values("_strike")
        .reset_index(drop=True)
    )

    strikes = full_strip["_strike"].to_numpy(dtype=float)

    n_strikes = len(strikes)

    base_result["n_otm_strikes"] = int(n_strikes)
    base_result["n_otm_put_strikes"] = n_put_strikes
    base_result["n_otm_call_strikes"] = n_call_strikes
    base_result["n_saturated_iv_strikes_dropped"] = int(n_saturated_dropped)
    base_result["strike_min"] = float(np.nanmin(strikes)) if n_strikes > 0 else np.nan
    base_result["strike_max"] = float(np.nanmax(strikes)) if n_strikes > 0 else np.nan

    if n_put_strikes > 0:
        base_result["put_strike_min"] = float(puts["_strike"].min())
        base_result["put_strike_max"] = float(puts["_strike"].max())

    if n_call_strikes > 0:
        base_result["call_strike_min"] = float(calls["_strike"].min())
        base_result["call_strike_max"] = float(calls["_strike"].max())

    if n_strikes == 0:
        base_result["mfiv_flag"] = "no_valid_options"
        return base_result

    strike_min = base_result["strike_min"]
    strike_max = base_result["strike_max"]

    # Coverage of the strip as a share of F.
    coverage_low = strike_min / F - 1.0
    coverage_high = strike_max / F - 1.0

    base_result["strike_coverage_low"] = float(coverage_low)
    base_result["strike_coverage_high"] = float(coverage_high)

    # Too few OTM strikes on a side, or a strip that does not reach 1% of F on both sides:
    # thin_otm.
    thin_otm = (
        (n_put_strikes < MIN_OTM_EACH_SIDE)
        or (n_call_strikes < MIN_OTM_EACH_SIDE)
        or (strike_min > (1.0 - MIN_STRIKE_COVERAGE_PCT) * F)
        or (strike_max < (1.0 + MIN_STRIKE_COVERAGE_PCT) * F)
    )

    # MFIV of the full strip and of each side, the share of each side, and the annualized
    # volatility.
    mfiv_full = compute_strip_mfiv(full_strip, r, tau)
    mfiv_put = compute_strip_mfiv(puts, r, tau)
    mfiv_call = compute_strip_mfiv(calls, r, tau)

    base_result["mfiv"] = mfiv_full
    base_result["mfiv_put_only"] = mfiv_put
    base_result["mfiv_call_only"] = mfiv_call
    base_result["mfiv_put_share_of_full"] = safe_divide(mfiv_put, mfiv_full)
    base_result["mfiv_call_share_of_full"] = safe_divide(mfiv_call, mfiv_full)

    if (
        np.isfinite(base_result["mfiv_put_share_of_full"])
        and np.isfinite(base_result["mfiv_call_share_of_full"])
    ):
        base_result["mfiv_tail_imbalance"] = float(
            base_result["mfiv_call_share_of_full"]
            - base_result["mfiv_put_share_of_full"]
        )

    if np.isfinite(mfiv_full) and mfiv_full >= 0 and tau > 0:
        base_result["mfiv_annualized_vol"] = float(np.sqrt(mfiv_full / tau))

    if np.isfinite(mfiv_put) and mfiv_put >= 0 and tau > 0:
        base_result["mfiv_put_annualized_vol"] = float(np.sqrt(mfiv_put / tau))

    if np.isfinite(mfiv_call) and mfiv_call >= 0 and tau > 0:
        base_result["mfiv_call_annualized_vol"] = float(np.sqrt(mfiv_call / tau))

    # Final flag.
    if not np.isfinite(mfiv_full):
        base_result["mfiv_flag"] = "no_valid_options"
    elif thin_otm:
        base_result["mfiv_flag"] = "thin_otm"
    else:
        base_result["mfiv_flag"] = "ok"

    return base_result


def process_one_day_logm(input_file: Path, log_moneyness_cutoff: float, variant_label: str):
    """Part 2 intraday rows of one day, plus the name of the saturated-IV flag column found in the
    input (None if there is none).
    """
    df_raw = pd.read_csv(input_file, dtype=str, keep_default_na=False)
    df, iv_bound_col = prepare_input_frame_logm(df_raw)

    # One MFIV row per quote time.
    grouped = df.groupby(["quote_date", "quote_time"], sort=True, dropna=False)

    rows = []

    for (_, _), group in grouped:
        rows.append(compute_mfiv_for_timestamp_logm(group, log_moneyness_cutoff, variant_label))

    out = pd.DataFrame(rows)

    out["_time_seconds"] = parse_time_to_seconds(out["quote_time"])
    out = out.sort_values(["quote_date", "_time_seconds"]).drop(columns=["_time_seconds"])

    return out, iv_bound_col


def build_end_of_session_logm(intraday: pd.DataFrame) -> pd.DataFrame:
    """Part 2 version of build_end_of_session: the last minute before the close that has an MFIV.
    """
    rows = []

    tmp = intraday.copy()
    tmp["_time_seconds"] = parse_time_to_seconds(tmp["quote_time"])
    tmp["_mfiv_numeric"] = pd.to_numeric(tmp["mfiv"], errors="coerce")

    # The last minute before the close with an MFIV, outside the near-expiry window, with the same
    # fallbacks as part 1.
    for quote_date, day in tmp.groupby("quote_date", sort=True):
        close_seconds = session_close_seconds_for(quote_date)

        before_close = day[
            day["_time_seconds"].notna()
            & (day["_time_seconds"] < close_seconds)
            & (day["mfiv_flag"] != "near_expiry")
        ].copy()

        with_mfiv = before_close[
            before_close["_mfiv_numeric"].notna()
            & np.isfinite(before_close["_mfiv_numeric"])
        ].copy()

        if not with_mfiv.empty:
            selected = with_mfiv.sort_values("_time_seconds").iloc[-1].copy()
        elif not before_close.empty:
            selected = before_close.sort_values("_time_seconds").iloc[-1].copy()
        else:
            selected = day.sort_values("_time_seconds").iloc[-1].copy()

        rows.append(selected)

    out = pd.DataFrame(rows)

    drop_cols = [
        "_time_seconds",
        "_mfiv_numeric",
    ]

    out = out.drop(columns=[col for col in drop_cols if col in out.columns])

    return out.reset_index(drop=True)


def build_diagnostics_logm(intraday: pd.DataFrame) -> pd.DataFrame:
    """Part 2 version of build_diagnostics, without the truncation fields."""
    rows = []

    for quote_date, day in intraday.groupby("quote_date", sort=True):
        n_otm = pd.to_numeric(day["n_otm_strikes"], errors="coerce")
        mfiv = pd.to_numeric(day["mfiv"], errors="coerce")
        put_share = pd.to_numeric(day["mfiv_put_share_of_full"], errors="coerce")
        call_share = pd.to_numeric(day["mfiv_call_share_of_full"], errors="coerce")
        imbalance = pd.to_numeric(day["mfiv_tail_imbalance"], errors="coerce")

        row = {
            "quote_date": quote_date,
            "n_intraday_rows": len(day),
            "n_ok": int((day["mfiv_flag"] == "ok").sum()),
            "n_thin_otm": int((day["mfiv_flag"] == "thin_otm").sum()),
            "n_missing_F": int((day["mfiv_flag"] == "missing_F").sum()),
            "n_near_expiry": int((day["mfiv_flag"] == "near_expiry").sum()),
            "n_no_valid_options": int((day["mfiv_flag"] == "no_valid_options").sum()),
            "n_otm_strikes_min": int(n_otm.min()) if n_otm.notna().any() else 0,
            "n_otm_strikes_median": float(n_otm.median()) if n_otm.notna().any() else np.nan,
            "n_otm_strikes_max": int(n_otm.max()) if n_otm.notna().any() else 0,
            "mfiv_min": mfiv.min(),
            "mfiv_median": mfiv.median(),
            "mfiv_max": mfiv.max(),
            "put_share_mean": put_share.mean(),
            "put_share_median": put_share.median(),
            "call_share_mean": call_share.mean(),
            "call_share_median": call_share.median(),
            "tail_imbalance_mean": imbalance.mean(),
            "tail_imbalance_median": imbalance.median(),
        }

        rows.append(row)

    return pd.DataFrame(rows)


def build_daily_truncation_logm(end_of_session: pd.DataFrame, intraday: pd.DataFrame) -> pd.DataFrame:
    """Part 2 version of build_daily_truncation: end-of-session MFIV, tail shares and strike
    counts, next to the intraday shares. Nothing is truncated here; the name only keeps the files
    in line with part 1.
    """
    rows = []

    eod = end_of_session.copy()

    for quote_date, eod_row in eod.groupby("quote_date", sort=True):
        day = intraday[intraday["quote_date"] == quote_date].copy()

        put_share = pd.to_numeric(day["mfiv_put_share_of_full"], errors="coerce")
        call_share = pd.to_numeric(day["mfiv_call_share_of_full"], errors="coerce")
        imbalance = pd.to_numeric(day["mfiv_tail_imbalance"], errors="coerce")

        selected = eod_row.iloc[0]

        row = {
            "quote_date": quote_date,
            "eod_quote_time": selected.get("quote_time", ""),
            "eod_mfiv_flag": selected.get("mfiv_flag", ""),
            "eod_tau": selected.get("tau", np.nan),
            "eod_F": selected.get("F", np.nan),
            "eod_mfiv": selected.get("mfiv", np.nan),
            "eod_mfiv_put_only": selected.get("mfiv_put_only", np.nan),
            "eod_mfiv_call_only": selected.get("mfiv_call_only", np.nan),
            "eod_put_share_of_full": selected.get("mfiv_put_share_of_full", np.nan),
            "eod_call_share_of_full": selected.get("mfiv_call_share_of_full", np.nan),
            "eod_tail_imbalance": selected.get("mfiv_tail_imbalance", np.nan),
            "eod_n_otm_strikes": selected.get("n_otm_strikes", np.nan),
            "eod_n_otm_put_strikes": selected.get("n_otm_put_strikes", np.nan),
            "eod_n_otm_call_strikes": selected.get("n_otm_call_strikes", np.nan),
            "intraday_put_share_mean": put_share.mean(),
            "intraday_put_share_median": put_share.median(),
            "intraday_call_share_mean": call_share.mean(),
            "intraday_call_share_median": call_share.median(),
            "intraday_tail_imbalance_mean": imbalance.mean(),
            "intraday_tail_imbalance_median": imbalance.median(),
            "intraday_n_ok": int((day["mfiv_flag"] == "ok").sum()),
            "intraday_n_thin_otm": int((day["mfiv_flag"] == "thin_otm").sum()),
        }

        rows.append(row)

    return pd.DataFrame(rows)


def mfiv_logmoneyness(log_moneyness_cutoff: float):
    """Part 2, one variant: MFIV with the cut |ln(K/F)| <= log_moneyness_cutoff (0.05 or 0.02).
    Writes the same files as part 1 with the variant label, then prints the totals and how the
    saturated-IV filter was applied.
    """
    variant_label = mfiv_variant_label(log_moneyness_cutoff)

    input_files = select_input_files()

    # If the saturated-IV flag column is missing, the final summary says so.
    iv_at_bound_column_found = False
    iv_at_bound_column_name = ""

    # Settings of the run.
    print("=" * 120)
    print("MFIV LOG-MONEYNESS ROBUSTNESS - BJN/JT TOTAL INTEGRATED VARIANCE")
    print("=" * 120)
    print(f"Input folder:             {BLACK76_DIR}")
    print(f"Output folder:            {OUTPUT_DIR}")
    print(f"Files found:              {len(input_files)}")
    print(f"Year:                     {YEAR}")
    print(f"Near-expiry cutoff:       tau < {NEAR_EXPIRY_MINUTES} minutes")
    print(f"Minimum OTM each side:    {MIN_OTM_EACH_SIDE}")
    print(f"Minimum strike coverage:  +/- {MIN_STRIKE_COVERAGE_PCT:.2%} around F")
    print(f"Log-moneyness cutoff:      |ln(K/F)| <= {log_moneyness_cutoff:.2f}")
    print(f"Input:                     {BLACK76_DIR}")
    print(f"Baseline for comparison:   {OUTPUT_DIR} (part 1, files without a label)")
    print(f"MFIV variant label:        {variant_label}")
    print(f"Baseline protected:        the variant's files end in _{variant_label}")
    print("Tail decomposition:       put-only MFIV and call-only MFIV at every timestamp")
    print("=" * 120)

    start = time.time()

    all_intraday = []

    # Day by day as in part 1, with the variant label in the file names.
    for index, input_file in enumerate(input_files, start=1):
        date_string = file_to_date(input_file)

        print(f"[{index}/{len(input_files)}] Processing {input_file.name}")

        day_intraday, iv_bound_col = process_one_day_logm(
            input_file, log_moneyness_cutoff, variant_label
        )
        all_intraday.append(day_intraday)

        if iv_bound_col is not None:
            iv_at_bound_column_found = True
            iv_at_bound_column_name = iv_bound_col

        if WRITE_DAILY_INTRADAY_FILES:
            daily_output_file = DAILY_INTRADAY_DIR / f"03_mfiv_intraday_{date_string}_{variant_label}.csv"

            if daily_output_file.exists() and OVERWRITE_EXISTING:
                daily_output_file.unlink()

            day_intraday.to_csv(daily_output_file, index=False)

        thin_count = int((day_intraday["mfiv_flag"] == "thin_otm").sum())
        ok_count = int((day_intraday["mfiv_flag"] == "ok").sum())

        n_otm = pd.to_numeric(day_intraday["n_otm_strikes"], errors="coerce")

        n_min = int(n_otm.min()) if n_otm.notna().any() else 0
        n_max = int(n_otm.max()) if n_otm.notna().any() else 0

        print(
            f"    rows={len(day_intraday):,} | "
            f"ok={ok_count:,} | "
            f"thin_otm={thin_count:,} | "
            f"n_otm_range=[{n_min}, {n_max}]"
        )

    # Files for the whole year, with the variant label.
    intraday_all = pd.concat(all_intraday, ignore_index=True)

    intraday_output_file = OUTPUT_DIR / f"03_mfiv_intraday_{YEAR}_all_{variant_label}.csv"
    eod_output_file = OUTPUT_DIR / f"03_mfiv_end_of_session_{YEAR}_all_{variant_label}.csv"
    diagnostics_output_file = OUTPUT_DIR / f"03_mfiv_diagnostics_{YEAR}_all_{variant_label}.csv"
    truncation_output_file = OUTPUT_DIR / f"03_mfiv_daily_truncation_{YEAR}_appendix_D_{variant_label}.csv"

    if WRITE_COMBINED_INTRADAY_FILE:
        if intraday_output_file.exists() and OVERWRITE_EXISTING:
            intraday_output_file.unlink()

        intraday_all.to_csv(intraday_output_file, index=False)

    end_of_session = build_end_of_session_logm(intraday_all)

    if eod_output_file.exists() and OVERWRITE_EXISTING:
        eod_output_file.unlink()

    end_of_session.to_csv(eod_output_file, index=False)

    diagnostics = build_diagnostics_logm(intraday_all)

    if diagnostics_output_file.exists() and OVERWRITE_EXISTING:
        diagnostics_output_file.unlink()

    diagnostics.to_csv(diagnostics_output_file, index=False)

    daily_truncation = build_daily_truncation_logm(end_of_session, intraday_all)

    if truncation_output_file.exists() and OVERWRITE_EXISTING:
        truncation_output_file.unlink()

    daily_truncation.to_csv(truncation_output_file, index=False)

    # Totals.
    elapsed = time.time() - start

    print()
    print("=" * 120)
    print("COMPLETED MFIV FULL YEAR")
    print("=" * 120)
    print(f"Files processed:                 {len(input_files)}")
    print(f"Intraday rows:                   {len(intraday_all):,}")
    print(f"End-of-session rows:             {len(end_of_session):,}")
    print(f"Daily truncation rows:           {len(daily_truncation):,}")
    print(f"Total ok rows:                   {int((intraday_all['mfiv_flag'] == 'ok').sum()):,}")
    print(f"Total thin_otm rows:             {int((intraday_all['mfiv_flag'] == 'thin_otm').sum()):,}")
    print(f"Total missing_F rows:            {int((intraday_all['mfiv_flag'] == 'missing_F').sum()):,}")
    print(f"Total near_expiry rows:          {int((intraday_all['mfiv_flag'] == 'near_expiry').sum()):,}")
    print(f"Total no_valid_options rows:     {int((intraday_all['mfiv_flag'] == 'no_valid_options').sum()):,}")
    print(f"Elapsed time:                    {elapsed / 60:.2f} minutes")
    print()
    print(f"Intraday output:                 {intraday_output_file}")
    print(f"End-of-session output:           {eod_output_file}")
    print(f"Diagnostics output:              {diagnostics_output_file}")
    print(f"Daily truncation Appendix D:     {truncation_output_file}")

    # How the saturated-IV filter was applied.
    print()
    print("--- FILTER ON SATURATED IVs ---")

    if iv_at_bound_column_found:
        _sat = pd.to_numeric(
            intraday_all.get("n_saturated_iv_strikes_dropped", pd.Series(dtype=float)),
            errors="coerce",
        ).fillna(0)

        print(f"  column found:           {iv_at_bound_column_name}")
        print(f"  strikes dropped, total: {int(_sat.sum()):,}")
        print(f"  timestamps affected:    {int((_sat > 0).sum()):,} of {len(intraday_all):,}")
        print("  With the cut at +/- 5 per cent, strikes deep out of the money")
        print("  are already excluded, so a low count is expected.")
        print("  Measured on three sample days before this run: 0.4 per cent")
        print("  of the rows inside the 0.05 cut are saturated, and almost")
        print("  none inside the 0.02 cut. The filter is there for")
        print("  CONSISTENCY OF DEFINITION with the baseline, not for an expected effect:")
        print("  without it, the variant would differ from the baseline for two reasons")
        print("  instead of one, and a difference in the results could not be")
        print("  traced to its cause.")
    else:
        print("  WARNING: the saturated-IV flag column was NOT found")
        print("  in the input. The filter was NOT applied. The names looked for are:")
        print("  iv_at_bound, black76_iv_at_bound, iv_bound, black76_iv_bound,")
        print("  iv_saturated. This variant is therefore NOT comparable with the")
        print("  baseline MFIV as to which strikes are included.")
    print(f"Daily intraday folder:           {DAILY_INTRADAY_DIR}")
    print("=" * 120)

    print()
    print("End-of-session preview:")

    # First 20 end-of-session rows, as a quick look.
    preview_cols = [
        "quote_date",
        "quote_time",
        "tau",
        "F",
        "n_otm_strikes",
        "n_otm_put_strikes",
        "n_otm_call_strikes",
        "mfiv",
        "mfiv_put_only",
        "mfiv_call_only",
        "mfiv_put_share_of_full",
        "mfiv_call_share_of_full",
        "mfiv_tail_imbalance",
        "mfiv_flag",
    ]

    print(end_of_session[preview_cols].head(20).to_string(index=False))


def main():
    """Part 1, then the two part 2 variants."""
    mfiv_baseline()

    # Part 2: both variants always run, in this order; an error in one of them is reported at the
    # end.
    failed = []
    for log_moneyness_cutoff in LOG_MONEYNESS_VARIANTS:
        try:
            mfiv_logmoneyness(log_moneyness_cutoff)
        except Exception:
            traceback.print_exc()
            failed.append(str(log_moneyness_cutoff))

    if failed:
        raise SystemExit(f"Variants with errors or failed checks: {failed}")


if __name__ == "__main__":
    main()
