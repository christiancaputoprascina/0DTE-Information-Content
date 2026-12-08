"""Step 09: the Appendix A checks on the per-contract files with the Black '76 IV and greeks.

Part 1: open interest constant within the day for every 0DTE contract, plus integrity checks.
Part 2: Black '76 IV, delta and gamma against the vendor's fields near the money.
Part 3: a full pass over the 250 files (vendor fields, tau, r * tau, call and put gamma, zero
asks, strike spacing) and a comparison with the numbers printed in the thesis.

Input:  CBOE/Data/02_black76_iv_greeks/ (daily files and the yearly report)
Output: CBOE/Data/09_appendix_a_checks/
"""

import glob
import os
import re
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from common import DATA_DIR, EARLY_CLOSE_DATES, YEAR, output_dir, path, require

OUTPUT_DIR = output_dir("09_appendix_a_checks")

# Daily per-contract files of 02_Black76_IV_greeks.py: 250 expected.
B76_DIR = DATA_DIR / "02_black76_iv_greeks"
B76_FILE_RE = re.compile(r"^02_0DTE_(\d{4})_(\d{2})_(\d{2})_black76_365\.csv$")
EXPECTED_DAYS = 250


# Part 1: open interest constant within the day.
#
# Under the Cboe DataShop specification the open interest is the one at the start of the day (OCC).
# A contract (expiration, strike, option_type) varies if it has more than one distinct
# open_interest value, counting a missing value as a value. The integrity checks do not enter the
# verdict.
OUT_OI_BY_DAY = "09_oi_constancy_by_day_2025.csv"  # one row per day
OUT_OI_SUMMARY = "09_oi_constancy_summary_2025.csv"  # one row, with the verdict

# Columns read, and the key of a contract.
COLS = ["quote_date", "quote_time", "root", "expiration", "strike",
        "option_type", "open_interest"]
KEY = ["expiration", "strike", "option_type"]


def check_day(path, day):
    """Open interest checks on one daily file: the contracts whose open interest takes more than
    one value during the day (a missing value counts as a value), with an example, plus the counts
    of rows, minutes and contracts, missing or non-numeric open interest, duplicate rows, and
    whether dates, expirations and roots are as expected.
    """
    df = pd.read_csv(path, usecols=COLS,
                     dtype={"quote_date": str, "quote_time": str, "root": str,
                            "expiration": str, "option_type": str,
                            "open_interest": str})
    # Open interest as a number, counting the missing and non-numeric values; dates as YYYY-MM-DD.
    raw_oi = df["open_interest"]
    oi = pd.to_numeric(raw_oi, errors="coerce")
    n_missing = int(raw_oi.isna().sum())
    n_nonnumeric = int((oi.isna() & raw_oi.notna()).sum())
    df["open_interest"] = oi
    df["expiration"] = pd.to_datetime(df["expiration"]).dt.strftime("%Y-%m-%d")
    qd = pd.to_datetime(df["quote_date"]).dt.strftime("%Y-%m-%d")

    # Distinct open interest values per contract, with an example of a contract where it varies.
    nun = df.groupby(KEY, dropna=False)["open_interest"].nunique(dropna=False)
    varying = nun[nun > 1]
    example = ""
    if len(varying) > 0:
        e, k, t = varying.index[0]
        sel = (df["expiration"] == e) & (df["strike"] == k) & (df["option_type"] == t)
        vals = df.loc[sel, "open_interest"].drop_duplicates().tolist()[:6]
        example = f"{e} {k} {t}: {vals}"

    return dict(
        quote_date=day,
        n_rows=len(df),
        n_minutes=int(df["quote_time"].nunique()),
        n_contracts=int(len(nun)),
        n_contracts_oi_varying=int(len(varying)),
        max_distinct_oi_per_contract=int(nun.max()) if len(nun) else 0,
        n_rows_oi_missing=n_missing,
        n_rows_oi_nonnumeric=n_nonnumeric,
        n_duplicate_rows=int(df.duplicated(subset=["quote_time"] + KEY).sum()),
        quote_date_matches_file=bool((qd == day).all()),
        expiration_equals_quote_date=bool((df["expiration"] == day).all()),
        root_values="|".join(sorted(df["root"].dropna().unique())),
        example_varying_contract=example,
    )


def oi_constancy_check():
    """Part 1: check_day on every daily file. Writes one row per day and a one-row summary with the
    verdict, and prints both.
    """
    t0 = time.time()
    # Daily files whose name matches the pattern; the others are listed and ignored.
    names = sorted(os.path.basename(p) for p in glob.glob(os.path.join(B76_DIR, "02_0DTE_*.csv")))
    matched = [(n, B76_FILE_RE.match(n)) for n in names]
    files = [(n, m) for n, m in matched if m]
    skipped = [n for n, m in matched if not m]
    print(f"Folder: {B76_DIR}")
    print(f"Files found: {len(files)} (expected {EXPECTED_DAYS}); "
          f"02_0DTE_* files with a name not recognised, ignored: {len(skipped)}")
    for n in skipped:
        print("  ignored:", n)

    # One row per day, with a progress line.
    rows = []
    for i, (name, m) in enumerate(files, 1):
        day = f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
        r = check_day(os.path.join(B76_DIR, name), day)
        rows.append(r)
        flag = "" if r["n_contracts_oi_varying"] == 0 else "   <-- OI VARIES"
        print(f"[{i:3d}/{len(files)}] {day}  contracts {r['n_contracts']:5d}  "
              f"OI varying {r['n_contracts_oi_varying']:4d}{flag}")

    by_day = pd.DataFrame(rows)
    by_day.to_csv(OUTPUT_DIR / OUT_OI_BY_DAY, index=False)

    # Summary of the year: totals, integrity checks, and the verdict (250 days and no contract
    # whose open interest varies).
    n_days = len(by_day)
    tot_var = int(by_day["n_contracts_oi_varying"].sum()) if n_days else 0
    days_var = int((by_day["n_contracts_oi_varying"] > 0).sum()) if n_days else 0
    roots = sorted(set("|".join(by_day["root_values"]).split("|"))) if n_days else []
    integrity = {
        "all_quote_dates_match_file": bool(by_day["quote_date_matches_file"].all()) if n_days else False,
        "all_expirations_equal_quote_date": bool(by_day["expiration_equals_quote_date"].all()) if n_days else False,
        "roots_found": "|".join(r for r in roots if r),
        "total_rows_oi_missing": int(by_day["n_rows_oi_missing"].sum()) if n_days else 0,
        "total_rows_oi_nonnumeric": int(by_day["n_rows_oi_nonnumeric"].sum()) if n_days else 0,
        "total_duplicate_rows": int(by_day["n_duplicate_rows"].sum()) if n_days else 0,
    }
    verified = (n_days == EXPECTED_DAYS) and (tot_var == 0)
    summary = dict(
        n_days_expected=EXPECTED_DAYS,
        n_days_checked=n_days,
        n_contract_days_checked=int(by_day["n_contracts"].sum()) if n_days else 0,
        n_rows_checked=int(by_day["n_rows"].sum()) if n_days else 0,
        n_days_with_varying_oi=days_var,
        n_contract_days_with_varying_oi=tot_var,
        **integrity,
        oi_constant_within_day_verified=verified,
        elapsed_minutes=round((time.time() - t0) / 60, 2),
    )
    pd.DataFrame([summary]).to_csv(OUTPUT_DIR / OUT_OI_SUMMARY, index=False)

    # Print the summary, the verdict, and a warning if an integrity check is not clean.
    print("\n=== SUMMARY ===")
    for k, v in summary.items():
        print(f"{k}: {v}")
    print("\nVERDICT:", "OPEN INTEREST CONSTANT WITHIN THE DAY FOR EVERY CONTRACT ON EVERY DAY"
          if verified else f"NOT VERIFIED: see {OUT_OI_BY_DAY}")
    if not (integrity["all_quote_dates_match_file"] and integrity["all_expirations_equal_quote_date"]
            and integrity["roots_found"] == "SPXW" and integrity["total_rows_oi_missing"] == 0
            and integrity["total_rows_oi_nonnumeric"] == 0 and integrity["total_duplicate_rows"] == 0):
        print("WARNING: at least one integrity check is not clean; see the summary.")
    print(f"Output in: {OUTPUT_DIR}")


# Part 2: Black '76 IV, delta and gamma against the vendor, near the money.
#
# Absolute, relative and signed errors by band of |log-moneyness|. The relative errors matter
# because the level of the IV changes by a factor of three over the sample. Only rows with
# black76_validation_usable_365 == 1 (OTM, IV converged and not at the bound).
OUT_VALIDATION_SUMMARY = "09_validation_ATM_summary.csv"
OUT_VALIDATION_POOLED = "09_validation_ATM_pooled.csv"

# In the names of the daily files the date (YYYY_MM_DD) comes right after the prefix.
INPUT_FILE_PREFIX = "02_0DTE_"

# Bands of |log-moneyness|: the middle one is the main definition of ATM, the other two show how
# the agreement changes away from the money.
MONEYNESS_BANDS = {
    "tight_0.01": 0.01,
    "atm_0.02": 0.02,
    "wide_0.05": 0.05,
}

HEADLINE_BAND = "atm_0.02"

# The forward must come from at least this many put-call pairs.
MIN_F_PAIR_COUNT = 3

# The vendor rounds gamma to four decimals: with an error uniform in +-5e-05, the mean absolute gap
# from rounding alone is 2.5e-05, the floor against which the gamma MAE is compared.
VENDOR_GAMMA_ROUNDING = 1e-4
GAMMA_ROUNDING_FLOOR = VENDOR_GAMMA_ROUNDING / 4.0


def validation_atm():
    """Part 2: Black '76 IV, delta and gamma against the vendor's values for each day, by band of
    |log-moneyness|, as absolute, relative and signed errors. Writes the daily figures and, for the
    main band, all the rows pooled, then prints a summary with the gamma rounding floor.
    """
    output_file = OUTPUT_DIR / OUT_VALIDATION_SUMMARY
    output_file_pooled = OUTPUT_DIR / OUT_VALIDATION_POOLED

    files = sorted(B76_DIR.glob(f"{INPUT_FILE_PREFIX}*_black76_365.csv"))

    if not files:
        raise FileNotFoundError(f"No files found in {B76_DIR}")

    print("=" * 78)
    print("ATM VALIDATION vs VENDOR")
    print("=" * 78)
    print(f"Input folder:  {B76_DIR}")
    print(f"Output:        {output_file.name}, {output_file_pooled.name}")
    print(f"Files:         {len(files)}")
    print(f"Bands:         {MONEYNESS_BANDS}")
    print(f"Gamma floor:   {GAMMA_ROUNDING_FLOOR:.2e} (vendor rounds to {VENDOR_GAMMA_ROUNDING})")
    print("=" * 78)

    # Columns needed: the usable flag, log-moneyness, the number of put-call pairs, and IV, delta
    # and gamma from both sources.
    required_columns = [
        "black76_validation_usable_365",
        "black76_log_moneyness_365",
        "black76_F_pair_count_365",
        "black76_implied_volatility_365",
        "implied_volatility",
        "black76_delta_365",
        "delta",
        "black76_gamma_365",
        "gamma",
    ]

    results = []
    pooled_chunks = []

    # Day by day. A file without these columns is reported and skipped.
    for index, f in enumerate(files, start=1):
        df = pd.read_csv(f, dtype=str, keep_default_na=False)

        missing_columns = [c for c in required_columns if c not in df.columns]

        if missing_columns:
            print(f"  WARNING - {f.name}: missing {missing_columns}, skipped")
            results.append({
                "file": f.name,
                "status": "missing_columns",
                "missing_columns": ";".join(missing_columns),
            })
            continue

        for col in required_columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        # Usable rows with a forward from at least three pairs.
        base = df[
            (df["black76_validation_usable_365"] == 1)
            & (df["black76_F_pair_count_365"] >= MIN_F_PAIR_COUNT)
            & df["black76_log_moneyness_365"].notna()
        ].copy()

        row = {
            "file": f.name,
            "quote_date": f.name[len(INPUT_FILE_PREFIX):len(INPUT_FILE_PREFIX) + 10].replace("_", "-"),
            "status": "ok",
            "missing_columns": "",
        }

        # Errors in each band: mean absolute, median relative and mean signed, with the median
        # level of the IV and of gamma. The rows of the main band are also kept for the pooled
        # figures.
        for band_name, threshold in MONEYNESS_BANDS.items():
            sub = base[base["black76_log_moneyness_365"].abs() < threshold]

            n = len(sub)
            row[f"n_{band_name}"] = n

            if n == 0:
                for stat in ["mae_iv", "mre_iv", "bias_iv", "iv_level",
                             "mae_delta", "bias_delta",
                             "mae_gamma", "mre_gamma", "gamma_level"]:
                    row[f"{stat}_{band_name}"] = np.nan
                continue

            d_iv = sub["black76_implied_volatility_365"] - sub["implied_volatility"]
            d_de = sub["black76_delta_365"] - sub["delta"]
            d_ga = sub["black76_gamma_365"] - sub["gamma"]

            row[f"mae_iv_{band_name}"] = float(d_iv.abs().mean())
            row[f"mre_iv_{band_name}"] = float(
                (d_iv.abs() / sub["implied_volatility"]).median()
            )
            row[f"bias_iv_{band_name}"] = float(d_iv.mean())
            row[f"iv_level_{band_name}"] = float(sub["implied_volatility"].median())

            row[f"mae_delta_{band_name}"] = float(d_de.abs().mean())
            row[f"bias_delta_{band_name}"] = float(d_de.mean())

            row[f"mae_gamma_{band_name}"] = float(d_ga.abs().mean())
            row[f"mre_gamma_{band_name}"] = float(
                (d_ga.abs() / sub["gamma"]).median()
            )
            row[f"gamma_level_{band_name}"] = float(sub["gamma"].median())

            if band_name == HEADLINE_BAND:
                pooled_chunks.append(pd.DataFrame({
                    "quote_date": row["quote_date"],
                    "log_moneyness": sub["black76_log_moneyness_365"].to_numpy(),
                    "iv_own": sub["black76_implied_volatility_365"].to_numpy(),
                    "iv_vendor": sub["implied_volatility"].to_numpy(),
                    "delta_own": sub["black76_delta_365"].to_numpy(),
                    "delta_vendor": sub["delta"].to_numpy(),
                    "gamma_own": sub["black76_gamma_365"].to_numpy(),
                    "gamma_vendor": sub["gamma"].to_numpy(),
                }))

        results.append(row)

        # Progress line for the main band.
        h = HEADLINE_BAND
        print(
            f"[{index:3d}/{len(files)}] {row['quote_date']} | "
            f"n={row.get(f'n_{h}', 0):5,} | "
            f"MAE_IV={row.get(f'mae_iv_{h}', np.nan):.5f} | "
            f"rel={100 * row.get(f'mre_iv_{h}', np.nan):5.2f}% | "
            f"bias={row.get(f'bias_iv_{h}', np.nan):+.5f} | "
            f"MAE_g={row.get(f'mae_gamma_{h}', np.nan):.2e}",
            flush=True
        )

    # Write the daily figures and the pooled rows.
    out = pd.DataFrame(results)
    out.to_csv(output_file, index=False)

    pooled = pd.concat(pooled_chunks, ignore_index=True) if pooled_chunks else pd.DataFrame()

    if not pooled.empty:
        pooled.to_csv(output_file_pooled, index=False)

    # Summary: the mean of the daily figures by band, then the pooled figures of the main band, the
    # gamma MAE against the rounding floor, and the share of ATM rows within 1, 2 and 5 per cent.
    valid = out[out["status"] == "ok"].copy()

    print()
    print("=" * 78)
    print("SUMMARY")
    print("=" * 78)
    print(f"Files processed:  {len(out)}")
    print(f"Days with data:   {int((valid.get(f'n_{HEADLINE_BAND}', pd.Series(dtype=float)) > 0).sum())}")
    print(f"Skipped:          {int((out['status'] != 'ok').sum())}")

    print()
    print("PER BAND, unweighted mean of daily figures")
    print("-" * 78)
    print(f"{'band':<12} {'n tot':>10} {'MAE IV':>10} {'rel IV':>8} {'bias IV':>10} "
          f"{'IV lvl':>8} {'MAE gam':>10} {'rel gam':>8}")

    for band_name in MONEYNESS_BANDS:
        if f"n_{band_name}" not in valid.columns:
            continue
        ntot = int(valid[f"n_{band_name}"].sum())
        print(
            f"{band_name:<12} {ntot:>10,} "
            f"{valid[f'mae_iv_{band_name}'].mean():>10.5f} "
            f"{100 * valid[f'mre_iv_{band_name}'].mean():>7.2f}% "
            f"{valid[f'bias_iv_{band_name}'].mean():>+10.5f} "
            f"{valid[f'iv_level_{band_name}'].median():>8.4f} "
            f"{valid[f'mae_gamma_{band_name}'].mean():>10.2e} "
            f"{100 * valid[f'mre_gamma_{band_name}'].mean():>7.2f}%"
        )

    if not pooled.empty:
        d_iv = pooled["iv_own"] - pooled["iv_vendor"]
        d_de = pooled["delta_own"] - pooled["delta_vendor"]
        d_ga = pooled["gamma_own"] - pooled["gamma_vendor"]

        print()
        print(f"POOLED over all rows in band {HEADLINE_BAND} (n = {len(pooled):,})")
        print("-" * 78)
        print(f"IV     MAE {d_iv.abs().mean():.6f} | "
              f"median rel {100 * (d_iv.abs() / pooled['iv_vendor']).median():.2f}% | "
              f"p95 rel {100 * (d_iv.abs() / pooled['iv_vendor']).quantile(.95):.2f}% | "
              f"bias {d_iv.mean():+.6f} | corr {pooled['iv_own'].corr(pooled['iv_vendor']):.6f}")
        print(f"Delta  MAE {d_de.abs().mean():.6f} | "
              f"bias {d_de.mean():+.6f} | corr {pooled['delta_own'].corr(pooled['delta_vendor']):.6f}")
        print(f"Gamma  MAE {d_ga.abs().mean():.3e} | "
              f"median rel {100 * (d_ga.abs() / pooled['gamma_vendor']).median():.2f}% | "
              f"bias {d_ga.mean():+.3e} | corr {pooled['gamma_own'].corr(pooled['gamma_vendor']):.6f}")
        print()
        print(f"Gamma rounding floor: {GAMMA_ROUNDING_FLOOR:.3e}. "
              f"Measured MAE is {d_ga.abs().mean() / GAMMA_ROUNDING_FLOOR:.2f}x the floor.")
        print("If that ratio is near 1, the gamma discrepancy is quantisation and")
        print("nothing else. If it is well above 1, part of it is real disagreement.")

        print()
        print("Expected: agreement within 1 to 2 per cent on liquid ATM strikes.")
        rel = 100 * (d_iv.abs() / pooled["iv_vendor"])
        print(f"  share of ATM rows within 1%: {100 * (rel < 1).mean():.1f}%")
        print(f"  share within 2%:             {100 * (rel < 2).mean():.1f}%")
        print(f"  share within 5%:             {100 * (rel < 5).mean():.1f}%")

    print()
    print(f"Saved: {output_file}")
    if not pooled.empty:
        print(f"Saved: {output_file_pooled}")
    print("=" * 78)


# Part 3: full pass, comparison with the vendor and with the numbers of the thesis.
#
# The 250 files are read one day at a time (duckdb, only the columns needed), together with the
# yearly report of 02_Black76_IV_greeks.py, and the results are compared with the numbers in the
# thesis.
#
# Validation set: black76_validation_usable_365 == 1 (solver success, OTM, IV converged and not at
# the bound, at least 5 minutes to expiry, valid vendor IV, delta and gamma), quotes with bid = 0
# included. The flag is rebuilt from its parts and must match the stored one.
#
# The MAEs in the thesis are the unweighted mean of the 250 daily MAEs; the pooled mean is reported
# too. The |z| bands use the Black '76 volatility of the strike itself, because the interpolated
# ATM IV is not available row by row.
#
# The zero-ask quotes are used by 11_MFIV_diagnostics.py, the strike spacing near the forward by
# 10_Surface_descriptives.py.
REPORT_B76 = ("02_black76_iv_greeks", "02_black76_365_report_2025_ALL.csv")
SUMMARY_OI = ("09_appendix_a_checks", OUT_OI_SUMMARY)  # from part 1

# Output files of part 3.
OUT_BY_DAY = "09_vendor_validation_by_day_2025.csv"
OUT_SUMMARY = "09_vendor_validation_summary_2025.csv"
OUT_BUCKET = "09_vendor_validation_by_bucket_2025.csv"
OUT_ZERO_ASK = "09_zero_ask_quotes_2025.csv"
OUT_SPACING = "09_strike_spacing_near_forward_2025.csv"
OUT_CHECK = "09_thesis_check.csv"

# Early closes, and the day of the call and put gamma check.
EARLY_CLOSES = set(EARLY_CLOSE_DATES)
GAMMA_CHECK_DAY = "2025-12-22"

MINUTES_PER_YEAR = 365 * 24 * 60
ROUNDING_TOL = 1e-6  # tolerance on gamma * 1e4 - round(.)
GAMMA_CP_TOL = 1e-12  # threshold for "identical" (machine precision)
NEARLY_EVERY_SHARE = 0.95  # "nearly every session" = at least 95%

# The 38 grid times, and the number of strikes on each side of the forward used for the spacing.
GRID_TIMES = [f"{h:02d}:{m:02d}:00" for h in range(9, 16) for m in range(0, 60, 10)
              if "09:40" <= f"{h:02d}:{m:02d}" <= "15:50"]
N_NEAR_STRIKES_PER_SIDE = 4

# Bands of |log-moneyness| and of |z| for the errors by band.
ABS_K_BINS = [0.0, 0.005, 0.01, 0.02, 0.05, np.inf]
ABS_K_LABELS = ["[0,0.005)", "[0.005,0.01)", "[0.01,0.02)", "[0.02,0.05)", ">=0.05"]
ABS_Z_BINS = [0.0, 0.5, 1.0, 2.0, 3.0, np.inf]
ABS_Z_LABELS = ["[0,0.5)", "[0.5,1)", "[1,2)", "[2,3)", ">=3"]

# Columns read with duckdb, and their types.
COLUMNS = {
    "quote_date": "VARCHAR",
    "quote_time": "VARCHAR",
    "expiration_time": "VARCHAR",
    "strike": "DOUBLE",
    "option_type": "VARCHAR",
    "bid": "DOUBLE",
    "ask": "DOUBLE",
    "implied_volatility": "DOUBLE",
    "delta": "DOUBLE",
    "gamma": "DOUBLE",
    "black76_r": "DOUBLE",
    "black76_T_365": "DOUBLE",
    "black76_F_365": "DOUBLE",
    "black76_log_moneyness_365": "DOUBLE",
    "black76_implied_volatility_365": "DOUBLE",
    "black76_gamma_365": "DOUBLE",
    "black76_is_otm_365": "DOUBLE",
    "black76_iv_converged_365": "DOUBLE",
    "black76_iv_at_bound_365": "DOUBLE",
    "black76_near_expiry_flag_365": "DOUBLE",
    "black76_solver_success_365": "DOUBLE",
    "black76_validation_usable_365": "DOUBLE",
}

# Values as printed in the thesis.
THESIS = {
    "tau_0931_regular_min": 389,
    "tau_0931_regular_years": 7.4e-4,
    "tau_0931_early_min": 209,
    "r_tau_bound": 3.4e-5,
    "n_rows": 48593820,
    "n_contract_days": 125458,
    "no_solution_share_pct": 9.7,
    "mae_iv": 0.0034,
    "mae_gamma": 7.1e-5,
    "corr_iv": 0.9999,
}


class CheckFailed(Exception):
    """Raised when a figure of part 3 does not match its source."""
    pass


def moments(x: np.ndarray, y: np.ndarray) -> dict:
    """Centred moments of one day (n, means, sums of squares and of cross-products), to be combined
    in a stable way (Chan et al.).
    """
    n = len(x)
    if n == 0:
        return {"n": 0, "mx": 0.0, "my": 0.0, "sxx": 0.0, "syy": 0.0, "sxy": 0.0}
    mx, my = float(x.mean()), float(y.mean())
    dx, dy = x - mx, y - my
    return {"n": n, "mx": mx, "my": my, "sxx": float(dx @ dx),
            "syy": float(dy @ dy), "sxy": float(dx @ dy)}


def combine(a: dict, b: dict) -> dict:
    """Moments of two groups merged into those of their union (Chan et al.'s pairwise formula)."""
    if a["n"] == 0:
        return dict(b)
    if b["n"] == 0:
        return dict(a)
    n = a["n"] + b["n"]
    dx, dy = b["mx"] - a["mx"], b["my"] - a["my"]
    f = a["n"] * b["n"] / n
    return {"n": n,
            "mx": a["mx"] + dx * b["n"] / n,
            "my": a["my"] + dy * b["n"] / n,
            "sxx": a["sxx"] + b["sxx"] + dx * dx * f,
            "syy": a["syy"] + b["syy"] + dy * dy * f,
            "sxy": a["sxy"] + b["sxy"] + dx * dy * f}


def corr_of(m: dict) -> float:
    """Pearson correlation from the moments; NaN with fewer than two rows or no spread."""
    if m["n"] < 2 or m["sxx"] <= 0 or m["syy"] <= 0:
        return np.nan
    return m["sxy"] / np.sqrt(m["sxx"] * m["syy"])


def minutes_to_hhmm(t: str) -> str:
    """HH:MM part of a HH:MM:SS time."""
    return t[:5] if isinstance(t, str) else ""


def round_sig(x: float, sig: int) -> float:
    """x rounded to sig significant figures."""
    if not np.isfinite(x) or x == 0:
        return x
    return float(f"{x:.{sig}g}")


def load_day(con, f: Path) -> pd.DataFrame:
    """One daily file read with duckdb: only the columns in COLUMNS, with their types."""
    types = ", ".join(f"'{c}': '{t}'" for c, t in COLUMNS.items())
    cols = ", ".join(COLUMNS)
    q = (f"SELECT {cols} FROM read_csv('{f.as_posix()}', header=true, "
         f"auto_detect=true, types={{{types}}})")
    return con.execute(q).df()


def vendor_validation_full_pass():
    """Part 3: one pass over the 250 daily files. For each day it checks the rows and counters
    against the step 02 report, rebuilds the validation set, and collects the IV and gamma errors
    against the vendor (all rows, rows with bid > 0, and by band of |k| and |z|), the call and put
    gamma at the same strike, the vendor's rounding, tau and r * tau, the zero asks and the strike
    spacing near the forward. It then writes the daily table, the summary, the bands, the zero
    asks, the spacing and the check against the thesis, and prints them.
    """
    print("=" * 140)
    print("PART 3: VENDOR VALIDATION FULL PASS: Black '76 against the vendor, tau, r*tau, "
          "call/put gamma, zero asks")
    print("=" * 140)

    # Inputs: the step 02 report and the summary of part 1.
    for p in (path(REPORT_B76), path(SUMMARY_OI)):
        require(p)

    # The 250 daily files of the year.
    files = []
    for f in sorted(B76_DIR.iterdir()):
        m = B76_FILE_RE.match(f.name)
        if m and m.group(1) == str(YEAR):
            files.append((f"{m.group(1)}-{m.group(2)}-{m.group(3)}", f))
    if len(files) != EXPECTED_DAYS:
        raise CheckFailed(f"{len(files)} daily files in {B76_DIR}, expected {EXPECTED_DAYS}")

    # The step 02 report, one row per day, must cover the same days as the files.
    rep = pd.read_csv(path(REPORT_B76))
    rep["quote_date"] = rep["input_file"].str.extract(r"(\d{4})_(\d{2})_(\d{2})").agg("-".join, axis=1)
    rep = rep.set_index("quote_date")
    if len(rep) != EXPECTED_DAYS or set(rep.index) != {d for d, _ in files}:
        raise CheckFailed("the step 02 report does not cover the same 250 days as the files")

    s19 = pd.read_csv(path(SUMMARY_OI)).iloc[0]  # summary of part 1

    # duckdb with two threads and at most 1 GB of memory.
    con = duckdb.connect()
    con.execute("SET threads=2")
    con.execute("SET memory_limit='1GB'")

    # Day-by-day pass. The moments for the correlations and the sums of the absolute errors are
    # accumulated over the year.
    day_rows, zero_ask_parts, spacing_rows = [], [], []
    bucket_acc = {}
    pool_all = {"n": 0, "mx": 0.0, "my": 0.0, "sxx": 0.0, "syy": 0.0, "sxy": 0.0}
    pool_bid = dict(pool_all)
    sum_abs_iv = sum_abs_g = 0.0
    sum_abs_iv_b = sum_abs_g_b = 0.0
    gamma_cp_check_day = None
    t0 = time.time()

    for i, (qd, f) in enumerate(files, start=1):
        d = load_day(con, f)
        n_file = len(d)

        # Integrity: rows and counters as in the step 02 report.
        r = rep.loc[qd]
        if n_file != int(r["rows"]):
            raise CheckFailed(f"{qd}: {n_file} rows in the file, {int(r['rows'])} in the step 02 report")
        n_bound = int((d["black76_iv_at_bound_365"] == 1).sum())
        n_noconv = int((d["black76_iv_converged_365"] == 0).sum())
        if n_bound != int(r["iv_at_bound_rows_365"]) or n_noconv != int(r["iv_not_converged_rows_365"]):
            raise CheckFailed(f"{qd}: rows at the bound / not converged differ from the step 02 report")
        if not (d["quote_date"] == qd).all():
            raise CheckFailed(f"{qd}: quote_date does not match the file name")

        # Validation set: rebuilt from its parts and compared with the step 02 flag.
        iv_v, de_v, g_v = d["implied_volatility"], d["delta"], d["gamma"]
        rebuilt = ((d["black76_solver_success_365"] == 1) & (d["black76_is_otm_365"] == 1)
                   & (d["black76_iv_converged_365"] == 1) & (d["black76_iv_at_bound_365"] == 0)
                   & (d["black76_near_expiry_flag_365"] == 0)
                   & np.isfinite(iv_v) & (iv_v > 0) & np.isfinite(de_v)
                   & np.isfinite(g_v) & (g_v > 0))
        flag = d["black76_validation_usable_365"] == 1
        if int((rebuilt != flag).sum()) != 0:
            raise CheckFailed(f"{qd}: the rebuilt validation set differs from the step 02 flag "
                              f"on {int((rebuilt != flag).sum())} rows")
        # IV and gamma of the validation set from both sources, and whether the bid is positive.
        v = d[flag]
        x = v["black76_implied_volatility_365"].to_numpy(float)
        y = v["implied_volatility"].to_numpy(float)
        gx = v["black76_gamma_365"].to_numpy(float)
        gy = v["gamma"].to_numpy(float)
        bidpos = (v["bid"].to_numpy(float) > 0)
        div, dg = x - y, gx - gy

        # Accumulate the moments and the absolute errors, over all rows and over the rows with bid
        # > 0.
        m_all = moments(x, y)
        m_bid = moments(x[bidpos], y[bidpos])
        pool_all = combine(pool_all, m_all)
        pool_bid = combine(pool_bid, m_bid)
        sum_abs_iv += float(np.abs(div).sum())
        sum_abs_g += float(np.abs(dg).sum())
        sum_abs_iv_b += float(np.abs(div[bidpos]).sum())
        sum_abs_g_b += float(np.abs(dg[bidpos]).sum())

        # The daily MAEs must match the ones in the step 02 report.
        mae_iv = float(np.abs(div).mean()) if len(div) else np.nan
        mae_g = float(np.abs(dg).mean()) if len(dg) else np.nan
        if abs(mae_iv - float(r["mean_abs_iv_error_vs_cboe_365"])) > 1e-12 or \
           abs(mae_g - float(r["mean_abs_gamma_error_vs_cboe_365"])) > 1e-15:
            raise CheckFailed(f"{qd}: the daily MAE differs from the one in the step 02 report")

        # Bands of |k| and of |z_own|, with |z_own| = |k| / (IV x sqrt(tau)) from the strike's own
        # Black '76 IV. The sums by band are accumulated over the year.
        absk = np.abs(v["black76_log_moneyness_365"].to_numpy(float))
        absz = absk / (x * np.sqrt(v["black76_T_365"].to_numpy(float)))
        for btype, vals, bins, labels in (("abs_k", absk, ABS_K_BINS, ABS_K_LABELS),
                                          ("abs_z_own", absz, ABS_Z_BINS, ABS_Z_LABELS)):
            cat = pd.cut(vals, bins=bins, labels=labels, right=False)
            tmp = pd.DataFrame({"b": cat, "aiv": np.abs(div), "ag": np.abs(dg),
                                "riv": np.abs(div) / y, "rg": np.abs(dg) / gy, "siv": div})
            agg = tmp.groupby("b", observed=False).agg(n=("aiv", "size"), aiv=("aiv", "sum"),
                                                       ag=("ag", "sum"), riv=("riv", "sum"),
                                                       rg=("rg", "sum"), siv=("siv", "sum"))
            for lab, row in agg.iterrows():
                key = (btype, str(lab))
                acc = bucket_acc.setdefault(key, np.zeros(6))
                acc += row[["n", "aiv", "ag", "riv", "rg", "siv"]].to_numpy(float)

        # Black '76 gamma of the call and of the put at the same strike and minute: they should be
        # identical.
        gc = d.loc[d["option_type"] == "C", ["quote_time", "strike", "black76_gamma_365"]]
        gp = d.loc[d["option_type"] == "P", ["quote_time", "strike", "black76_gamma_365"]]
        cp = gc.merge(gp, on=["quote_time", "strike"], suffixes=("_c", "_p"))
        both = cp.dropna(subset=["black76_gamma_365_c", "black76_gamma_365_p"])
        cp_diff = (both["black76_gamma_365_c"] - both["black76_gamma_365_p"]).abs()
        cp_max = float(cp_diff.max()) if len(cp_diff) else np.nan
        cp_n_above = int((cp_diff > GAMMA_CP_TOL).sum())
        if qd == GAMMA_CHECK_DAY:
            gamma_cp_check_day = {"pairs": len(cp), "pairs_both_finite": len(both),
                                  "max_absdiff": cp_max, "n_above_tol": cp_n_above}

        # Rounding of the vendor's gamma: how many finite values are multiples of 1e-4.
        gfin = d["gamma"].to_numpy(float)
        gfin = gfin[np.isfinite(gfin)]
        n_mult = int((np.abs(gfin / VENDOR_GAMMA_ROUNDING - np.round(gfin / VENDOR_GAMMA_ROUNDING)) < ROUNDING_TOL).sum())

        # Times, tau and r * tau: one expiration time and one rate per session, tau at the first
        # quote, and the largest r * tau.
        qt = d["quote_time"].astype(str)
        first_q, last_q = qt.min(), qt.max()
        exp_times = sorted(d["expiration_time"].astype(str).unique())
        if len(exp_times) != 1:
            raise CheckFailed(f"{qd}: more than one expiration_time: {exp_times}")
        r_vals = d["black76_r"].dropna().unique()
        if len(r_vals) != 1:
            raise CheckFailed(f"{qd}: rate not constant during the session: {r_vals[:5]}")
        tau_first = float(d.loc[qt == first_q, "black76_T_365"].max())
        max_r_tau = float((d["black76_r"] * d["black76_T_365"]).max())

        # Zero asks: kept for 11_MFIV_diagnostics.py; their number must match the missing prices in
        # the step 02 report.
        za = d[(d["ask"].isna()) | (d["ask"] <= 0)]
        if len(za):
            zero_ask_parts.append(za[["quote_date", "quote_time", "strike", "option_type", "bid",
                                      "ask", "black76_is_otm_365", "black76_F_365"]].copy())
        if len(za) != int(r["missing_price_365"]):
            raise CheckFailed(f"{qd}: {len(za)} quotes with a zero ask, "
                              f"{int(r['missing_price_365'])} missing prices in the step 02 report")

        # Strike spacing near the forward at the grid times: the gaps between the four strikes on
        # each side of the forward.
        g = d[qt.isin(GRID_TIMES)]
        for gt, gg in g.groupby("quote_time"):
            F = gg["black76_F_365"].dropna()
            if F.empty:
                continue
            F = float(F.median())
            ks = np.sort(gg["strike"].unique())
            below = ks[ks <= F][-N_NEAR_STRIKES_PER_SIDE:]
            above = ks[ks > F][:N_NEAR_STRIKES_PER_SIDE]
            near = np.concatenate([below, above])
            gaps = np.diff(near)
            spacing_rows.append({"quote_date": qd, "grid_time": gt, "forward": F,
                                 "n_near_strikes": len(near),
                                 "gap_min": float(gaps.min()) if len(gaps) else np.nan,
                                 "gap_max": float(gaps.max()) if len(gaps) else np.nan})

        # One row per day.
        day_rows.append({
            "quote_date": qd,
            "is_early_close": int(exp_times[0] == "13:00:00"),
            "n_rows_file": n_file,
            "n_contracts": int(d[["strike", "option_type"]].drop_duplicates().shape[0]),
            "n_iv_at_bound": n_bound,
            "n_iv_not_converged": n_noconv,
            "n_valid": len(v),
            "share_valid_bid_zero": float((~bidpos).mean()) if len(v) else np.nan,
            "mae_iv": mae_iv,
            "mae_gamma": mae_g,
            "mean_signed_iv_diff": float(div.mean()) if len(div) else np.nan,
            "median_signed_iv_diff": float(np.median(div)) if len(div) else np.nan,
            "corr_iv": corr_of(m_all),
            "n_valid_bid_pos": int(bidpos.sum()),
            "mae_iv_bid_pos": float(np.abs(div[bidpos]).mean()) if bidpos.any() else np.nan,
            "mae_gamma_bid_pos": float(np.abs(dg[bidpos]).mean()) if bidpos.any() else np.nan,
            "corr_iv_bid_pos": corr_of(m_bid),
            "gamma_cp_pairs": len(cp),
            "gamma_cp_pairs_both_finite": len(both),
            "gamma_cp_max_absdiff": cp_max,
            "gamma_cp_n_above_tol": cp_n_above,
            "n_vendor_gamma_finite": len(gfin),
            "n_vendor_gamma_multiple_1e4": n_mult,
            "first_quote": first_q,
            "last_quote": last_q,
            "expiration_time": exp_times[0],
            "tau_first_quote_years": tau_first,
            "tau_first_quote_minutes": tau_first * MINUTES_PER_YEAR,
            "r_d": float(r_vals[0]),
            "max_r_tau": max_r_tau,
            "n_zero_ask": len(za),
        })

        # Progress every 25 days.
        if i % 25 == 0 or i == len(files):
            print(f"  [{i:3d}/{len(files)}] {qd}  {time.time() - t0:6.0f} s", flush=True)
        del d, v, g

    con.close()
    by_day = pd.DataFrame(day_rows)

    # Figures for the year: regular days and early closes, totals, shares, MAEs (mean of the daily
    # ones and pooled), correlations, and the call and put gamma.
    reg = by_day[by_day["is_early_close"] == 0]
    early = by_day[by_day["is_early_close"] == 1]
    early_dates = set(early["quote_date"])

    n_rows_total = int(by_day["n_rows_file"].sum())
    n_contract_days = int(by_day["n_contracts"].sum())
    share_bound = float(rep["iv_at_bound_rows_365"].sum() / rep["rows"].sum())
    share_noconv = float(rep["iv_not_converged_rows_365"].sum() / rep["rows"].sum())

    mae_iv_mdm = float(by_day["mae_iv"].mean())
    mae_g_mdm = float(by_day["mae_gamma"].mean())
    mae_iv_pool = sum_abs_iv / pool_all["n"]
    mae_g_pool = sum_abs_g / pool_all["n"]
    corr_pool = corr_of(pool_all)
    mae_iv_b_mdm = float(by_day["mae_iv_bid_pos"].mean())
    mae_g_b_mdm = float(by_day["mae_gamma_bid_pos"].mean())
    mae_iv_b_pool = sum_abs_iv_b / pool_bid["n"]
    mae_g_b_pool = sum_abs_g_b / pool_bid["n"]
    corr_b_pool = corr_of(pool_bid)
    share_bid_zero = 1.0 - pool_bid["n"] / pool_all["n"]
    n_neg_mean = int((by_day["mean_signed_iv_diff"] < 0).sum())
    n_neg_median = int((by_day["median_signed_iv_diff"] < 0).sum())
    share_mult = float(by_day["n_vendor_gamma_multiple_1e4"].sum() / by_day["n_vendor_gamma_finite"].sum())
    max_r_tau = float(by_day["max_r_tau"].max())
    day_max_r_tau = by_day.loc[by_day["max_r_tau"].idxmax(), "quote_date"]
    cp_max_all = float(by_day["gamma_cp_max_absdiff"].max())
    cp_n_above_all = int(by_day["gamma_cp_n_above_tol"].sum())

    # Errors by band over the year, in band order. The relative errors over all rows are the band
    # means weighted by the number of rows; near is the |z_own| < 0.5 band.
    bucket = []
    for (btype, lab), a in bucket_acc.items():
        n = a[0]
        bucket.append({"bucket_type": btype, "bucket": lab, "n_rows": int(n),
                       "share_rows": n / pool_all["n"],
                       "mae_iv": a[1] / n if n else np.nan,
                       "mae_gamma": a[2] / n if n else np.nan,
                       "mre_iv": a[3] / n if n else np.nan,
                       "mre_gamma": a[4] / n if n else np.nan,
                       "mean_signed_iv_diff": a[5] / n if n else np.nan})
    bucket = pd.DataFrame(bucket)
    order = {lab: j for j, lab in enumerate(ABS_K_LABELS + ABS_Z_LABELS)}
    bucket["_o"] = bucket["bucket"].map(order)
    bucket = bucket.sort_values(["bucket_type", "_o"]).drop(columns="_o")
    tot_rel_iv = float(bucket.loc[bucket["bucket_type"] == "abs_z_own", "mre_iv"].mul(
        bucket.loc[bucket["bucket_type"] == "abs_z_own", "n_rows"]).sum() / pool_all["n"])
    tot_rel_g = float(bucket.loc[bucket["bucket_type"] == "abs_z_own", "mre_gamma"].mul(
        bucket.loc[bucket["bucket_type"] == "abs_z_own", "n_rows"]).sum() / pool_all["n"])
    near = bucket[(bucket["bucket_type"] == "abs_z_own") & (bucket["bucket"] == "[0,0.5)")].iloc[0]

    # Zero asks: every quote, the minutes involved, and by day the minutes with a zero ask on an
    # OTM contract.
    zero_ask = (pd.concat(zero_ask_parts, ignore_index=True) if zero_ask_parts
                else pd.DataFrame(columns=["quote_date", "quote_time", "strike", "option_type",
                                           "bid", "ask", "black76_is_otm_365", "black76_F_365"]))
    zero_ask = zero_ask.rename(columns={"black76_is_otm_365": "is_otm", "black76_F_365": "forward"})
    zero_ask = zero_ask.sort_values(["quote_date", "quote_time", "strike", "option_type"]).reset_index(drop=True)
    za_minutes = zero_ask[["quote_date", "quote_time"]].drop_duplicates()
    za_otm = zero_ask[zero_ask["is_otm"] == 1]
    za_minutes_otm = za_otm[["quote_date", "quote_time"]].drop_duplicates()
    za_otm_days = "; ".join(f"{dd} {hhmm_min}-{hhmm_max} ({n} min)" for dd, hhmm_min, hhmm_max, n in
                            za_otm.groupby("quote_date")["quote_time"].agg(["min", "max", "nunique"])
                            .reset_index().itertuples(index=False))

    # Strike spacing, regular days only.
    spacing = pd.DataFrame(spacing_rows)
    sp_reg = spacing[~spacing["quote_date"].isin(EARLY_CLOSES)]

    # Summary table: one line per figure, with its definition.
    summary = [
        ("n_days", len(by_day), "giornate lette"),
        ("n_regular_days", len(reg), "sedute regolari (expiration_time 16:00)"),
        ("n_early_close_days", len(early), "chiusure anticipate (expiration_time 13:00)"),
        ("early_close_dates", ";".join(sorted(early_dates)), "date delle chiusure anticipate"),
        ("n_rows_total", n_rows_total, "righe dei 250 file (= rows del report di 02_black76_iv_greeks)"),
        ("n_rows_script19", int(s19["n_rows_checked"]), "righe secondo la parte 1"),
        ("n_contract_days", n_contract_days, "coppie (strike, tipo) distinte per giornata, sommate"),
        ("n_contract_days_script19", int(s19["n_contract_days_checked"]), "contratti-giorno secondo la parte 1"),
        ("share_iv_at_bound", share_bound, "somma iv_at_bound_rows_365 / somma rows (report di 02_black76_iv_greeks): 'no admissible solution'"),
        ("share_iv_not_converged", share_noconv, "somma iv_not_converged_rows_365 / somma rows (report di 02_black76_iv_greeks)"),
        ("n_valid", pool_all["n"], "righe del validation set (definizione nell'intestazione)"),
        ("share_valid_bid_zero", share_bid_zero, "quota del validation set con bid = 0"),
        ("mae_iv_mean_of_daily_means", mae_iv_mdm, "media non pesata delle 250 MAE IV giornaliere (cifra della tesi)"),
        ("mae_gamma_mean_of_daily_means", mae_g_mdm, "media non pesata delle 250 MAE gamma giornaliere (cifra della tesi)"),
        ("mae_iv_pooled", mae_iv_pool, "MAE IV su tutte le righe del validation set"),
        ("mae_gamma_pooled", mae_g_pool, "MAE gamma su tutte le righe del validation set"),
        ("corr_iv_pooled", corr_pool, "correlazione di Pearson IV Black '76 / vendor, tutte le righe"),
        ("corr_iv_daily_min", float(by_day["corr_iv"].min()), "correlazione giornaliera minima"),
        ("corr_iv_daily_median", float(by_day["corr_iv"].median()), "correlazione giornaliera mediana"),
        ("n_valid_bid_pos", pool_bid["n"], "righe del validation set con bid > 0"),
        ("mae_iv_bid_pos_mean_of_daily_means", mae_iv_b_mdm, "sottoinsieme bid > 0"),
        ("mae_gamma_bid_pos_mean_of_daily_means", mae_g_b_mdm, "sottoinsieme bid > 0"),
        ("mae_iv_bid_pos_pooled", mae_iv_b_pool, "sottoinsieme bid > 0"),
        ("mae_gamma_bid_pos_pooled", mae_g_b_pool, "sottoinsieme bid > 0"),
        ("corr_iv_bid_pos_pooled", corr_b_pool, "sottoinsieme bid > 0"),
        ("n_days_mean_signed_iv_diff_negative", n_neg_mean, "sedute con media di (IV propria - IV vendor) < 0"),
        ("n_days_median_signed_iv_diff_negative", n_neg_median, "sedute con mediana di (IV propria - IV vendor) < 0"),
        ("mre_iv_pooled", tot_rel_iv, "media di |dIV| / IV vendor, tutte le righe"),
        ("mre_gamma_pooled", tot_rel_g, "media di |dGamma| / gamma vendor, tutte le righe"),
        ("gamma_rounding_floor", GAMMA_ROUNDING_FLOOR, "errore atteso dal solo arrotondamento a 1e-4 (parte 2)"),
        ("share_vendor_gamma_multiple_1e4", share_mult, "quota dei gamma del vendor (finiti, tutte le righe) multipli di 1e-4"),
        ("gamma_cp_pairs_2025_12_22", gamma_cp_check_day["pairs"], "coppie call/put allo stesso strike-minuto, 22 dicembre"),
        ("gamma_cp_pairs_both_finite_2025_12_22", gamma_cp_check_day["pairs_both_finite"], "di cui con entrambi i gamma definiti"),
        ("gamma_cp_max_absdiff_2025_12_22", gamma_cp_check_day["max_absdiff"], "max |Gamma_C - Gamma_P|, 22 dicembre"),
        ("gamma_cp_n_above_tol_2025_12_22", gamma_cp_check_day["n_above_tol"], f"coppie con differenza > {GAMMA_CP_TOL}"),
        ("gamma_cp_max_absdiff_all_days", cp_max_all, "max |Gamma_C - Gamma_P| su tutte le giornate"),
        ("gamma_cp_n_above_tol_all_days", cp_n_above_all, f"coppie con differenza > {GAMMA_CP_TOL}, tutte le giornate"),
        ("first_quote_all_days", ";".join(sorted(by_day["first_quote"].unique())), "prima quotazione"),
        ("last_quote_regular", ";".join(sorted(reg["last_quote"].unique())), "ultima quotazione, sedute regolari"),
        ("last_quote_early", ";".join(sorted(early["last_quote"].unique())), "ultima quotazione, chiusure anticipate"),
        ("tau_0931_regular_minutes_min", float(reg["tau_first_quote_minutes"].min()), "tau alla prima quotazione, regolari"),
        ("tau_0931_regular_minutes_max", float(reg["tau_first_quote_minutes"].max()), "tau alla prima quotazione, regolari"),
        ("tau_0931_regular_years", float(reg["tau_first_quote_years"].max()), "tau alla prima quotazione, regolari, anni"),
        ("tau_0931_early_minutes_min", float(early["tau_first_quote_minutes"].min()), "tau alla prima quotazione, chiusure anticipate"),
        ("tau_0931_early_minutes_max", float(early["tau_first_quote_minutes"].max()), "tau alla prima quotazione, chiusure anticipate"),
        ("max_r_tau", max_r_tau, f"max di black76_r * black76_T_365 su tutte le righe ({day_max_r_tau})"),
        ("n_zero_ask_quotes", len(zero_ask), "quotazioni con ask = 0 o mancante"),
        ("n_zero_ask_quotes_otm", int((zero_ask["is_otm"] == 1).sum()), "di cui OTM"),
        ("n_zero_ask_minutes", len(za_minutes), "minuti con almeno un ask nullo"),
        ("n_zero_ask_minutes_otm", len(za_minutes_otm), "minuti con almeno un ask nullo su un contratto OTM"),
        ("zero_ask_otm_minutes_by_day", za_otm_days, "giornate e intervalli dei minuti con ask nullo OTM"),
        ("n_missing_price_report04", int(rep["missing_price_365"].sum()), "prezzi mancanti nel report di 02_black76_iv_greeks"),
        ("spacing_grid_points_regular", len(sp_reg), "punti di griglia (giornata x minuto), sedute regolari"),
        ("spacing_share_all_gaps_5", float(((sp_reg["gap_min"] == 5) & (sp_reg["gap_max"] == 5)).mean()),
         "quota con tutte le 7 distanze fra gli 8 strike piu' vicini al forward pari a 5 punti"),
    ]
    summary = pd.DataFrame(summary, columns=["voce", "valore", "definizione"])

    # Check against the thesis: one line per number printed in the thesis, with the page, the value
    # in the thesis, the value computed and the outcome.
    check = []

    def add(pagina, voce, tesi, calc, precisione, ok, nota=""):
        """Add one line to the check against the thesis."""
        check.append({"pagina": pagina, "voce": voce, "valore_tesi": tesi,
                      "valore_calcolato": calc, "precisione": precisione,
                      "esito": "OK" if ok else "DIVERSO", "nota": nota})

    tau_reg_min = sorted(set(np.round(reg["tau_first_quote_minutes"], 6)))
    tau_early_min = sorted(set(np.round(early["tau_first_quote_minutes"], 6)))
    add(8, "sessioni del 2025", 250, len(by_day), "intero", len(by_day) == 250)
    add(8, "sedute regolari", 247, len(reg), "intero", len(reg) == 247)
    add(8, "chiusure anticipate (3 lug, 28 nov, 24 dic)", "2025-07-03;2025-11-28;2025-12-24",
        ";".join(sorted(early_dates)), "date", early_dates == EARLY_CLOSES)
    add(8, "prima quotazione", "09:31", ";".join(sorted({minutes_to_hhmm(t) for t in by_day["first_quote"]})),
        "minuto", set(by_day["first_quote"]) == {"09:31:00"})
    add(8, "ultimo timestamp: 16:00 regolari, 13:00 chiusure anticipate", "16:00/13:00",
        f"{'/'.join(sorted({minutes_to_hhmm(t) for t in reg['last_quote']}))}/"
        f"{'/'.join(sorted({minutes_to_hhmm(t) for t in early['last_quote']}))}",
        "minuto", set(reg["last_quote"]) == {"16:00:00"} and set(early["last_quote"]) == {"13:00:00"})
    add(8, "tau alle 09:31, sedute regolari (minuti)", THESIS["tau_0931_regular_min"],
        ";".join(f"{t:g}" for t in tau_reg_min), "intero", tau_reg_min == [389.0])
    add(8, "tau alle 09:31, sedute regolari (anni)", THESIS["tau_0931_regular_years"],
        float(reg["tau_first_quote_years"].max()), "2 cifre significative",
        round_sig(float(reg["tau_first_quote_years"].max()), 2) == THESIS["tau_0931_regular_years"])
    add(8, "tau alle 09:31, chiusure anticipate (minuti)", THESIS["tau_0931_early_min"],
        ";".join(f"{t:g}" for t in tau_early_min), "intero", tau_early_min == [209.0])
    add(9, "r_d * tau non supera mai", THESIS["r_tau_bound"], max_r_tau, "limite superiore",
        max_r_tau <= THESIS["r_tau_bound"],
        f"massimo {max_r_tau:.3e} il {day_max_r_tau}: il limite vale; il valore stretto e' 3.3e-5")
    add(66, "righe dei 250 file di opzioni", THESIS["n_rows"], n_rows_total, "intero",
        n_rows_total == THESIS["n_rows"] == int(s19["n_rows_checked"]),
        f"parte 1: {int(s19['n_rows_checked']):,}")
    add(66, "contratti-giorno", THESIS["n_contract_days"], n_contract_days, "intero",
        n_contract_days == THESIS["n_contract_days"] == int(s19["n_contract_days_checked"]),
        f"parte 1: {int(s19['n_contract_days_checked']):,}")
    add(66, "quota di contratti-minuto senza soluzione ammissibile (%)", THESIS["no_solution_share_pct"],
        100 * share_bound, "1 decimale", round(100 * share_bound, 1) == THESIS["no_solution_share_pct"],
        f"righe con IV al limite del bracket; le non convergenti sono {100 * share_noconv:.2f}%")
    add(66, "22 dicembre: gamma Black '76 di call e put identici a ogni strike", "identici",
        gamma_cp_check_day["max_absdiff"], f"max |diff| <= {GAMMA_CP_TOL}",
        gamma_cp_check_day["n_above_tol"] == 0 and gamma_cp_check_day["max_absdiff"] <= GAMMA_CP_TOL,
        f"{gamma_cp_check_day['pairs_both_finite']:,} coppie strike-minuto; su tutte le giornate max {cp_max_all:.1e}")
    add(66, "differenza assoluta media dal vendor, IV", THESIS["mae_iv"], mae_iv_mdm, "4 decimali",
        round(mae_iv_mdm, 4) == THESIS["mae_iv"],
        f"media delle medie giornaliere; pooled {mae_iv_pool:.5f} (arrotonda a {round(mae_iv_pool, 4)})")
    add(66, "differenza assoluta media dal vendor, gamma", THESIS["mae_gamma"], mae_g_mdm, "2 cifre significative",
        round_sig(mae_g_mdm, 2) == THESIS["mae_gamma"],
        f"media delle medie giornaliere; pooled {mae_g_pool:.3e} (arrotonda a {round_sig(mae_g_pool, 2):.1e})")
    add(66, "correlazione IV Black '76 / vendor", THESIS["corr_iv"], corr_pool, "4 decimali",
        round(corr_pool, 4) == THESIS["corr_iv"], f"pooled su {pool_all['n']:,} righe; bid>0: {corr_b_pool:.5f}")
    add(66, "agreement closer near ATM: IV (MAE, |z_own|<0.5 contro tutte le righe)", "piu' vicino",
        f"{near['mae_iv']:.4f} contro {mae_iv_pool:.4f}", "confronto",
        near["mae_iv"] < mae_iv_pool,
        f"per IV l'accordo NON e' migliore vicino al forward (vedi {OUT_BUCKET})")
    add(66, "agreement closer near ATM: gamma (errore relativo, |z_own|<0.5 contro tutte le righe)", "piu' vicino",
        f"{near['mre_gamma']:.4f} contro {tot_rel_g:.4f}", "confronto", near["mre_gamma"] < tot_rel_g)
    add(66, "gamma del vendor arrotondato a quattro decimali", "4 decimali",
        share_mult, "quota multipli di 1e-4", share_mult == 1.0,
        f"{int(by_day['n_vendor_gamma_finite'].sum()):,} valori finiti")
    add(66, "l'arrotondamento non spiega tutte le differenze di gamma", "MAE > soglia",
        f"{mae_g_mdm:.2e} contro {GAMMA_ROUNDING_FLOOR:.1e}", "confronto", mae_g_mdm > GAMMA_ROUNDING_FLOOR)
    add(66, "IV ricostruita leggermente piu' bassa in quasi ogni seduta", "quasi ogni seduta",
        f"{n_neg_mean}/{len(by_day)}", f">= {NEARLY_EVERY_SHARE:.0%} delle sedute",
        n_neg_mean >= NEARLY_EVERY_SHARE * len(by_day),
        f"media di (propria - vendor) < 0 in {n_neg_mean} sedute, mediana < 0 in {n_neg_median}")
    check = pd.DataFrame(check)

    # Write the files.
    by_day.to_csv(OUTPUT_DIR / OUT_BY_DAY, index=False)
    summary.to_csv(OUTPUT_DIR / OUT_SUMMARY, index=False)
    bucket.to_csv(OUTPUT_DIR / OUT_BUCKET, index=False)
    zero_ask.to_csv(OUTPUT_DIR / OUT_ZERO_ASK, index=False)
    spacing.to_csv(OUTPUT_DIR / OUT_SPACING, index=False)
    check.to_csv(OUTPUT_DIR / OUT_CHECK, index=False)

    # Print (the display options apply only here).
    with pd.option_context("display.width", 200, "display.max_colwidth", 90):
        print()
        print("SUMMARY")
        print(summary.to_string(index=False))
        print()
        print("BANDS (validation set)")
        print(bucket.to_string(index=False, float_format=lambda v: f"{v:.5g}"))
        print()
        print("CHECK AGAINST THE THESIS")
        print(check[["pagina", "voce", "valore_tesi", "valore_calcolato", "esito"]].to_string(index=False))
        n_ok = int((check["esito"] == "OK").sum())
        n_diff = int((check["esito"] == "DIVERSO").sum())
        for _, r in check[check["esito"] == "DIVERSO"].iterrows():
            print(f"  DIFFERENT p. {r['pagina']}: {r['voce']}: thesis {r['valore_tesi']}, "
                  f"computed {r['valore_calcolato']}. {r['nota']}")
        print()
        print(f"Output in {OUTPUT_DIR}")
        print(f"Time: {(time.time() - t0) / 60:.1f} minutes")
        print(f"VERDICT: {n_ok} OK, {n_diff} DIFFERENT out of {len(check)} thesis items; "
              f"data integrity verified (rows, counters, validation set, MAE and zero asks "
              f"match the step 02 report).")
        print("=" * 140)


def main():
    """Parts 1, 2 and 3, in order."""
    oi_constancy_check()
    validation_atm()
    vendor_validation_full_pass()


if __name__ == "__main__":
    main()
