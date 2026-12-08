"""Step 10: descriptives of the 0DTE implied volatility surface and of gamma, and the numbers of
Chapter 2.

Part 1: the surface (IV_ATM, skew, curvature), gamma shares by z band, OTM liquidity.
Part 2: profile of H_OI and H_VOL by minute, with the vendor's gamma and the Black '76 gamma.
Part 3: the vendor's gamma against the Black '76 gamma by z band, minute and side.
Part 4: the IV surface on a fixed z grid.
Part 5: Tables 2.1 and 2.2 and the numbers of Chapter 2, compared with the values in the thesis.

Input:  CBOE/Data/02_black76_iv_greeks/, 03_mfiv/, 04_gamma_herfindahl/, 07_daily_panel/,
        09_appendix_a_checks/
Output: CBOE/Data/10_surface_descriptives/
"""

import math
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

from common import DATA_DIR, EARLY_CLOSE_DATES, STRESS_DAY, YEAR, output_dir, path, require

OUTPUT_DIR = output_dir("10_surface_descriptives")
OUTPUT_FILE_PREFIX = "10_"

# Per-contract files of step 02 (02_Black76_IV_greeks.py), and the daily panel.
B76_DIR = DATA_DIR / "02_black76_iv_greeks"
FILE_RE = re.compile(r"^02_0DTE_(\d{4})_(\d{2})_(\d{2})_black76_365\.csv$")
DAILY_PANEL = ("07_daily_panel", "07_daily_regression_panel_2025.csv")

# Early closes, and the number of files and regular days expected.
EARLY_CLOSES = set(EARLY_CLOSE_DATES)
EXPECTED_FILES = 250
EXPECTED_REGULAR = 247

# 38 grid times, 09:40-15:50 every 10 minutes (parts 1, 3 and 4).
GRID_TIMES = [f"{h:02d}:{m:02d}:00" for h in range(9, 16) for m in range(0, 60, 10)
              if (h, m) >= (9, 40) and (h, m) <= (15, 50)]
assert len(GRID_TIMES) == 38
SMILE_TIMES = ["09:40:00", "12:00:00", "15:00:00"]  # minutes of the smiles (Fig. 2.1)

# z bands (closed on the right), parts 1 and 3.
BUCKET_EDGES = [-np.inf, -3, -2, -1, -0.5, 0, 0.5, 1, 2, 3, np.inf]
BUCKET_LABELS = ["(-inf,-3]", "(-3,-2]", "(-2,-1]", "(-1,-0.5]", "(-0.5,0]",
                 "(0,0.5]", "(0.5,1]", "(1,2]", "(2,3]", "(3,inf)"]

K_SIGN_TOL = 1e-9  # |column - log(F/K)|, parts 1, 3 and 4


# Helpers shared by several parts.
class CheckFailed(Exception):
    """Raised when a check of this script fails."""
    pass


def to_float_exact(series: pd.Series) -> pd.Series:
    """Text to float, with the empty string (the missing value written by pandas) as NaN. float()
    rebuilds exactly the numbers written by pandas.
    """
    s = series.astype(str).str.strip()
    s = s.where(s != "", "nan")
    return s.astype(float)


def rel_diff(a: float, b: float) -> float:
    """Relative difference |a - b| / |b|: 0 if both are missing, inf if only one is."""
    if not np.isfinite(a) and not np.isfinite(b):
        return 0.0
    if not (np.isfinite(a) and np.isfinite(b)):
        return np.inf
    return abs(a - b) / max(abs(b), 1e-300)


def q(s, p):
    """Quantile p of the non-missing values, or NaN."""
    s = s.dropna()
    return float(s.quantile(p)) if len(s) else np.nan


class Log:
    """Log of the filters: rows before, rows removed, rows after (the same step names in parts 1
    and 4).
    """
    def __init__(self):
        """Start with an empty log."""
        self.rows = []

    def step(self, day, branch, name, before_df, after_df):
        """Record one filter step for a day and branch, and return the rows left."""
        nb, na = len(before_df), len(after_df)
        self.rows.append((day, branch, name, nb, nb - na, na))
        return after_df


# Part 1: surface, gamma by moneyness, liquidity.
#
# Each per-contract file is read once (247 regular sessions, 38 grid times) and three branches are
# computed: A the IV surface (IV_ATM, skew, curvature, one standard deviation in points), B the
# shares of gamma x OI and gamma x volume by z band, C the OTM liquidity.
#
# The column black76_log_moneyness_365 holds log(F/K), so k = log(K/F) = -column; every day is
# checked to make sure the column really is log(F/K).
#
# IV_ATM interpolates in k between the OTM put and call closest to F, and z = k / (IV_ATM *
# sqrt(tau)). The IVs at z = -1 and +1 interpolate between two strikes on the same side, without
# extrapolation. Branch B uses the rows of 04_Gamma_Herfindahl.py and has to reproduce its
# Herfindahl.
#
# Intraday gamma files of step 04, with their H columns and the gamma column each one uses.
GAMMA_FILES_H = {
    "CBOE_gamma": ("04_gamma_herfindahl", f"04_gamma_cboe_intraday_{YEAR}_all.csv",
                   "h_oi_cboe", "h_vol_cboe", "gamma"),
    "Black76_gamma": ("04_gamma_herfindahl", f"04_gamma_intraday_{YEAR}_all.csv",
                      "h_oi", "h_vol", "black76_gamma_365"),
}

RANK_MEDIAN = 124  # nearest rank out of 247: ceil(0.5 * 247)
RANK_P90 = 223  # nearest rank out of 247: ceil(0.9 * 247)

# Tolerances for reproducing the Herfindahl and the stored spread.
H_REL_TOL = 1e-9
SPREAD_REL_TOL = 1e-9

# Columns read from the per-contract files, and the numeric ones.
USECOLS_SURFACE = [
    "quote_date", "quote_time", "strike", "option_type", "bid", "ask",
    "trade_volume", "open_interest", "gamma", "black76_r",
    "black76_spread_pct_of_mid", "black76_T_365", "black76_F_365",
    "black76_log_moneyness_365", "black76_implied_volatility_365",
    "black76_is_otm_365", "black76_iv_at_bound_365", "black76_iv_converged_365",
    "black76_gamma_365", "black76_near_expiry_flag_365",
    "black76_solver_success_365",
]
NUMERIC_SURFACE = [c for c in USECOLS_SURFACE if c not in ("quote_date", "quote_time", "option_type")]


def bucket_of(z: pd.Series) -> pd.Series:
    """The z band of each value (bands closed on the right)."""
    return pd.cut(z, bins=BUCKET_EDGES, labels=BUCKET_LABELS, right=True).astype(object)


def herfindahl(exposure: pd.Series) -> float:
    """Herfindahl index of the positive finite exposures (sum of the squared shares), or NaN."""
    x = exposure[np.isfinite(exposure) & (exposure > 0)]
    if x.empty:
        return np.nan
    w = x / x.sum()
    return float(np.sum(w ** 2))


def rel_diff_surface(a: float, b: float) -> float:
    """As rel_diff, but None is also accepted."""
    if (a is None or not np.isfinite(a)) and (b is None or not np.isfinite(b)):
        return 0.0
    if not (np.isfinite(a) and np.isfinite(b)):
        return np.inf
    return abs(a - b) / max(abs(b), 1e-300)


def read_day_surface(path: Path, day: str, log: Log) -> pd.DataFrame:
    """One daily file at the 38 grid times, with numeric columns, k = log(K/F) and the option type
    as C or P. Stops if columns, the date or grid times are wrong, or if the log-moneyness column
    is not log(F/K).
    """
    raw = pd.read_csv(path, usecols=USECOLS_SURFACE, dtype=str, keep_default_na=False)
    missing = [c for c in USECOLS_SURFACE if c not in raw.columns]
    if missing:
        raise CheckFailed(f"{path.name}: missing columns {missing}")
    dates = raw["quote_date"].unique()
    if len(dates) != 1 or dates[0] != day:
        raise CheckFailed(f"{path.name}: quote_date {dates[:3]} differs from {day}")
    # Keep the 38 grid times, which must all be there.
    log.rows.append((day, "lettura", "righe nel file", len(raw), 0, len(raw)))
    df = log.step(day, "lettura", "fuori dai 38 punti di griglia", raw,
                  raw[raw["quote_time"].isin(GRID_TIMES)].copy())
    present = set(df["quote_time"].unique())
    if present != set(GRID_TIMES):
        raise CheckFailed(f"{day}: grid times missing from the file: {sorted(set(GRID_TIMES) - present)}")
    for c in NUMERIC_SURFACE:
        df[c] = pd.to_numeric(df[c], errors="coerce")  # as in the gamma pipeline
    # The log-moneyness column must be log(F/K); otherwise stop and report how far it is from
    # log(K/F).
    ln_f_over_k = np.log(df["black76_F_365"] / df["strike"])
    col = df["black76_log_moneyness_365"]
    both = np.isfinite(ln_f_over_k) & np.isfinite(col)
    dev = float((col[both] - ln_f_over_k[both]).abs().max()) if both.any() else np.inf
    if not dev <= K_SIGN_TOL:
        dev_other = float((col[both] + ln_f_over_k[both]).abs().max()) if both.any() else np.inf
        raise CheckFailed(f"{day}: black76_log_moneyness_365 is not log(F/K) (gap {dev:.3e}; "
                          f"gap from log(K/F) {dev_other:.3e})")
    df["_k"] = -col  # k = log(K/F)
    # Option type as C or P.
    ot = df["option_type"].astype(str).str.strip().str.upper()
    df["_type"] = np.where(ot.isin(["C", "CALL"]), "C", np.where(ot.isin(["P", "PUT"]), "P", ""))
    return df


def interp_side(z: np.ndarray, iv: np.ndarray, target: float):
    """Linear interpolation in z between two strikes on the same side that bracket target. Returns
    the IV and a status: ok, no_strikes, inside_gap (even the closest strike is past target) or
    beyond_range (target is past the farthest usable strike).
    """
    if z.size == 0:
        return np.nan, "no_strikes"
    order = np.argsort(z)
    z, iv = z[order], iv[order]
    if target < 0:  # put side: z < 0
        if z.max() < target:
            return np.nan, "inside_gap"  # even the closest put is past -1
        if z.min() > target:
            return np.nan, "beyond_range"  # -1 is past the farthest usable put
    else:  # call side: z > 0
        if z.min() > target:
            return np.nan, "inside_gap"
        if z.max() < target:
            return np.nan, "beyond_range"
    return float(np.interp(target, z, iv)), "ok"


def surface_for_day(df: pd.DataFrame, day: str, log: Log):
    """Branch A for one day: keep the usable OTM quotes, then at each grid time compute IV_ATM
    (interpolated in k between the put and the call closest to F), one standard deviation in k and
    in index points, the IV at z = -1 and z = +1, the skew and the curvature. Also returns the
    quotes used at each time, for the smiles, and the number of quotes on the wrong side of F.
    """
    a = df
    # Branch A filters: usable OTM quotes with a positive bid, finite IV and k, and k not exactly
    # 0.
    a = log.step(day, "A", "black76_is_otm_365 != 1", a, a[a["black76_is_otm_365"] == 1])
    a = log.step(day, "A", "black76_iv_converged_365 != 1", a, a[a["black76_iv_converged_365"] == 1])
    a = log.step(day, "A", "black76_iv_at_bound_365 != 0", a, a[a["black76_iv_at_bound_365"] == 0])
    a = log.step(day, "A", "black76_solver_success_365 != 1", a, a[a["black76_solver_success_365"] == 1])
    a = log.step(day, "A", "black76_near_expiry_flag_365 != 0", a, a[a["black76_near_expiry_flag_365"] == 0])
    a = log.step(day, "A", "bid <= 0 o mancante", a, a[a["bid"] > 0])
    iv, k = a["black76_implied_volatility_365"], a["_k"]
    a = log.step(day, "A", "IV o k non finiti, o IV <= 0", a,
                 a[np.isfinite(iv) & np.isfinite(k) & (iv > 0)])
    a = log.step(day, "A", "k = 0 esatto (ne' put ne' call)", a, a[a["_k"] != 0])

    # Quotes on the wrong side of F (a put above it or a call below it), which should be none.
    wrong_side = int((((a["_k"] < 0) & (a["_type"] != "P")) |
                      ((a["_k"] > 0) & (a["_type"] != "C"))).sum())

    rows, smile_ready = [], {}
    # At each grid time: tau and F (medians over the quotes), and the usable puts and calls.
    for t in GRID_TIMES:
        allt = df[df["quote_time"] == t]
        tau = float(np.nanmedian(allt["black76_T_365"])) if allt["black76_T_365"].notna().any() else np.nan
        F = float(np.nanmedian(allt["black76_F_365"])) if allt["black76_F_365"].notna().any() else np.nan
        u = a[a["quote_time"] == t]
        puts = u[u["_k"] < 0]
        calls = u[u["_k"] > 0]
        rec = {"quote_date": day, "grid_time": t, "tau": tau, "F": F,
               "n_otm_put_usable": len(puts), "n_otm_call_usable": len(calls)}
        # IV_ATM: linear interpolation in k between the put and the call closest to F.
        iv_atm = k_p = k_c = np.nan
        if len(puts) and len(calls):
            ip = puts["_k"].idxmax()
            ic = calls["_k"].idxmin()
            k_p, v_p = puts.at[ip, "_k"], puts.at[ip, "black76_implied_volatility_365"]
            k_c, v_c = calls.at[ic, "_k"], calls.at[ic, "black76_implied_volatility_365"]
            iv_atm = v_p + (0.0 - k_p) * (v_c - v_p) / (k_c - k_p)
        # One standard deviation of the log price to expiry, in k and in index points.
        sd = iv_atm * math.sqrt(tau) if np.isfinite(iv_atm) and np.isfinite(tau) and tau > 0 else np.nan
        rec.update(iv_atm=iv_atm, k_atm_put=k_p, k_atm_call=k_c, sd_k=sd,
                   sd_points=sd * F if np.isfinite(sd) and np.isfinite(F) else np.nan)
        # IV at z = -1 and z = +1, then the skew (IV at -1 minus IV at +1) and the curvature (their
        # sum minus twice IV_ATM).
        if np.isfinite(sd):
            zp = puts["_k"].to_numpy() / sd
            zc = calls["_k"].to_numpy() / sd
            ivm1, st_m1 = interp_side(zp, puts["black76_implied_volatility_365"].to_numpy(), -1.0)
            ivp1, st_p1 = interp_side(zc, calls["black76_implied_volatility_365"].to_numpy(), 1.0)
        else:
            ivm1, st_m1, ivp1, st_p1 = np.nan, "no_atm", np.nan, "no_atm"
        rec.update(iv_zm1=ivm1, iv_zp1=ivp1, zm1_status=st_m1, zp1_status=st_p1,
                   skew=ivm1 - ivp1, curvature=ivm1 + ivp1 - 2.0 * iv_atm)
        rows.append(rec)
        smile_ready[t] = (u, iv_atm, sd)
    return pd.DataFrame(rows), smile_ready, wrong_side


def gamma_universe(df: pd.DataFrame, gamma_col: str) -> pd.Series:
    """Rows that the gamma pipelines of step 04 count: solver success, not near expiry, IV not at
    the bound, positive strike, tau and gamma, a rate, and a call or a put.
    """
    solver = df["black76_solver_success_365"].fillna(0).astype(int)
    near = df["black76_near_expiry_flag_365"].fillna(0).astype(int)
    bound = df["black76_iv_at_bound_365"].fillna(0).astype(int)
    g, K, tau, r = df[gamma_col], df["strike"], df["black76_T_365"], df["black76_r"]
    return ((solver == 1) & (near == 0) & (bound != 1)
            & np.isfinite(K) & (K > 0) & np.isfinite(tau) & (tau > 0) & np.isfinite(r)
            & df["_type"].isin(["C", "P"]) & np.isfinite(g) & (g > 0))


def gamma_for_day(df, day, surf, gamma_ref, log):
    """Branch B for one day, for each gamma source: rebuild H_OI and H_VOL at each grid time and
    compare them with the files of step 04, then split gamma x OI and gamma x volume by z band.
    """
    sd_by_t = surf.set_index("grid_time")["sd_k"]
    share_rows, check_rows = [], []
    # For each source: the rows of the gamma pipeline, those with open interest, and those with
    # volume.
    for source, (_, _, h_oi_col, h_vol_col, gcol) in GAMMA_FILES_H.items():
        mask = gamma_universe(df, gcol)
        uni = log.step(day, f"B {source}", "fuori dall'universo delle pipeline del gamma", df, df[mask])
        oi = log.step(day, f"B {source}", "OI <= 0 (quote gamma x OI)", uni,
                      uni[np.isfinite(uni["open_interest"]) & (uni["open_interest"] > 0)])
        vol = log.step(day, f"B {source}", "volume <= 0 (quote gamma x volume)", uni,
                       uni[np.isfinite(uni["trade_volume"]) & (uni["trade_volume"] > 0)])
        # At each grid time: H_OI and H_VOL by strike, compared with the files of step 04.
        for t in GRID_TIMES:
            o = oi[oi["quote_time"] == t]
            v = vol[vol["quote_time"] == t]
            eo = o[gcol] * o["open_interest"]
            ev = v[gcol] * v["trade_volume"]
            h_oi = herfindahl(eo.groupby(o["strike"]).sum())
            h_vol = herfindahl(ev.groupby(v["strike"]).sum())
            ref = gamma_ref[source].get((day, t), (np.nan, np.nan, ""))
            check_rows.append({"quote_date": day, "grid_time": t, "gamma_source": source,
                               "h_oi_repro": h_oi, "h_oi_file": ref[0],
                               "reldiff_h_oi": rel_diff_surface(h_oi, ref[0]),
                               "h_vol_repro": h_vol, "h_vol_file": ref[1],
                               "reldiff_h_vol": rel_diff_surface(h_vol, ref[1]),
                               "gamma_flag_file": ref[2]})
            # Shares of gamma x OI and gamma x volume by z band, and the number of strikes in each
            # band.
            sd = sd_by_t.get(t, np.nan)
            z_o = o["_k"] / sd
            z_v = v["_k"] / sd
            b_o = bucket_of(z_o).fillna("undefined")
            b_v = bucket_of(z_v).fillna("undefined")
            so = eo.groupby(b_o).sum() / eo.sum() if eo.sum() > 0 else pd.Series(dtype=float)
            sv = ev.groupby(b_v).sum() / ev.sum() if ev.sum() > 0 else pd.Series(dtype=float)
            no = o["strike"].groupby(b_o).nunique()
            nv = v["strike"].groupby(b_v).nunique()
            sd_ok = bool(np.isfinite(sd))
            for b in BUCKET_LABELS + ["undefined"]:
                if b == "undefined" and b not in so.index and b not in sv.index:
                    continue
                # Without IV_ATM at that minute the bands do not exist: the shares are missing, not
                # zero.
                blank = (b != "undefined") and not sd_ok
                share_rows.append({"quote_date": day, "grid_time": t, "gamma_source": source,
                                   "bucket": b,
                                   "share_gamma_oi": float(so.get(b, 0.0)) if len(so) and not blank else np.nan,
                                   "share_gamma_vol": float(sv.get(b, 0.0)) if len(sv) and not blank else np.nan,
                                   "n_strikes_oi": int(no.get(b, 0)),
                                   "n_strikes_vol": int(nv.get(b, 0))})
    return pd.DataFrame(share_rows), pd.DataFrame(check_rows)


def liquidity_for_day(df, day, surf, log):
    """Branch C for one day: listed OTM quotes by grid time and z band, the share with both a bid
    and an ask, the crossed ones, and the median relative spread. Also checks the stored spread
    against the one recomputed from bid and ask.
    """
    c = df
    # Branch C filters: OTM quotes not near expiry, with a finite k and a defined z.
    c = log.step(day, "C", "black76_is_otm_365 != 1", c, c[c["black76_is_otm_365"] == 1])
    c = log.step(day, "C", "black76_near_expiry_flag_365 != 0", c, c[c["black76_near_expiry_flag_365"] == 0])
    c = log.step(day, "C", "k non finito", c, c[np.isfinite(c["_k"])])
    sd = c["quote_time"].map(surf.set_index("grid_time")["sd_k"])
    c = c.assign(_z=c["_k"] / sd)
    c = log.step(day, "C", "z non definito (IV_ATM mancante al minuto)", c, c[np.isfinite(c["_z"])])
    # z band, quotes with both a bid and an ask, and crossed quotes (bid above ask).
    c = c.assign(_bucket=bucket_of(c["_z"]),
                 _two=(c["bid"] > 0) & (c["ask"] > 0))
    c = c.assign(_crossed=c["_two"] & (c["bid"] > c["ask"]))
    # The stored relative spread must match the one recomputed from bid and ask.
    good = c[c["_two"] & ~c["_crossed"]]
    recomputed = (good["ask"] - good["bid"]) / ((good["ask"] + good["bid"]) / 2.0)
    col = good["black76_spread_pct_of_mid"]
    spread_dev = float(((col - recomputed).abs() / recomputed.abs().clip(lower=1e-300)).max()) if len(good) else 0.0
    n_spread_missing = int(col.isna().sum())

    # By grid time and band: quotes listed, two-sided and crossed, the median relative spread, and
    # the share of two-sided quotes.
    g = c.groupby(["quote_time", "_bucket"], observed=False)
    out = pd.DataFrame({
        "n_listed_otm": g.size(),
        "n_two_sided": g["_two"].sum(),
        "n_crossed": g["_crossed"].sum(),
    })
    med = good.groupby(["quote_time", "_bucket"], observed=False)["black76_spread_pct_of_mid"].median()
    out["median_rel_spread"] = med
    out["availability"] = out["n_two_sided"] / out["n_listed_otm"].where(out["n_listed_otm"] > 0)
    out = out.reset_index().rename(columns={"quote_time": "grid_time", "_bucket": "bucket"})
    out.insert(0, "quote_date", day)
    out["bucket"] = out["bucket"].astype(str)
    return out, spread_dev, n_spread_missing, int(c["_crossed"].sum())


def aggregate_surface(surface, shares, liq):
    """Figures for the year from the daily tables: quartiles of IV_ATM, skew, curvature and one
    standard deviation by grid time (all days, April, the rest), the gamma shares by source, time
    and band, and the liquidity by time and band. Also returns the rows whose band is undefined.
    """
    surface = surface.copy()
    # Surface: quartiles by grid time for all days, April and the rest, the status of the z = -1
    # and +1 interpolations, and the usable strikes.
    surface["sample"] = np.where(surface["quote_date"].str[5:7] == "04", "april", "non_april")
    parts = []
    for sample_name, frame in [("all", surface), ("april", surface[surface["sample"] == "april"]),
                               ("non_april", surface[surface["sample"] == "non_april"])]:
        for t, g in frame.groupby("grid_time"):
            rec = {"sample": sample_name, "grid_time": t, "n_days": int(g["quote_date"].nunique())}
            for v in ["iv_atm", "skew", "curvature", "sd_points"]:
                rec[f"n_{v}"] = int(g[v].notna().sum())
                rec[f"{v}_p25"], rec[f"{v}_median"], rec[f"{v}_p75"] = q(g[v], .25), q(g[v], .5), q(g[v], .75)
            for side in ["zm1_status", "zp1_status"]:
                for st in ["ok", "inside_gap", "beyond_range", "no_strikes", "no_atm"]:
                    rec[f"{side}_{st}"] = int((g[side] == st).sum())
            rec["n_otm_put_usable_median"] = q(g["n_otm_put_usable"].astype(float), .5)
            rec["n_otm_call_usable_median"] = q(g["n_otm_call_usable"].astype(float), .5)
            parts.append(rec)
    surf_agg = pd.DataFrame(parts)

    # Gamma shares: quartiles and mean by source, grid time and band.
    sh = shares[shares["bucket"] != "undefined"]
    ga = []
    for (src, t, b), g in sh.groupby(["gamma_source", "grid_time", "bucket"]):
        ga.append({"gamma_source": src, "grid_time": t, "bucket": b,
                   "n_days": int(g["share_gamma_oi"].notna().sum()),
                   "share_gamma_oi_p25": q(g["share_gamma_oi"], .25),
                   "share_gamma_oi_median": q(g["share_gamma_oi"], .5),
                   "share_gamma_oi_p75": q(g["share_gamma_oi"], .75),
                   "share_gamma_oi_mean": float(g["share_gamma_oi"].mean()),
                   "share_gamma_vol_p25": q(g["share_gamma_vol"], .25),
                   "share_gamma_vol_median": q(g["share_gamma_vol"], .5),
                   "share_gamma_vol_p75": q(g["share_gamma_vol"], .75),
                   "share_gamma_vol_mean": float(g["share_gamma_vol"].mean()),
                   "n_strikes_oi_median": q(g["n_strikes_oi"].astype(float), .5)})
    gam_agg = pd.DataFrame(ga)
    und = shares[shares["bucket"] == "undefined"]

    # Liquidity: quartiles of the two-sided share and of the relative spread by grid time and band.
    la = []
    for (t, b), g in liq.groupby(["grid_time", "bucket"]):
        la.append({"grid_time": t, "bucket": b,
                   "n_days_listed": int((g["n_listed_otm"] > 0).sum()),
                   "availability_p25": q(g["availability"], .25),
                   "availability_median": q(g["availability"], .5),
                   "availability_p75": q(g["availability"], .75),
                   "n_days_spread": int(g["median_rel_spread"].notna().sum()),
                   "rel_spread_p25": q(g["median_rel_spread"], .25),
                   "rel_spread_median": q(g["median_rel_spread"], .5),
                   "rel_spread_p75": q(g["median_rel_spread"], .75),
                   "n_listed_otm_median": q(g["n_listed_otm"].astype(float), .5)})
    liq_agg = pd.DataFrame(la)
    return surf_agg, gam_agg, liq_agg, und


def representative_days():
    """The regular days used for the smiles: the median and the 90th-percentile day by RV_t
    (nearest rank) and the stress day of 7 April. Returns the roles of each date and a small table.
    """
    panel = pd.read_csv(path(DAILY_PANEL), dtype=str, keep_default_na=False)
    for c in ["quote_date", "RV_t", "is_early_close"]:
        if c not in panel.columns:
            raise CheckFailed(f"daily panel: column {c} is missing")
    # The 247 regular days, ranked by RV_t (ties broken by date).
    reg = panel[panel["is_early_close"].str.strip() == "0"].copy()
    if len(reg) != EXPECTED_REGULAR or set(panel.loc[panel["is_early_close"].str.strip() == "1", "quote_date"]) != EARLY_CLOSES:
        raise CheckFailed(f"daily panel: {len(reg)} regular sessions, expected {EXPECTED_REGULAR}")
    reg["RV_t"] = to_float_exact(reg["RV_t"])
    reg = reg.sort_values(["RV_t", "quote_date"], kind="mergesort").reset_index(drop=True)
    reg["rank"] = np.arange(1, len(reg) + 1)
    # The median and the 90th-percentile day, and the stress day. A date can have more than one
    # role.
    pick = {"median_RV": reg.iloc[RANK_MEDIAN - 1], "p90_RV": reg.iloc[RANK_P90 - 1]}
    stress = reg[reg["quote_date"] == STRESS_DAY]
    if stress.empty:
        raise CheckFailed(f"{STRESS_DAY} is not among the regular sessions of the panel")
    pick["stress_2025_04_07"] = stress.iloc[0]
    roles = {}
    for role, row in pick.items():
        roles.setdefault(row["quote_date"], []).append(role)
    info = pd.DataFrame([{"day_role": r, "quote_date": row["quote_date"], "RV_t": row["RV_t"],
                          "rank_of_247": int(row["rank"])} for r, row in pick.items()])
    return {d: "+".join(v) for d, v in roles.items()}, info


def load_gamma_reference():
    """H_OI, H_VOL and the flag at each grid time, from the intraday gamma files of step 04, for
    both sources.
    """
    ref = {}
    for source, (folder, fname, h_oi, h_vol, _) in GAMMA_FILES_H.items():
        g = pd.read_csv(DATA_DIR / folder / fname, dtype=str, keep_default_na=False)
        g = g[g["quote_time"].isin(GRID_TIMES)]
        ho, hv = to_float_exact(g[h_oi]), to_float_exact(g[h_vol])
        ref[source] = {(d, t): (a, b, f) for d, t, a, b, f in
                       zip(g["quote_date"], g["quote_time"], ho, hv, g["gamma_flag"])}
    return ref


def surface_descriptives(only_dates=None):
    """Part 1: branches A, B and C for every regular day, with the checks of each day; the first
    day where a check fails stops the run. Writes the daily tables, the smiles of the
    representative days, the figures for the year, the filter log and a summary. only_dates limits
    the run to some dates (by default every regular session).
    """
    t0 = time.time()

    # Per-contract files of the year, 250 expected.
    files = {}
    for p in sorted(B76_DIR.glob("02_0DTE_*_black76_365.csv")):
        m = FILE_RE.match(p.name)
        if m and m.group(1) == str(YEAR):
            files[f"{m.group(1)}-{m.group(2)}-{m.group(3)}"] = p
    if only_dates is None and len(files) != EXPECTED_FILES:
        raise CheckFailed(f"per-contract files found {len(files)}, expected {EXPECTED_FILES}")

    # The representative days, and the gamma files to reproduce.
    roles, rep_info = representative_days()
    print("Representative days:")
    print(rep_info.to_string(index=False))
    gamma_ref = load_gamma_reference()

    # The regular days (or only_dates); the early closes are logged as skipped.
    days = [d for d in sorted(files) if d not in EARLY_CLOSES]
    if only_dates is not None:
        days = [d for d in days if d in only_dates]
    elif len(days) != EXPECTED_REGULAR:
        raise CheckFailed(f"regular sessions among the files {len(days)}, expected {EXPECTED_REGULAR}")

    log = Log()
    for d in sorted(set(files) & EARLY_CLOSES):
        log.rows.append((d, "lettura", "chiusura anticipata esclusa (file non letto)", 0, 0, 0))

    # Day by day: branches A, B and C.
    surf_all, shares_all, liq_all, checks_all, smiles, day_checks = [], [], [], [], [], []
    failure = None
    for i, day in enumerate(days, 1):
        df = read_day_surface(files[day], day, log)
        surf, smile_ready, wrong_side = surface_for_day(df, day, log)
        shares, checks = gamma_for_day(df, day, surf, gamma_ref, log)
        liq, spread_dev, n_spread_missing, n_crossed = liquidity_for_day(df, day, surf, log)
        surf_all.append(surf); shares_all.append(shares); liq_all.append(liq); checks_all.append(checks)

        # Smiles at 09:40, 12:00 and 15:00 on the representative days.
        if day in roles:
            for t in SMILE_TIMES:
                u, iv_atm, sd = smile_ready[t]
                s = u[["strike", "_type", "_k",
                       "black76_implied_volatility_365", "bid", "ask"]].copy()
                s.columns = ["strike", "option_type", "k", "iv", "bid", "ask"]
                s.insert(0, "grid_time", t); s.insert(0, "day_role", roles[day]); s.insert(0, "quote_date", day)
                s["z"] = s["k"] / sd; s["iv_atm"] = iv_atm; s["sd_k"] = sd
                smiles.append(s.sort_values("k"))

        # Checks of the day: the reproduced Herfindahl, the stored spread, and the side of each OTM
        # quote. The first failure stops the loop.
        max_h = float(checks[["reldiff_h_oi", "reldiff_h_vol"]].max().max())
        day_checks.append({"quote_date": day, "max_reldiff_h_repro": max_h,
                           "spread_column_max_reldev": spread_dev,
                           "n_spread_column_missing_two_sided": n_spread_missing,
                           "n_crossed_otm": n_crossed, "n_otm_wrong_side_type": wrong_side})
        print(f"[{i:3d}/{len(days)}] {day} | H max gap {max_h:.1e} | spread col {spread_dev:.1e} "
              f"| {time.time() - t0:6.0f} s", flush=True)
        if max_h > H_REL_TOL:
            bad = checks[(checks["reldiff_h_oi"] > H_REL_TOL) | (checks["reldiff_h_vol"] > H_REL_TOL)]
            failure = f"{day}: recomputed Herfindahl differs from the gamma files\n{bad.head(10).to_string(index=False)}"
        elif spread_dev > SPREAD_REL_TOL or n_spread_missing > 0:
            failure = (f"{day}: black76_spread_pct_of_mid differs from (ask - bid) / mid "
                       f"(largest gap {spread_dev:.3e}, missing {n_spread_missing})")
        elif wrong_side > 0:
            failure = f"{day}: {wrong_side} OTM rows whose type does not match the sign of k"
        if failure:
            break

    # The checks and the filter log are written even when a check failed; then the script stops.
    checks_df = pd.concat(checks_all, ignore_index=True)
    day_checks_df = pd.DataFrame(day_checks)
    log_df = pd.DataFrame(log.rows, columns=["quote_date", "branch", "step", "rows_before",
                                             "rows_removed", "rows_after"])
    checks_df.merge(day_checks_df, on="quote_date", how="left").to_csv(
        OUTPUT_DIR / f"{OUTPUT_FILE_PREFIX}surface_descriptives_checks_by_day_{YEAR}.csv", index=False)
    log_df.to_csv(OUTPUT_DIR / f"{OUTPUT_FILE_PREFIX}surface_descriptives_filter_log_by_day_{YEAR}.csv", index=False)
    if failure:
        raise SystemExit(f"\nCHECK FAILED, the script stops: {failure}")

    # Daily tables and smiles.
    surface = pd.concat(surf_all, ignore_index=True)
    shares = pd.concat(shares_all, ignore_index=True)
    liq = pd.concat(liq_all, ignore_index=True)
    surface.to_csv(OUTPUT_DIR / f"{OUTPUT_FILE_PREFIX}surface_by_minute_{YEAR}.csv", index=False)
    shares.to_csv(OUTPUT_DIR / f"{OUTPUT_FILE_PREFIX}gamma_moneyness_shares_{YEAR}.csv", index=False)
    liq.to_csv(OUTPUT_DIR / f"{OUTPUT_FILE_PREFIX}liquidity_by_bucket_{YEAR}.csv", index=False)
    smiles_df = pd.concat(smiles, ignore_index=True) if smiles else pd.DataFrame()
    smiles_df.to_csv(OUTPUT_DIR / f"{OUTPUT_FILE_PREFIX}smiles_representative_days_{YEAR}.csv", index=False)

    # Figures for the year.
    surf_agg, gam_agg, liq_agg, und = aggregate_surface(surface, shares, liq)
    surf_agg.to_csv(OUTPUT_DIR / f"{OUTPUT_FILE_PREFIX}surface_agg_{YEAR}.csv", index=False)
    gam_agg.to_csv(OUTPUT_DIR / f"{OUTPUT_FILE_PREFIX}gamma_moneyness_agg_{YEAR}.csv", index=False)
    liq_agg.to_csv(OUTPUT_DIR / f"{OUTPUT_FILE_PREFIX}liquidity_agg_{YEAR}.csv", index=False)

    # Filter log summed over the year.
    tot = log_df.groupby(["branch", "step"], sort=False)[["rows_before", "rows_removed", "rows_after"]].sum().reset_index()
    tot.to_csv(OUTPUT_DIR / f"{OUTPUT_FILE_PREFIX}surface_descriptives_filter_log_{YEAR}.csv", index=False)

    # Summary of the checks, with the representative days.
    summary = {
        "n_days_processed": len(days),
        "h_oi_max_reldiff_CBOE": float(checks_df.loc[checks_df.gamma_source == "CBOE_gamma", "reldiff_h_oi"].max()),
        "h_vol_max_reldiff_CBOE": float(checks_df.loc[checks_df.gamma_source == "CBOE_gamma", "reldiff_h_vol"].max()),
        "h_oi_max_reldiff_Black76": float(checks_df.loc[checks_df.gamma_source == "Black76_gamma", "reldiff_h_oi"].max()),
        "h_vol_max_reldiff_Black76": float(checks_df.loc[checks_df.gamma_source == "Black76_gamma", "reldiff_h_vol"].max()),
        "n_grid_points_compared": int(len(checks_df)),
        "spread_column_max_reldev": float(day_checks_df["spread_column_max_reldev"].max()),
        "n_crossed_otm_total": int(day_checks_df["n_crossed_otm"].sum()),
        "n_grid_points_iv_atm_missing": int(surface["iv_atm"].isna().sum()),
        "n_grid_points_zm1_ok": int((surface["zm1_status"] == "ok").sum()),
        "n_grid_points_zp1_ok": int((surface["zp1_status"] == "ok").sum()),
        "max_share_gamma_oi_z_undefined": float(und["share_gamma_oi"].max()) if len(und) else 0.0,
        "n_grid_points_with_z_undefined_gamma": int(und[["quote_date", "grid_time"]].drop_duplicates().shape[0]),
        "elapsed_minutes": (time.time() - t0) / 60.0,
    }
    summ = pd.DataFrame([summary])
    for _, r in rep_info.iterrows():
        summ[f"rep_{r['day_role']}"] = f"{r['quote_date']} (rank {r['rank_of_247']}, RV_t {r['RV_t']:.6e})"
    summ.to_csv(OUTPUT_DIR / f"{OUTPUT_FILE_PREFIX}surface_descriptives_checks_summary_{YEAR}.csv", index=False)

    print("\nFilters, totals for the year:")
    print(tot.to_string(index=False))
    print("\nSummary:")
    print(summ.T.to_string(header=False))
    print(f"\nWritten to {OUTPUT_DIR}")


# Part 2: profile of H_OI and H_VOL by minute.
#
# For both gamma sources: 247 regular sessions, rows with gamma_flag == "ok" from 09:31 to 16:00;
# by minute, the number of days, the quartiles and the median of H_OI and H_VOL.
# R1: the daily diagnostics of 04_Gamma_Herfindahl.py, computed on every non-missing row, must be
# reproduced within a relative tolerance of 1e-12.
# R2: on the ok rows only, the median close-to-median ratio of H_OI must be within 1 per cent of
# the one in the diagnostics.
# If a check fails the script stops.
#
# Days and rows expected in the files.
EXPECTED_DAYS = 250
ROWS_REGULAR_DAY = 390
ROWS_EARLY_CLOSE_DAY = 210

# Every value gamma_flag can take.
KNOWN_FLAGS = {"ok", "low_oi", "low_vol", "missing_r", "near_expiry",
               "no_valid_cboe_gamma"}

# Window of the profile.
SESSION_START = "09:31:00"
SESSION_END = "16:00:00"

REL_TOL = 1e-12  # R1: reproducing the diagnostics
COHERENCE_TOL = 0.01  # R2: agreement of the close-to-median ratio

# For each source: the intraday file, the diagnostics file, its H columns, and the names of the
# matching columns in the diagnostics.
PROFILE_SOURCES = {
    "cboe": {
        "label": "CBOE_gamma",
        "intraday": ("04_gamma_herfindahl", f"04_gamma_cboe_intraday_{YEAR}_all.csv"),
        "diagnostics": ("04_gamma_herfindahl", f"04_gamma_cboe_diagnostics_{YEAR}_all.csv"),
        "h_oi": "h_oi_cboe",
        "h_vol": "h_vol_cboe",
        "diag": {
            "h_oi_min": "h_oi_cboe_min",
            "h_oi_median": "h_oi_cboe_median",
            "h_oi_max": "h_oi_cboe_max",
            "h_oi_close_to_median_ratio": "h_oi_cboe_close_to_median_ratio",
            "h_vol_min": "h_vol_cboe_min",
            "h_vol_median": "h_vol_cboe_median",
            "h_vol_max": "h_vol_cboe_max",
        },
    },
    "indep": {
        "label": "Black76_gamma",
        "intraday": ("04_gamma_herfindahl", f"04_gamma_intraday_{YEAR}_all.csv"),
        "diagnostics": ("04_gamma_herfindahl", f"04_gamma_diagnostics_{YEAR}_all.csv"),
        "h_oi": "h_oi",
        "h_vol": "h_vol",
        "diag": {
            "h_oi_min": "h_oi_min",
            "h_oi_median": "h_oi_median",
            "h_oi_max": "h_oi_max",
            "h_oi_close_to_median_ratio": "h_oi_close_to_median_ratio",
            "h_vol_min": "h_vol_min",
            "h_vol_median": "h_vol_median",
            "h_vol_max": "h_vol_max",
        },
    },
}

# Counts compared exactly, and the date and time formats.
COUNT_COLUMNS = ["n_intraday_rows", "n_ok", "n_near_expiry"]

TIME_RE = re.compile(r"^\d{2}:\d{2}:\d{2}$")
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def read_as_strings(path: Path) -> pd.DataFrame:
    """Read a CSV with every column as text."""
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def time_to_seconds(series: pd.Series) -> pd.Series:
    """HH:MM:SS times as seconds after midnight."""
    parts = series.str.split(":", expand=True).astype(int)
    return parts[0] * 3600 + parts[1] * 60 + parts[2]


def rel_diff_series(a: pd.Series, b: pd.Series) -> pd.Series:
    """rel_diff row by row: 0 where both are missing, inf where only one is."""
    a = a.astype(float)
    b = b.astype(float)
    both_nan = a.isna() & b.isna()
    one_nan = a.isna() ^ b.isna()
    out = (a - b).abs() / np.maximum(b.abs(), 1e-300)
    out[both_nan] = 0.0
    out[one_nan] = np.inf
    return out


def check_structure(df: pd.DataFrame, name: str, h_oi: str, h_vol: str) -> None:
    """Checks on an intraday gamma file: the columns, the date and time formats, the known flags,
    one row per minute, 250 days, 390 rows on regular days and 210 on the early closes.
    """
    required = ["quote_date", "quote_time", "gamma_flag", h_oi, h_vol]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise CheckFailed(f"[{name}] missing columns: {missing}")

    bad_date = ~df["quote_date"].str.match(DATE_RE)
    if bad_date.any():
        raise CheckFailed(f"[{name}] quote_date in the wrong format: "
                          f"{df.loc[bad_date, 'quote_date'].unique()[:5].tolist()}")

    bad_time = ~df["quote_time"].str.match(TIME_RE)
    if bad_time.any():
        raise CheckFailed(f"[{name}] quote_time in the wrong format: "
                          f"{df.loc[bad_time, 'quote_time'].unique()[:5].tolist()}")

    flags = set(df["gamma_flag"].unique())
    unknown = flags - KNOWN_FLAGS
    if unknown:
        raise CheckFailed(f"[{name}] unexpected gamma_flag values: {sorted(unknown)}")

    dup = df.duplicated(["quote_date", "quote_time"])
    if dup.any():
        raise CheckFailed(f"[{name}] {int(dup.sum())} duplicate rows for (quote_date, quote_time)")

    days = df["quote_date"].unique()
    if len(days) != EXPECTED_DAYS:
        raise CheckFailed(f"[{name}] days found {len(days)}, expected {EXPECTED_DAYS}")

    rows_per_day = df.groupby("quote_date").size()
    short = set(rows_per_day[rows_per_day != ROWS_REGULAR_DAY].index)
    if short != EARLY_CLOSES:
        raise CheckFailed(
            f"[{name}] days with a row count other than {ROWS_REGULAR_DAY}: {sorted(short)}; "
            f"expected exactly {sorted(EARLY_CLOSES)}"
        )
    bad_early = rows_per_day[list(EARLY_CLOSES)] != ROWS_EARLY_CLOSE_DAY
    if bad_early.any():
        raise CheckFailed(f"[{name}] early closes with a row count other than "
                          f"{ROWS_EARLY_CLOSE_DAY}: {rows_per_day[list(EARLY_CLOSES)].to_dict()}")


def reproduce_diagnostics(df: pd.DataFrame) -> pd.DataFrame:
    """Daily figures of the step 04 diagnostics, recomputed from the intraday rows: counts by flag,
    range and median of H_OI and H_VOL, and the last H_OI of the day over the median.
    """
    g = df.groupby("quote_date", sort=True)
    out = pd.DataFrame({
        "n_intraday_rows": g.size(),
        "n_ok": g["gamma_flag"].apply(lambda s: int((s == "ok").sum())),
        "n_near_expiry": g["gamma_flag"].apply(lambda s: int((s == "near_expiry").sum())),
        "h_oi_min": g["_h_oi"].min(),
        "h_oi_median": g["_h_oi"].median(),
        "h_oi_max": g["_h_oi"].max(),
        "h_vol_min": g["_h_vol"].min(),
        "h_vol_median": g["_h_vol"].median(),
        "h_vol_max": g["_h_vol"].max(),
    })
    # Ratio: the last non-missing H_OI in time order over the median of the non-missing ones.
    nonmissing = df[df["_h_oi"].notna()]
    last = nonmissing.groupby("quote_date", sort=True).tail(1).set_index("quote_date")
    out["close_time_pipeline"] = last["quote_time"]
    out["close_flag_pipeline"] = last["gamma_flag"]
    out["h_oi_close_pipeline"] = last["_h_oi"]
    out["h_oi_close_to_median_ratio"] = out["h_oi_close_pipeline"] / out["h_oi_median"]
    out.index.name = "quote_date"
    return out.reset_index()


def compare_with_diagnostics(repro: pd.DataFrame, diag: pd.DataFrame, cfg: dict,
                             name: str) -> pd.DataFrame:
    """The recomputed figures next to the step 04 diagnostics, day by day, with the relative gap of
    each value and the gap of each count.
    """
    needed = ["quote_date"] + COUNT_COLUMNS + list(cfg["diag"].values())
    missing = [c for c in needed if c not in diag.columns]
    if missing:
        raise CheckFailed(f"[{name}] missing columns in the diagnostics file: {missing}")

    # Diagnostics as numbers, with the diag_ prefix.
    d = diag[needed].copy()
    for c in needed[1:]:
        d[c] = to_float_exact(d[c])
    d = d.rename(columns={v: f"diag_{k}" for k, v in cfg["diag"].items()})
    d = d.rename(columns={c: f"diag_{c}" for c in COUNT_COLUMNS})

    # The same days on both sides, then the gaps.
    m = repro.merge(d, on="quote_date", how="outer", indicator=True)
    if (m["_merge"] != "both").any():
        bad = m.loc[m["_merge"] != "both", ["quote_date", "_merge"]]
        raise CheckFailed(f"[{name}] days not lined up between intraday and diagnostics:\n{bad}")
    m = m.drop(columns="_merge")

    for k in cfg["diag"]:
        m[f"reldiff_{k}"] = rel_diff_series(m[k], m[f"diag_{k}"])
    for c in COUNT_COLUMNS:
        m[f"diff_{c}"] = (m[c].astype(float) - m[f"diag_{c}"]).abs()
    return m


def profile_sample(df: pd.DataFrame, name: str, log: list) -> pd.DataFrame:
    """Rows used in the profile: regular days, flag ok, from 09:31 to 16:00. Each step is logged;
    ok rows with a missing H are counted but kept.
    """
    n0 = len(df)
    step = df[~df["quote_date"].isin(EARLY_CLOSES)]
    log.append((name, "tutte le righe del file", n0, 0, n0))
    log.append((name, "esclusione chiusure anticipate", n0, n0 - len(step), len(step)))

    # Drop every flag except ok, one at a time.
    for flag in sorted(KNOWN_FLAGS - {"ok"}):
        n_before = len(step)
        step = step[step["gamma_flag"] != flag]
        log.append((name, f"gamma_flag == {flag}", n_before, n_before - len(step), len(step)))

    n_before = len(step)
    # Keep 09:31-16:00.
    s0, s1 = time_to_seconds(pd.Series([SESSION_START, SESSION_END]))
    step = step[(step["_sec"] >= s0) & (step["_sec"] <= s1)]
    log.append((name, f"fuori da {SESSION_START}-{SESSION_END}", n_before, n_before - len(step), len(step)))

    # ok rows with a missing measure are counted, not dropped: they enter the quantiles as missing.
    log.append((name, "righe ok con H_OI mancante (contate, non tolte)", len(step),
                int(step["_h_oi"].isna().sum()), len(step)))
    log.append((name, "righe ok con H_VOL mancante (contate, non tolte)", len(step),
                int(step["_h_vol"].isna().sum()), len(step)))
    return step


def per_day_ok(sample: pd.DataFrame) -> pd.DataFrame:
    """Per day, on the ok rows: their number, the median H_OI and H_VOL, the last H_OI and its
    ratio to the median.
    """
    g = sample.groupby("quote_date", sort=True)
    last = sample[sample["_h_oi"].notna()].groupby("quote_date", sort=True).tail(1).set_index("quote_date")
    out = pd.DataFrame({
        "n_ok_rows_in_profile": g.size(),
        "h_oi_median_ok": g["_h_oi"].median(),
        "h_vol_median_ok": g["_h_vol"].median(),
    })
    out["close_time_ok"] = last["quote_time"]
    out["h_oi_close_ok"] = last["_h_oi"]
    out["h_oi_close_to_median_ratio_ok"] = out["h_oi_close_ok"] / out["h_oi_median_ok"]
    out.index.name = "quote_date"
    return out.reset_index()


def minute_profile(sample: pd.DataFrame, label: str) -> pd.DataFrame:
    """Profile by minute: number of days, quartiles and median of H_OI and H_VOL."""
    g = sample.groupby("quote_time", sort=True)
    prof = pd.DataFrame({
        "n_days_h_oi": g["_h_oi"].count(),
        "h_oi_p25": g["_h_oi"].quantile(0.25),
        "h_oi_median": g["_h_oi"].median(),
        "h_oi_p75": g["_h_oi"].quantile(0.75),
        "n_days_h_vol": g["_h_vol"].count(),
        "h_vol_p25": g["_h_vol"].quantile(0.25),
        "h_vol_median": g["_h_vol"].median(),
        "h_vol_p75": g["_h_vol"].quantile(0.75),
    }).reset_index()
    prof.insert(0, "gamma_source", label)
    return prof


def gamma_time_profile():
    """Part 2: for both gamma sources, check the intraday file, reproduce the step 04 diagnostics
    (R1) and check the close-to-median ratio on the ok rows (R2), then write the profile of H_OI
    and H_VOL by minute. If a check fails the profile is not written.
    """
    log, by_day_frames, profiles, summary_rows = [], [], [], []
    failures = []

    for name, cfg in PROFILE_SOURCES.items():
        p_intr = path(cfg["intraday"])
        p_diag = path(cfg["diagnostics"])
        print(f"[{name}] reading {p_intr}")
        df = read_as_strings(p_intr)
        check_structure(df, name, cfg["h_oi"], cfg["h_vol"])

        # H_OI and H_VOL as numbers, the time in seconds, sorted by day and time.
        df["_h_oi"] = to_float_exact(df[cfg["h_oi"]])
        df["_h_vol"] = to_float_exact(df[cfg["h_vol"]])
        df["_sec"] = time_to_seconds(df["quote_time"])
        df = df.sort_values(["quote_date", "_sec"], kind="mergesort").reset_index(drop=True)

        # R1: recompute the diagnostics and compare.
        repro = reproduce_diagnostics(df)
        diag = read_as_strings(p_diag)
        m = compare_with_diagnostics(repro, diag, cfg, name)

        # Sample of the profile, and R2.
        sample = profile_sample(df, name, log)
        ok_day = per_day_ok(sample)
        m = m.merge(ok_day, on="quote_date", how="left")
        m.insert(1, "gamma_source", cfg["label"])
        m.insert(2, "is_early_close", m["quote_date"].isin(EARLY_CLOSES).astype(int))
        by_day_frames.append(m)

        # R1 passes if every relative gap is within 1e-12 and every count matches.
        rel_cols = [f"reldiff_{k}" for k in cfg["diag"]]
        max_rel = {c: float(m[c].max()) for c in rel_cols}
        max_cnt = {c: float(m[f"diff_{c}"].max()) for c in COUNT_COLUMNS}
        r1_ok = all(v <= REL_TOL for v in max_rel.values()) and all(v == 0 for v in max_cnt.values())
        if not r1_ok:
            bad = m.loc[(m[rel_cols] > REL_TOL).any(axis=1) |
                        (m[[f"diff_{c}" for c in COUNT_COLUMNS]] > 0).any(axis=1),
                        ["quote_date"] + rel_cols + [f"diff_{c}" for c in COUNT_COLUMNS]]
            failures.append(f"[{name}] R1 FAILED on {len(bad)} days. First cases:\n"
                            f"{bad.head(10).to_string(index=False)}")

        # R2: median close-to-median ratio on the ok rows against the diagnostics, regular days
        # only.
        reg = m[m["is_early_close"] == 0]
        ratio_diag = reg["diag_h_oi_close_to_median_ratio"].astype(float)
        ratio_ok = reg["h_oi_close_to_median_ratio_ok"].astype(float)
        med_diag, med_ok = float(ratio_diag.median()), float(ratio_ok.median())
        r2_gap = abs(med_ok / med_diag - 1.0)
        r2_ok = r2_gap <= COHERENCE_TOL
        if not r2_ok:
            failures.append(f"[{name}] R2 FAILED: median ratio {med_ok:.6f} (ok rows) "
                            f"against {med_diag:.6f} (diagnostics), gap {r2_gap:.4%}")

        # The most common close minute, and the median profile there over the median of the daily
        # medians.
        close_times = reg["close_time_ok"].value_counts()
        modal_close = close_times.index[0]
        at_modal = sample[(sample["quote_time"] == modal_close)]
        profile_level_ratio = float(at_modal["_h_oi"].median() / reg["h_oi_median_ok"].median())

        # Summary line of the source, and its profile.
        summary_rows.append({
            "gamma_source": cfg["label"],
            "n_days_file": int(df["quote_date"].nunique()),
            "n_regular_days": int(len(reg)),
            **{f"max_{c}": v for c, v in max_rel.items()},
            **{f"max_absdiff_{c}": v for c, v in max_cnt.items()},
            "R1_reproduction_pass": int(r1_ok),
            "ratio_median_diag_regular": med_diag,
            "ratio_mean_diag_regular": float(ratio_diag.mean()),
            "ratio_share_above_2_diag_regular": float((ratio_diag > 2).mean()),
            "ratio_median_ok_regular": med_ok,
            "ratio_mean_ok_regular": float(ratio_ok.mean()),
            "ratio_share_above_2_ok_regular": float((ratio_ok > 2).mean()),
            "R2_gap_rel": r2_gap,
            "R2_coherence_pass": int(r2_ok),
            "close_time_ok_modal": modal_close,
            "n_regular_days_close_not_modal": int((reg["close_time_ok"] != modal_close).sum()),
            "n_regular_days_close_pipeline_differs_from_ok": int(
                (reg["close_time_pipeline"] != reg["close_time_ok"]).sum()),
            "profile_median_h_oi_at_modal_close": float(at_modal["_h_oi"].median()),
            "median_of_daily_ok_median_h_oi": float(reg["h_oi_median_ok"].median()),
            "profile_level_close_over_median": profile_level_ratio,
        })
        profiles.append(minute_profile(sample, cfg["label"]))

        print(f"[{name}] R1 reproduction of the diagnostics: {'OK' if r1_ok else 'FAILED'} "
              f"(largest relative gap {max(max_rel.values()):.3e})")
        print(f"[{name}] R2 close/median ratio, regular sessions: diagnostics "
              f"{med_diag:.4f}, ok rows {med_ok:.4f}, gap {r2_gap:.3%} "
              f"-> {'OK' if r2_ok else 'FAILED'}")
        print(f"[{name}] most common close minute {modal_close}; days that differ "
              f"{int((reg['close_time_ok'] != modal_close).sum())}")

    # Write the checks and the filter log; stop before the profile if a check failed.
    by_day = pd.concat(by_day_frames, ignore_index=True)
    summary = pd.DataFrame(summary_rows)
    log_df = pd.DataFrame(log, columns=["gamma_source_key", "step", "rows_before",
                                        "rows_removed", "rows_after"])

    by_day.to_csv(OUTPUT_DIR / f"{OUTPUT_FILE_PREFIX}gamma_time_profile_checks_by_day_{YEAR}.csv", index=False)
    summary.to_csv(OUTPUT_DIR / f"{OUTPUT_FILE_PREFIX}gamma_time_profile_checks_summary_{YEAR}.csv", index=False)
    log_df.to_csv(OUTPUT_DIR / f"{OUTPUT_FILE_PREFIX}gamma_time_profile_filter_log_{YEAR}.csv", index=False)

    if failures:
        raise SystemExit("\n".join(["", "CHECKS FAILED: the profile is NOT written."] + failures))

    profile = pd.concat(profiles, ignore_index=True)
    profile.to_csv(OUTPUT_DIR / f"{OUTPUT_FILE_PREFIX}gamma_time_profile_{YEAR}.csv", index=False)

    print("\nFilters (rows removed):")
    print(log_df.to_string(index=False))
    print("\nSummary of the checks:")
    print(summary.T.to_string(header=False))
    print(f"\nWritten to {OUTPUT_DIR}")


SURFACE_FILE = ("10_surface_descriptives", f"10_surface_by_minute_{YEAR}.csv")  # from part 1
GAMMA_FILES_GOI = {"CBOE_gamma": ("04_gamma_herfindahl", f"04_gamma_cboe_intraday_{YEAR}_all.csv", "g_oi_raw_cboe"),
                   "Black76_gamma": ("04_gamma_herfindahl", f"04_gamma_intraday_{YEAR}_all.csv", "g_oi_raw")}
# Tolerance on the summed gamma x OI, and the columns read from the per-contract files.
G_REL_TOL = 1e-9
USECOLS_VENDOR = ["quote_date", "quote_time", "strike", "option_type", "open_interest", "gamma",
                  "implied_volatility", "black76_r", "black76_T_365", "black76_F_365",
                  "black76_log_moneyness_365", "black76_implied_volatility_365", "black76_is_otm_365",
                  "black76_iv_at_bound_365", "black76_gamma_365", "black76_near_expiry_flag_365",
                  "black76_solver_success_365"]
NUMERIC_VENDOR = [c for c in USECOLS_VENDOR if c not in ("quote_date", "quote_time", "option_type")]


def universe(df, gcol):
    """Rows that the gamma pipeline of step 04 counts for the gamma column gcol, here also with
    open interest > 0.
    """
    solver = df["black76_solver_success_365"].fillna(0).astype(int)
    near = df["black76_near_expiry_flag_365"].fillna(0).astype(int)
    bound = df["black76_iv_at_bound_365"].fillna(0).astype(int)
    g, K, tau, r = df[gcol], df["strike"], df["black76_T_365"], df["black76_r"]
    return ((solver == 1) & (near == 0) & (bound != 1) & np.isfinite(K) & (K > 0)
            & np.isfinite(tau) & (tau > 0) & np.isfinite(r) & df["_type"].isin(["C", "P"])
            & np.isfinite(g) & (g > 0) & np.isfinite(df["open_interest"]) & (df["open_interest"] > 0))


def process_day(path, day, sd_map, gref, log):
    """Part 3 for one day: at each grid time and z band, on the otm, itm and all sides, the
    vendor's gamma x OI over the Black '76 one, the median ratio of the two gammas and of the two
    IVs, and how often the vendor's gamma or IV is zero. Also checks that the summed gamma x OI
    matches the gamma files of step 04.
    """
    raw = pd.read_csv(path, usecols=USECOLS_VENDOR, dtype=str, keep_default_na=False)
    # Keep the 38 grid times, which must all be there.
    log.append((day, "righe nel file", len(raw), 0, len(raw)))
    df = raw[raw["quote_time"].isin(GRID_TIMES)].copy()
    log.append((day, "fuori dai 38 punti di griglia", len(raw), len(raw) - len(df), len(df)))
    if set(df["quote_time"]) != set(GRID_TIMES):
        raise CheckFailed(f"{day}: grid times missing {sorted(set(GRID_TIMES) - set(df['quote_time']))}")
    for c in NUMERIC_VENDOR:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    # The log-moneyness column must be log(F/K); then k = -column and the option type as C or P.
    lnfk = np.log(df["black76_F_365"] / df["strike"]); col = df["black76_log_moneyness_365"]
    ok = np.isfinite(lnfk) & np.isfinite(col)
    dev = float((col[ok] - lnfk[ok]).abs().max()) if ok.any() else np.inf
    if not dev <= K_SIGN_TOL:
        raise CheckFailed(f"{day}: black76_log_moneyness_365 is not log(F/K) (gap {dev:.3e})")
    ot = df["option_type"].astype(str).str.strip().str.upper()
    df["_type"] = np.where(ot.isin(["C", "CALL"]), "C", np.where(ot.isin(["P", "PUT"]), "P", ""))
    df["_k"] = -col
    # z band from the standard deviation of part 1 at the same minute, and the side (otm or itm).
    sd = df["quote_time"].map(lambda t: sd_map.get((day, t), np.nan))
    if sd.isna().any():
        raise CheckFailed(f"{day}: sd_k missing in surface_by_minute for {sorted(df.loc[sd.isna(), 'quote_time'].unique())[:5]}")
    df["_bucket"] = pd.cut(df["_k"] / sd, bins=BUCKET_EDGES, labels=BUCKET_LABELS, right=True).astype(object)
    df["_side"] = np.where(df["black76_is_otm_365"] == 1, "otm", "itm")

    # Rows of each source, and their gamma x OI (zero outside the source's rows).
    u_v = universe(df, "gamma"); u_o = universe(df, "black76_gamma_365")
    log.append((day, "universo vendor (con OI > 0)", len(df), int((~u_v).sum()), int(u_v.sum())))
    log.append((day, "universo tesi (con OI > 0)", len(df), int((~u_o).sum()), int(u_o.sum())))
    df["_ev"] = np.where(u_v, df["gamma"] * df["open_interest"], 0.0)
    df["_eo"] = np.where(u_o, df["black76_gamma_365"] * df["open_interest"], 0.0)

    # At each minute the summed gamma x OI must match the gamma files of step 04.
    checks = []
    for t, g in df.groupby("quote_time"):
        for src, colname, ecol in [("CBOE_gamma", "g_oi_raw_cboe", "_ev"), ("Black76_gamma", "g_oi_raw", "_eo")]:
            mine = float(g[ecol].sum()); ref = gref[src].get((day, t), np.nan)
            checks.append({"quote_date": day, "grid_time": t, "gamma_source": src,
                           "g_oi_repro": mine, "g_oi_file": ref, "reldiff": rel_diff(mine, ref)})

    # On the Black '76 rows: the ratio of the two gammas and of the two IVs, and whether the
    # vendor's value is zero.
    o = df[u_o].copy()
    both = o["gamma"].notna() & (o["gamma"] > 0)
    o["_gratio"] = np.where(both, o["gamma"] / o["black76_gamma_365"], np.nan)
    o["_vzero"] = (~both).astype(int)
    viv = o["implied_volatility"]
    o["_ivratio"] = np.where(np.isfinite(viv) & (viv > 0), viv / o["black76_implied_volatility_365"], np.nan)
    o["_ivzero"] = (~(np.isfinite(viv) & (viv > 0))).astype(int)

    # By side, minute and band: the exposure ratio and the medians of the ratios.
    rows = []
    for side in ["otm", "itm", "all"]:
        dsel = df if side == "all" else df[df["_side"] == side]
        osel = o if side == "all" else o[o["_side"] == side]
        ev = dsel.groupby(["quote_time", "_bucket"])["_ev"].sum()
        eo = dsel.groupby(["quote_time", "_bucket"])["_eo"].sum()
        go = osel.groupby(["quote_time", "_bucket"])
        stats = pd.DataFrame({
            "n_rows_own_universe": go.size(),
            "gamma_ratio_median": go["_gratio"].median(),
            "share_rows_vendor_gamma_zero": go["_vzero"].mean(),
            "iv_ratio_median": go["_ivratio"].median(),
            "n_vendor_iv_zero": go["_ivzero"].sum(),
        })
        stats["exposure_ratio"] = (ev / eo.where(eo > 0)).reindex(stats.index)
        stats = stats.reset_index().rename(columns={"quote_time": "grid_time", "_bucket": "bucket"})
        stats.insert(0, "side", side); stats.insert(0, "quote_date", day)
        rows.append(stats)
    return pd.concat(rows, ignore_index=True), pd.DataFrame(checks)


def vendor_comparison(only=None):
    """Part 3: process_day over the regular days, with the checks of each day; stops at the first
    day where the summed gamma x OI does not match. Writes the daily figures, their quartiles over
    the year, the checks and the filter log. only limits the run to some dates (by default every
    regular session).
    """
    t0 = time.time()
    # Per-contract files of the year, the standard deviation of part 1 by day and minute, and the
    # summed gamma x OI of the gamma files.
    files = {}
    for p in sorted(B76_DIR.glob("02_0DTE_*_black76_365.csv")):
        m = FILE_RE.match(p.name)
        if m and m.group(1) == str(YEAR):
            files[f"{m.group(1)}-{m.group(2)}-{m.group(3)}"] = p
    if only is None and len(files) != EXPECTED_FILES:
        raise CheckFailed(f"per-contract files found {len(files)}, expected {EXPECTED_FILES}")
    surf = pd.read_csv(path(SURFACE_FILE), dtype=str, keep_default_na=False)
    sd_map = dict(zip(zip(surf["quote_date"], surf["grid_time"]), to_float_exact(surf["sd_k"])))
    gref = {}
    for src, (folder, fname, col) in GAMMA_FILES_GOI.items():
        g = pd.read_csv(DATA_DIR / folder / fname, dtype=str, keep_default_na=False)
        g = g[g["quote_time"].isin(GRID_TIMES)]
        gref[src] = dict(zip(zip(g["quote_date"], g["quote_time"]), to_float_exact(g[col])))
    # The regular days (or only).
    days = [d for d in sorted(files) if d not in EARLY_CLOSES and (only is None or d in only)]
    if only is None and len(days) != EXPECTED_REGULAR:
        raise CheckFailed(f"regular sessions {len(days)}, expected {EXPECTED_REGULAR}")

    # Day by day; the first day that does not match stops the loop.
    log, res, chk, failure = [], [], [], None
    for i, day in enumerate(days, 1):
        r, c = process_day(files[day], day, sd_map, gref, log)
        res.append(r); chk.append(c)
        mx = float(c["reldiff"].max())
        print(f"[{i:3d}/{len(days)}] {day} | g_oi max gap {mx:.1e} | {time.time() - t0:6.0f} s", flush=True)
        if mx > G_REL_TOL:
            failure = f"{day}: summed gamma x OI differs from the gamma files\n{c[c.reldiff > G_REL_TOL].head(10).to_string(index=False)}"
            break
    # The checks and the filter log are written even when a check failed; then the script stops.
    chk_df = pd.concat(chk, ignore_index=True)
    chk_df.to_csv(OUTPUT_DIR / f"{OUTPUT_FILE_PREFIX}vendor_comparison_checks_by_day_{YEAR}.csv", index=False)
    log_df = pd.DataFrame(log, columns=["quote_date", "step", "rows_before", "rows_removed", "rows_after"])
    log_df.groupby("step", sort=False)[["rows_before", "rows_removed", "rows_after"]].sum().reset_index().to_csv(
        OUTPUT_DIR / f"{OUTPUT_FILE_PREFIX}vendor_comparison_filter_log_{YEAR}.csv", index=False)
    if failure:
        raise SystemExit(f"\nCHECK FAILED, the script stops: {failure}")
    # Daily figures, then their quartiles over the days by side, minute and band.
    full = pd.concat(res, ignore_index=True)
    full.to_csv(OUTPUT_DIR / f"{OUTPUT_FILE_PREFIX}vendor_vs_own_by_bucket_{YEAR}.csv", index=False)
    agg = []
    for (side, t, b), g in full.groupby(["side", "grid_time", "bucket"]):
        rec = {"side": side, "grid_time": t, "bucket": b, "n_days": int(len(g))}
        for v in ["exposure_ratio", "gamma_ratio_median", "share_rows_vendor_gamma_zero", "iv_ratio_median"]:
            x = g[v].dropna()
            rec[f"{v}_n"] = int(len(x))
            rec[f"{v}_p25"] = float(x.quantile(.25)) if len(x) else np.nan
            rec[f"{v}_median"] = float(x.median()) if len(x) else np.nan
            rec[f"{v}_p75"] = float(x.quantile(.75)) if len(x) else np.nan
        rec["n_rows_own_universe_median"] = float(g["n_rows_own_universe"].median())
        rec["n_vendor_iv_zero_total"] = int(g["n_vendor_iv_zero"].sum())
        agg.append(rec)
    pd.DataFrame(agg).to_csv(OUTPUT_DIR / f"{OUTPUT_FILE_PREFIX}vendor_vs_own_agg_{YEAR}.csv", index=False)
    # Summary of the checks.
    summ = pd.DataFrame([{
        "n_days_processed": len(days),
        "g_oi_max_reldiff_CBOE": float(chk_df.loc[chk_df.gamma_source == "CBOE_gamma", "reldiff"].max()),
        "g_oi_max_reldiff_Black76": float(chk_df.loc[chk_df.gamma_source == "Black76_gamma", "reldiff"].max()),
        "n_grid_points_compared": int(len(chk_df)),
        "elapsed_minutes": (time.time() - t0) / 60.0}])
    summ.to_csv(OUTPUT_DIR / f"{OUTPUT_FILE_PREFIX}vendor_comparison_checks_summary_{YEAR}.csv", index=False)
    print("\nSummary:"); print(summ.T.to_string(header=False))
    print(f"\nWritten to {OUTPUT_DIR}")


# Part 4: the IV surface on a fixed z grid (Fig. 2.1).
#
# Heat map of the surface: the median IV over the sessions by z and time of day. Rows, IV_ATM and z
# are those of branch A in part 1; the IV is read at 53 z nodes from -8 to +5 (step 0.25), the same
# range as the figure.
#
# Value at a node: linear interpolation in z along the OTM curve (between the closest put and call
# this is the IV_ATM rule), with no extrapolation past the farthest strike. IV(z) / IV_ATM is also
# computed, the shape without the level.
#
# For the three representative sessions every point used by the surface is saved, so that
# 17_Figures.py can draw the 3D surfaces through the real strikes.
#
# Checks, each of which stops the script: R1 the column is log(F/K); R2 types match the sign of k
# and no z appears twice; R3-R4 values at z = 0 and +-1 equal to part 1; R5 filters equal to part
# 1; R7 points at the smile minutes equal to Figure A1 (relative tolerance 1e-12).
REFERENCE_FOLDER = "10_surface_descriptives"  # outputs of part 1
REF_SURFACE = f"10_surface_by_minute_{YEAR}.csv"
REF_FILTER_LOG = f"10_surface_descriptives_filter_log_{YEAR}.csv"
REF_SMILES = f"10_smiles_representative_days_{YEAR}.csv"
# Fixed value of the r6 column in the outputs (check not run).
R6_NOT_RUN = f"R6 non eseguito: riscontro esterno sul {YEAR} non disponibile"

# The 53 nodes, and the positions of z = 0, -1 and +1.
Z_NODES = np.round(np.arange(-8.0, 5.0 + 1e-9, 0.25), 2)
assert len(Z_NODES) == 53 and Z_NODES[0] == -8.0 and Z_NODES[-1] == 5.0
I_ZERO = int(np.where(Z_NODES == 0.0)[0][0])
I_M1 = int(np.where(Z_NODES == -1.0)[0][0])
I_P1 = int(np.where(Z_NODES == 1.0)[0][0])
COVERAGE_SHARE = 0.5  # a cell is shown if it has a value in at least half of the sessions

REPRO_TOL = 1e-12  # relative difference, checks R3-R4

# Columns read from the per-contract files, and the numeric ones.
USECOLS_HEATMAP = [
    "quote_date", "quote_time", "strike", "option_type", "bid",
    "black76_T_365", "black76_F_365", "black76_log_moneyness_365",
    "black76_implied_volatility_365", "black76_is_otm_365",
    "black76_iv_at_bound_365", "black76_iv_converged_365",
    "black76_near_expiry_flag_365", "black76_solver_success_365",
]
NUMERIC_HEATMAP = [c for c in USECOLS_HEATMAP if c not in ("quote_date", "quote_time", "option_type")]


def read_day_heatmap(path: Path, day: str, log: Log) -> pd.DataFrame:
    """One daily file at the 38 grid times, with numeric columns, k = log(K/F) and the option type
    as C or P. Stops if the date or grid times are wrong, or if the log-moneyness column is not
    log(F/K) (R1).
    """
    raw = pd.read_csv(path, usecols=USECOLS_HEATMAP, dtype=str, keep_default_na=False)
    dates = raw["quote_date"].unique()
    if len(dates) != 1 or dates[0] != day:
        raise CheckFailed(f"{path.name}: quote_date {dates[:3]} differs from {day}")
    log.rows.append((day, "lettura", "righe nel file", len(raw), 0, len(raw)))
    df = log.step(day, "lettura", "fuori dai 38 punti di griglia", raw,
                  raw[raw["quote_time"].isin(GRID_TIMES)].copy())
    present = set(df["quote_time"].unique())
    if present != set(GRID_TIMES):
        raise CheckFailed(f"{day}: grid times missing from the file: {sorted(set(GRID_TIMES) - present)}")
    for c in NUMERIC_HEATMAP:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    ln_f_over_k = np.log(df["black76_F_365"] / df["strike"])
    col = df["black76_log_moneyness_365"]
    both = np.isfinite(ln_f_over_k) & np.isfinite(col)
    dev = float((col[both] - ln_f_over_k[both]).abs().max()) if both.any() else np.inf
    if not dev <= K_SIGN_TOL:
        dev_other = float((col[both] + ln_f_over_k[both]).abs().max()) if both.any() else np.inf
        raise CheckFailed(f"R1 {day}: black76_log_moneyness_365 is not log(F/K) (gap {dev:.3e}; "
                          f"gap from log(K/F) {dev_other:.3e})")
    df["_k"] = -col
    ot = df["option_type"].astype(str).str.strip().str.upper()
    df["_type"] = np.where(ot.isin(["C", "CALL"]), "C", np.where(ot.isin(["P", "PUT"]), "P", ""))
    return df


def branch_a(df: pd.DataFrame, day: str, log: Log) -> pd.DataFrame:
    """The filters of branch A in part 1: usable OTM quotes with a positive bid, finite IV and k,
    and k not exactly 0. Stops if a quote is on the wrong side of F (R2).
    """
    a = df
    a = log.step(day, "A", "black76_is_otm_365 != 1", a, a[a["black76_is_otm_365"] == 1])
    a = log.step(day, "A", "black76_iv_converged_365 != 1", a, a[a["black76_iv_converged_365"] == 1])
    a = log.step(day, "A", "black76_iv_at_bound_365 != 0", a, a[a["black76_iv_at_bound_365"] == 0])
    a = log.step(day, "A", "black76_solver_success_365 != 1", a, a[a["black76_solver_success_365"] == 1])
    a = log.step(day, "A", "black76_near_expiry_flag_365 != 0", a, a[a["black76_near_expiry_flag_365"] == 0])
    a = log.step(day, "A", "bid <= 0 o mancante", a, a[a["bid"] > 0])
    iv, k = a["black76_implied_volatility_365"], a["_k"]
    a = log.step(day, "A", "IV o k non finiti, o IV <= 0", a,
                 a[np.isfinite(iv) & np.isfinite(k) & (iv > 0)])
    a = log.step(day, "A", "k = 0 esatto (ne' put ne' call)", a, a[a["_k"] != 0])
    wrong_side = int((((a["_k"] < 0) & (a["_type"] != "P")) |
                      ((a["_k"] > 0) & (a["_type"] != "C"))).sum())
    if wrong_side:
        raise CheckFailed(f"R2 {day}: {wrong_side} OTM rows whose type does not match the sign of k")
    return a


def nodes_for_minute(puts: pd.DataFrame, calls: pd.DataFrame, sd: float) -> np.ndarray:
    """The IV at the 53 z nodes for one minute: linear interpolation in z along the OTM curve, NaN
    outside the farthest strikes. Stops if two quotes have the same z (R2).
    """
    # The usable puts and calls in z order, which must be strictly increasing.
    z = np.concatenate([puts["_k"].to_numpy(), calls["_k"].to_numpy()]) / sd
    v = np.concatenate([puts["black76_implied_volatility_365"].to_numpy(),
                        calls["black76_implied_volatility_365"].to_numpy()])
    order = np.argsort(z, kind="mergesort")
    z, v = z[order], v[order]
    if np.any(np.diff(z) <= 0):
        raise CheckFailed("R2: z repeated or out of order within a minute")
    # Interpolate only between the farthest strikes.
    out = np.full(len(Z_NODES), np.nan)
    inside = (Z_NODES >= z[0]) & (Z_NODES <= z[-1])
    out[inside] = np.interp(Z_NODES[inside], z, v)
    return out


def surface_nodes_for_day(df: pd.DataFrame, a: pd.DataFrame, day: str, keep_points: bool = False):
    """For each grid time of a day: IV_ATM and the standard deviation as in part 1, and the IV and
    IV / IV_ATM at every node. Also returns one row per minute for the checks and, if keep_points,
    the quotes used (for the 3D figures).
    """
    rows, minute_rows, point_parts = [], [], []
    # At each grid time: tau, the usable puts and calls, and IV_ATM as in part 1.
    for t in GRID_TIMES:
        allt = df[df["quote_time"] == t]
        tau = float(np.nanmedian(allt["black76_T_365"])) if allt["black76_T_365"].notna().any() else np.nan
        u = a[a["quote_time"] == t]
        puts = u[u["_k"] < 0]
        calls = u[u["_k"] > 0]
        iv_atm = np.nan
        if len(puts) and len(calls):
            ip = puts["_k"].idxmax()
            ic = calls["_k"].idxmin()
            k_p, v_p = puts.at[ip, "_k"], puts.at[ip, "black76_implied_volatility_365"]
            k_c, v_c = calls.at[ic, "_k"], calls.at[ic, "black76_implied_volatility_365"]
            iv_atm = v_p + (0.0 - k_p) * (v_c - v_p) / (k_c - k_p)
        # Standard deviation in k, then the IV at the nodes.
        sd = iv_atm * math.sqrt(tau) if np.isfinite(iv_atm) and np.isfinite(tau) and tau > 0 else np.nan
        vals = nodes_for_minute(puts, calls, sd) if np.isfinite(sd) else np.full(len(Z_NODES), np.nan)
        # On the representative days, the quotes used, with their z.
        if keep_points:
            pts = u[["strike", "_type", "_k", "black76_implied_volatility_365"]].copy()
            pts.columns = ["strike", "option_type", "k", "iv"]
            pts["z"] = pts["k"] / sd  # as in the smiles file
            pts["iv_atm"] = iv_atm
            pts["sd_k"] = sd
            pts.insert(0, "grid_time", t)
            pts.insert(0, "quote_date", day)
            point_parts.append(pts.sort_values("k"))
        # One row per minute for the checks, and one row per node.
        minute_rows.append({"quote_date": day, "grid_time": t, "iv_atm": iv_atm, "sd_k": sd,
                            "n_otm_put_usable": len(puts), "n_otm_call_usable": len(calls),
                            "iv_node_0": vals[I_ZERO], "iv_node_m1": vals[I_M1], "iv_node_p1": vals[I_P1]})
        for z, v in zip(Z_NODES, vals):
            rows.append((day, t, float(z), v, v / iv_atm if np.isfinite(v) and np.isfinite(iv_atm) else np.nan))
    nodes = pd.DataFrame(rows, columns=["quote_date", "grid_time", "z", "iv", "iv_rel"])
    points = pd.concat(point_parts, ignore_index=True) if point_parts else None
    return nodes, pd.DataFrame(minute_rows), points


def load_reference_surface() -> pd.DataFrame:
    """Surface by minute written by part 1, indexed by day and grid time, used for R3 and R4."""
    path = DATA_DIR / REFERENCE_FOLDER / REF_SURFACE
    if not path.exists():
        raise CheckFailed(f"reference file missing: {path}")
    # The columns needed, as numbers.
    ref = pd.read_csv(path, dtype=str, keep_default_na=False)
    need = ["quote_date", "grid_time", "iv_atm", "n_otm_put_usable", "n_otm_call_usable",
            "iv_zm1", "iv_zp1", "zm1_status", "zp1_status"]
    missing = [c for c in need if c not in ref.columns]
    if missing:
        raise CheckFailed(f"{REF_SURFACE}: missing columns {missing}")
    for c in ["iv_atm", "iv_zm1", "iv_zp1"]:
        ref[c] = to_float_exact(ref[c])
    for c in ["n_otm_put_usable", "n_otm_call_usable"]:
        ref[c] = to_float_exact(ref[c]).astype(int)
    return ref.set_index(["quote_date", "grid_time"])


def check_against_reference(minutes: pd.DataFrame, ref: pd.DataFrame, day: str) -> dict:
    """R3 and R4 for one day: usable strikes, IV_ATM and the node at z = 0 equal to part 1, and the
    nodes at z = -1 and +1 equal to part 1 where it has them. Returns the largest relative gaps.
    """
    worst = {"r3_iv_atm": 0.0, "r4_zm1": 0.0, "r4_zp1": 0.0, "n_r4_zm1": 0, "n_r4_zp1": 0}
    # Minute by minute: the point must exist in part 1, with the same usable strikes.
    for _, m in minutes.iterrows():
        key = (m["quote_date"], m["grid_time"])
        if key not in ref.index:
            raise CheckFailed(f"R3 {day} {m['grid_time']}: point missing from {REF_SURFACE}")
        r = ref.loc[key]
        if int(m["n_otm_put_usable"]) != int(r["n_otm_put_usable"]) or \
           int(m["n_otm_call_usable"]) != int(r["n_otm_call_usable"]):
            raise CheckFailed(f"R3 {day} {m['grid_time']}: usable strikes {m['n_otm_put_usable']}/"
                              f"{m['n_otm_call_usable']} against {r['n_otm_put_usable']}/{r['n_otm_call_usable']}")
        # R3: IV_ATM and the node at z = 0 against IV_ATM of part 1.
        d0 = max(rel_diff(m["iv_atm"], r["iv_atm"]), rel_diff(m["iv_node_0"], r["iv_atm"]))
        if d0 > REPRO_TOL:
            raise CheckFailed(f"R3 {day} {m['grid_time']}: IV_ATM {float(m['iv_atm'])!r} / node 0 "
                              f"{float(m['iv_node_0'])!r} against {float(r['iv_atm'])!r}")
        worst["r3_iv_atm"] = max(worst["r3_iv_atm"], d0)
        # R4: the nodes at z = -1 and +1, where part 1 has a value.
        for node, col, st, wk in [("iv_node_m1", "iv_zm1", "zm1_status", "zm1"),
                                  ("iv_node_p1", "iv_zp1", "zp1_status", "zp1")]:
            if str(r[st]).strip() == "ok":
                d = rel_diff(m[node], r[col])
                if d > REPRO_TOL:
                    raise CheckFailed(f"R4 {day} {m['grid_time']}: node {wk} {float(m[node])!r} "
                                      f"against {float(r[col])!r}")
                worst[f"r4_{wk}"] = max(worst[f"r4_{wk}"], d)
                worst[f"n_r4_{wk}"] += 1
    return worst


def check_filter_log(log_df: pd.DataFrame) -> str:
    """R5: the filter totals of the reading and of branch A must match the log of part 1. Returns a
    line saying the check passed, or that it could not be run.
    """
    path = DATA_DIR / REFERENCE_FOLDER / REF_FILTER_LOG
    if not path.exists():
        return f"R5 non eseguito: manca {path}"
    # Totals by branch and step, here and in part 1.
    ref = pd.read_csv(path, dtype=str, keep_default_na=False)
    ref = ref[ref["branch"].isin(["lettura", "A"])].copy()
    for c in ["rows_before", "rows_removed", "rows_after"]:
        ref[c] = to_float_exact(ref[c]).astype(np.int64)
    ref = ref.set_index(["branch", "step"])[["rows_before", "rows_removed", "rows_after"]]
    mine = log_df.groupby(["branch", "step"], sort=False)[["rows_before", "rows_removed", "rows_after"]].sum()
    mine = mine.astype(np.int64)
    # Every step must be in both logs, with the same counts.
    for key, r in mine.iterrows():
        if key not in ref.index:
            raise CheckFailed(f"R5: step {key} missing from the reference log")
        if tuple(r) != tuple(ref.loc[key]):
            raise CheckFailed(f"R5: step {key}: {tuple(r)} against {tuple(ref.loc[key])}")
    extra = [k for k in ref.index if k not in mine.index]
    if extra:
        raise CheckFailed(f"R5: steps of the reference not found: {extra}")
    return f"R5 superato: totali dei filtri identici a {REFERENCE_FOLDER}"


def load_smiles():
    """The three representative days and the points of Figure A1, written by part 1."""
    path = DATA_DIR / REFERENCE_FOLDER / REF_SMILES
    if not path.exists():
        raise CheckFailed(f"smiles file missing: {path}")
    # The columns needed, as numbers; three days and the three smile minutes.
    sm = pd.read_csv(path, dtype=str, keep_default_na=False)
    need = ["quote_date", "day_role", "grid_time", "option_type", "k", "iv", "z", "iv_atm"]
    missing = [c for c in need if c not in sm.columns]
    if missing:
        raise CheckFailed(f"{REF_SMILES}: missing columns {missing}")
    for c in ["k", "iv", "z", "iv_atm"]:
        sm[c] = to_float_exact(sm[c])
    days = sorted(sm["quote_date"].unique())
    if len(days) != 3 or sorted(sm["grid_time"].unique()) != SMILE_TIMES:
        raise CheckFailed(f"{REF_SMILES}: expected 3 sessions and the minutes {SMILE_TIMES}")
    return days, sm


def check_points_against_smiles(points: pd.DataFrame, sm: pd.DataFrame) -> str:
    """R7: at the smile minutes the surface uses the same strikes, with the same values, as Figure
    A1.
    """
    worst, n = 0.0, 0
    # Day by day and minute by minute: the same number of points and types, then the values.
    for (day, t), ref in sm.groupby(["quote_date", "grid_time"], sort=True):
        mine = points[(points["quote_date"] == day) & (points["grid_time"] == t)].sort_values("k")
        ref = ref.sort_values("k")
        if len(mine) != len(ref):
            raise CheckFailed(f"R7 {day} {t}: {len(mine)} points against {len(ref)} in Figure A1")
        if list(mine["option_type"]) != list(ref["option_type"].str.strip().str.upper()):
            raise CheckFailed(f"R7 {day} {t}: option types differ from those of Figure A1")
        for c in ["k", "z", "iv", "iv_atm"]:
            a = mine[c].to_numpy(dtype=float)
            b = ref[c].to_numpy(dtype=float)
            d = np.abs(a - b) / np.maximum(np.abs(b), 1e-300)
            d = float(d.max()) if len(d) else 0.0
            if not d <= REPRO_TOL:
                raise CheckFailed(f"R7 {day} {t}: column {c}, relative gap {d:.3e}")
            worst = max(worst, d)
        n += len(ref)
    return f"R7 superato: {n} punti ai minuti degli smile identici alla figura A1, max {worst:.1e}"


def aggregate_heatmap(nodes: pd.DataFrame) -> pd.DataFrame:
    """Quartiles by grid time and z node over the days (all days, outside April, April), with a
    flag for the cells that have a value in at least half of the sessions.
    """
    nodes = nodes.copy()
    # April or not, then the quartiles for each sample.
    nodes["sample"] = np.where(nodes["quote_date"].str[5:7] == "04", "april", "non_april")
    parts = []
    for sample_name, frame in [("all", nodes), ("non_april", nodes[nodes["sample"] == "non_april"]),
                               ("april", nodes[nodes["sample"] == "april"])]:
        n_sessions = int(frame["quote_date"].nunique())
        need = int(math.ceil(COVERAGE_SHARE * n_sessions))
        for (t, z), g in frame.groupby(["grid_time", "z"], sort=True):
            n = int(g["iv"].notna().sum())
            parts.append({"sample": sample_name, "grid_time": t, "z": z,
                          "n_sessions": n_sessions, "n_days": n,
                          "coverage_ok": bool(n >= need),
                          "iv_p25": q(g["iv"], .25), "iv_median": q(g["iv"], .5), "iv_p75": q(g["iv"], .75),
                          "iv_rel_p25": q(g["iv_rel"], .25), "iv_rel_median": q(g["iv_rel"], .5),
                          "iv_rel_p75": q(g["iv_rel"], .75)})
    return pd.DataFrame(parts)


def surface_iv_heatmap(only_dates=None):
    """Part 4: the IV surface on the fixed z grid for every regular day, checked against part 1
    (R1-R5, R7). Writes the nodes by day, their quartiles, the points of the representative days,
    the filter log and a summary. only_dates limits the run to some dates (by default every regular
    session).
    """
    t0 = time.time()
    # The representative days, and the per-contract files of the year.
    rep_days, smiles = load_smiles()
    files = {}
    for p in sorted(B76_DIR.glob("02_0DTE_*_black76_365.csv")):
        m = FILE_RE.match(p.name)
        if m and m.group(1) == str(YEAR):
            files[f"{m.group(1)}-{m.group(2)}-{m.group(3)}"] = p
    if only_dates is None and len(files) != EXPECTED_FILES:
        raise CheckFailed(f"per-contract files found {len(files)}, expected {EXPECTED_FILES}")
    # The regular days (or only_dates).
    days = [d for d in sorted(files) if d not in EARLY_CLOSES]
    if only_dates is not None:
        days = [d for d in days if d in only_dates]
        if not days:
            raise CheckFailed("none of the requested dates is a regular session with a file")
    elif len(days) != EXPECTED_REGULAR:
        raise CheckFailed(f"regular sessions among the files {len(days)}, expected {EXPECTED_REGULAR}")

    # Surface of part 1; the early closes are logged as skipped.
    ref = load_reference_surface()
    log = Log()
    for d in sorted(set(files) & EARLY_CLOSES):
        log.rows.append((d, "lettura", "chiusura anticipata esclusa (file non letto)", 0, 0, 0))

    # Day by day: reading, branch A, nodes, and R3-R4 against part 1.
    all_nodes, worst_rows, all_points = [], [], []
    for i, day in enumerate(days, 1):
        df = read_day_heatmap(files[day], day, log)
        a = branch_a(df, day, log)
        nodes, minutes, points = surface_nodes_for_day(df, a, day, keep_points=day in rep_days)
        if points is not None:
            all_points.append(points)
        worst = check_against_reference(minutes, ref, day)
        worst["quote_date"] = day
        worst_rows.append(worst)
        all_nodes.append(nodes)
        print(f"[{i:3d}/{len(days)}] {day} | R3 {worst['r3_iv_atm']:.1e} | R4 {max(worst['r4_zm1'], worst['r4_zp1']):.1e} "
              f"| {time.time() - t0:6.0f} s", flush=True)

    # R5 on the whole year; a test run on a few dates skips it.
    log_df = pd.DataFrame(log.rows, columns=["quote_date", "branch", "step", "rows_before",
                                             "rows_removed", "rows_after"])
    r5 = check_filter_log(log_df) if only_dates is None else "R5 non eseguito: run di prova su poche date"

    nodes = pd.concat(all_nodes, ignore_index=True)
    r6 = R6_NOT_RUN

    # R7 and the points of the representative days, unless a test run leaves them out.
    missing_rep = sorted(set(rep_days) - set(days))
    if missing_rep and only_dates is None:
        raise CheckFailed(f"representative sessions not processed: {missing_rep}")
    if missing_rep:  # a test run on a few dates without the three days
        r7 = "R7 non eseguito: run di prova senza le tre sessioni rappresentative"
        print(r7, flush=True)
    else:
        points = pd.concat(all_points, ignore_index=True)
        r7 = check_points_against_smiles(points, smiles)
        print(r7, flush=True)
        points.to_csv(OUTPUT_DIR / f"{OUTPUT_FILE_PREFIX}iv_surface_points_repdays_{YEAR}.csv", index=False)
        pts_summary = {"days": ",".join(rep_days), "n_points": len(points),
                       "n_minutes_with_atm": int(points.groupby(["quote_date", "grid_time"])["iv_atm"].first().notna().sum()),
                       "r3_max_reldiff_iv_atm": float(pd.DataFrame(worst_rows)["r3_iv_atm"].max()),
                       "r6": r6, "r7": r7}
        pd.DataFrame([pts_summary]).to_csv(OUTPUT_DIR / f"{OUTPUT_FILE_PREFIX}iv_surface_points_checks_{YEAR}.csv", index=False)
    # Nodes by day, quartiles, and the filter log summed over the year.
    nodes.to_csv(OUTPUT_DIR / f"{OUTPUT_FILE_PREFIX}iv_surface_by_z_by_day_{YEAR}.csv", index=False)
    agg = aggregate_heatmap(nodes)
    agg.to_csv(OUTPUT_DIR / f"{OUTPUT_FILE_PREFIX}iv_surface_by_z_agg_{YEAR}.csv", index=False)
    tot = log_df.groupby(["branch", "step"], sort=False)[["rows_before", "rows_removed", "rows_after"]].sum().reset_index()
    tot.to_csv(OUTPUT_DIR / f"{OUTPUT_FILE_PREFIX}iv_surface_filter_log_{YEAR}.csv", index=False)

    # Summary of the checks.
    w = pd.DataFrame(worst_rows)
    allg = agg[agg["sample"] == "all"]
    summary = {
        "n_days_processed": len(days),
        "full_run": only_dates is None,
        "n_z_nodes": len(Z_NODES), "z_min": float(Z_NODES[0]), "z_max": float(Z_NODES[-1]),
        "r3_max_reldiff_iv_atm": float(w["r3_iv_atm"].max()),
        "r4_max_reldiff_zm1": float(w["r4_zm1"].max()), "r4_n_compared_zm1": int(w["n_r4_zm1"].sum()),
        "r4_max_reldiff_zp1": float(w["r4_zp1"].max()), "r4_n_compared_zp1": int(w["n_r4_zp1"].sum()),
        "r5": r5,
        "r6": r6,
        "r7": r7,
        "n_cells_all": int(len(allg)), "n_cells_all_coverage_ok": int(allg["coverage_ok"].sum()),
        "elapsed_minutes": (time.time() - t0) / 60.0,
    }
    pd.DataFrame([summary]).to_csv(OUTPUT_DIR / f"{OUTPUT_FILE_PREFIX}iv_surface_checks_summary_{YEAR}.csv", index=False)

    print("\nFilters, totals:")
    print(tot.to_string(index=False))
    print("\nSummary:")
    print(pd.Series(summary).to_string())
    print(f"\nWritten to {OUTPUT_DIR}")


# Part 5: Tables 2.1 and 2.2 and the numbers of Chapter 2.
#
# Builds Tables 2.1 and 2.2 and the numbers in the text of Chapter 2 from the outputs of parts 1-4
# and of other scripts, with no new estimate, and compares them with the values printed in the
# thesis.
#
# Input files.
MFIV_EOS = ("03_mfiv", "03_mfiv_end_of_session_2025_all.csv")
SURF_AGG = ("10_surface_descriptives", "10_surface_agg_2025.csv")
SURF_MIN = ("10_surface_descriptives", "10_surface_by_minute_2025.csv")
GAM_AGG = ("10_surface_descriptives", "10_gamma_moneyness_agg_2025.csv")
GAM_SHARES = ("10_surface_descriptives", "10_gamma_moneyness_shares_2025.csv")
SMILES = ("10_surface_descriptives", "10_smiles_representative_days_2025.csv")
CHECKS_SURFACE = ("10_surface_descriptives", "10_surface_descriptives_checks_summary_2025.csv")
PROFILE_SUMMARY = ("10_surface_descriptives", "10_gamma_time_profile_checks_summary_2025.csv")
PROFILE_BY_DAY = ("10_surface_descriptives", "10_gamma_time_profile_checks_by_day_2025.csv")
VENDOR_AGG = ("10_surface_descriptives", "10_vendor_vs_own_agg_2025.csv")
POINTS_HEATMAP = ("10_surface_descriptives", "10_iv_surface_points_repdays_2025.csv")
SPACING_NEAR_F = ("09_appendix_a_checks", "09_strike_spacing_near_forward_2025.csv")

# Output files.
OUT_T21 = "10_table_2_1_2025.csv"
OUT_T22 = "10_table_2_2_2025.csv"
OUT_HALF_SD = "10_half_sd_strike_count_by_time_2025.csv"
OUT_TEXT = "10_text_numbers_2025.csv"
OUT_CHECK = "10_thesis_check.csv"

# Representative days, the times of Table 2.1, and the constants used in the text.
REP_DAYS = {"median_RV": "2025-09-25", "p90_RV": "2025-04-15", "max_RV": "2025-04-07"}
TABLE_TIMES = ["09:40:00", "12:00:00", "15:00:00", "15:50:00"]
Z_RANGE = (-8.0, 5.0)  # range of Fig. 2.1 (17_Figures.py)
JT_BENCHMARK_SD = 0.35  # Jiang and Tian (2005), Section 3.1
STRIKE_SPACING = 5.0
# "Strikes 5 points apart near the money" holds if, among the 8 listed strikes closest to the
# forward, the spacing is never below 5 points and is 5 everywhere in at least 99% of the points
# (session x minute); the exceptions are listed in the note.
SPACING_SHARE_MIN = 0.99
SEVERAL_MIN = 2.0  # "several times" read as at least 2 times

# Signed bands -> the |z| bands of Table 2.2.
FOLD = {"(-0.5,0]": "0 to 0.5", "(0,0.5]": "0 to 0.5",
        "(-1,-0.5]": "0.5 to 1", "(0.5,1]": "0.5 to 1",
        "(-2,-1]": "1 to 2", "(1,2]": "1 to 2",
        "(-3,-2]": "2 to 3", "(2,3]": "2 to 3",
        "(-inf,-3]": "Beyond 3", "(3,inf)": "Beyond 3"}
ABS_BUCKETS = ["0 to 0.5", "0.5 to 1", "1 to 2", "2 to 3", "Beyond 3"]
NEAR_BUCKETS = ["(-0.5,0]", "(0,0.5]"]
SOURCE_NAMES = {"Vendor": "CBOE_gamma", "Black76": "Black76_gamma"}

# Values as printed in the thesis.
#
# Table 2.1: (row, sample, column, decimals) -> values at 09:40, 12:00, 15:00 and 15:50.
THESIS_T21 = [
    ("IV_ATM, 247 regular sessions", "all", "iv_atm_median", 3, [0.220, 0.189, 0.201, 0.300]),
    ("IV_ATM, 226 sessions outside April", "non_april", "iv_atm_median", 3, [0.209, 0.183, 0.189, 0.280]),
    ("IV_ATM, 21 April sessions", "april", "iv_atm_median", 3, [0.511, 0.472, 0.444, 0.640]),
    ("Skew, IV(-1) - IV(+1)", "all", "skew_median", 3, [0.049, 0.038, 0.021, 0.015]),
    ("Curvature, IV(-1) + IV(+1) - 2 IV_ATM", "all", "curvature_median", 3, [0.009, 0.016, 0.022, 0.024]),
    ("Usable OTM puts", "all", "n_otm_put_usable_median", 0, [62, 48, 21, 6]),
    ("Usable OTM calls", "all", "n_otm_call_usable_median", 0, [25, 20, 10, 4]),
    ("One standard deviation, index points", "all", "sd_points_median", 1, [36.9, 25.5, 13.2, 8.2]),
]
THESIS_T21_MINIMA = [("all", 0.180, "14:10"), ("non_april", 0.175, "13:40"), ("april", 0.427, "14:50")]
THESIS_T21_N_1550 = 246
THESIS_T21_SIZES = {"all": 247, "non_april": 226, "april": 21}

# Table 2.2: (panel, source, time) -> values for 0-0.5, 0.5-1, 1-2, 2-3 and beyond 3.
THESIS_T22 = {
    ("A", "Vendor", "09:40:00"): [0.352, 0.278, 0.256, 0.068, 0.046],
    ("A", "Vendor", "15:50:00"): [0.290, 0.226, 0.232, 0.090, 0.161],
    ("A", "Black76", "09:40:00"): [0.350, 0.277, 0.259, 0.069, 0.045],
    ("A", "Black76", "15:50:00"): [0.313, 0.248, 0.253, 0.079, 0.107],
    ("B", "Vendor", "09:40:00"): [0.437, 0.266, 0.251, 0.037, 0.009],
    ("B", "Vendor", "15:50:00"): [0.477, 0.303, 0.188, 0.026, 0.006],
    ("B", "Black76", "09:40:00"): [0.437, 0.265, 0.251, 0.037, 0.009],
    ("B", "Black76", "15:50:00"): [0.476, 0.305, 0.190, 0.025, 0.005],
}
THESIS_T22_STRIKES = {("Vendor", "09:40:00"): 4, ("Vendor", "15:50:00"): 1,
                      ("Black76", "09:40:00"): 4, ("Black76", "15:50:00"): 1}
PANEL_COL = {"A": "share_gamma_oi", "B": "share_gamma_vol"}

# Numbers in the text of Chapter 2.
THESIS_TEXT = {
    "sd_points_0940": 37, "sd_points_1550": 8,
    "atm_factor": 6,
    "smile_strikes_outside": 27, "smile_strikes_total": 959,
    "stress_wing_max": 3.4, "stress_wing_time": "10:40", "stress_12_outer": 2.7,
    "d1_term_0940": 0.003,
    "half_sd_morning": 4, "half_sd_afternoon": 1,
    "wing_ratio_1550": 1.65,
    "hoi_median_b76": 0.0661, "hoi_median_vendor": 0.0658, "hoi_corr": 0.998,
}


def fmt_dec(x, d):
    """x as text with d decimals."""
    return f"{x:.{d}f}"


def same_dec(x, t, d):
    """Equal at the printed precision: both values rounded to d decimals and compared as text."""
    return fmt_dec(float(x), d) == fmt_dec(float(t), d)


def hhmm(t):
    """HH:MM from an HH:MM:SS time."""
    return str(t)[:5]


def surface_text_numbers():
    """Part 5: Tables 2.1 and 2.2 and the numbers in the text of Chapter 2, taken from the outputs
    of parts 1-4 and of steps 03, 07 and 09 with no new estimate, and compared with the values
    printed in the thesis. Writes the two tables, the strike counts of the half-SD bands, the
    numbers of the text and the check against the thesis.
    """
    t0 = time.time()
    print("=" * 140)
    print("PART 5: SURFACE TEXT NUMBERS: Tables 2.1 and 2.2 and the numbers in the text of Chapter 2")
    print("=" * 140)

    # Every input must be there.
    for pair in (MFIV_EOS, DAILY_PANEL, SURF_AGG, SURF_MIN, GAM_AGG, GAM_SHARES, SMILES, CHECKS_SURFACE,
                 PROFILE_SUMMARY, PROFILE_BY_DAY, VENDOR_AGG, POINTS_HEATMAP, SPACING_NEAR_F):
        require(path(pair))

    surf_agg = pd.read_csv(path(SURF_AGG))
    surf_min = pd.read_csv(path(SURF_MIN))
    gam_agg = pd.read_csv(path(GAM_AGG))
    gam_sh = pd.read_csv(path(GAM_SHARES))
    smiles = pd.read_csv(path(SMILES))
    checks21 = pd.read_csv(path(CHECKS_SURFACE)).iloc[0]  # from part 1
    prof_sum = pd.read_csv(path(PROFILE_SUMMARY)).set_index("gamma_source")
    prof_day = pd.read_csv(path(PROFILE_BY_DAY))
    vendor_agg = pd.read_csv(path(VENDOR_AGG))
    pts = pd.read_csv(path(POINTS_HEATMAP))
    spacing = pd.read_csv(path(SPACING_NEAR_F))
    panel = pd.read_csv(path(DAILY_PANEL))
    eos = pd.read_csv(path(MFIV_EOS))

    # The surface by minute must hold the 247 regular sessions and no early close.
    if surf_min["quote_date"].nunique() != EXPECTED_REGULAR:
        raise CheckFailed(f"10_surface_by_minute: {surf_min['quote_date'].nunique()} sessions, expected {EXPECTED_REGULAR}")
    if set(surf_min["quote_date"]) & EARLY_CLOSES:
        raise CheckFailed("10_surface_by_minute contains early closes")

    # Two lists: the check against the thesis, and the numbers of the text with their sources.
    check, text = [], []

    def add(pagina, voce, tesi, calc, precisione, ok, nota=""):
        """Add one item to the check against the thesis."""
        check.append({"pagina": pagina, "voce": voce, "valore_tesi": tesi,
                      "valore_calcolato": calc, "precisione": precisione,
                      "esito": "OK" if ok else "DIVERSO", "nota": nota})

    def note(voce, valore, fonte):
        """Add one number of the text, with its source and definition."""
        text.append({"voce": voce, "valore": valore, "fonte_e_definizione": fonte})

    # p. 7: the strip fails its validity rule near the close; strike spacing in standard
    # deviations.
    eos_reg = eos[~eos["quote_date"].isin(EARLY_CLOSES)]
    if len(eos_reg) != EXPECTED_REGULAR:
        raise CheckFailed(f"03 end of session: {len(eos_reg)} regular sessions")
    n_fail = int((eos_reg["mfiv_flag"] != "ok").sum())
    note("sedute regolari con strip non valida all'ultimo minuto (15:55)", n_fail,
         "03_mfiv_end_of_session_2025_all.csv, mfiv_flag != ok")
    add(7, "near the close the strip fails its validity rule on most sessions", "most sessions",
        f"{n_fail}/{len(eos_reg)}", "> 50% delle sedute", n_fail > len(eos_reg) / 2, "alle 15:55")

    # 5 points in standard deviations at 15:00, against the 0.35 SD benchmark.
    sd = surf_agg[surf_agg["sample"] == "all"].set_index("grid_time")["sd_points_median"]
    spacing_sd_1500 = STRIKE_SPACING / sd["15:00:00"]
    note("distanza di 5 punti in deviazioni standard alle 15:00", spacing_sd_1500,
         "5 / sd_points_median (21_surface_agg, all)")
    add(7, "strike spacing exceeds the numerical benchmark (0.35 SD) of Section 3.1", "> 0.35 SD",
        round(spacing_sd_1500, 3), "confronto", spacing_sd_1500 > JT_BENCHMARK_SD,
        f"5 punti / {sd['15:00:00']:.1f} punti alle 15:00")

    # p. 10: one standard deviation in index points; strike spacing.
    for t, key in (("09:40:00", "sd_points_0940"), ("15:50:00", "sd_points_1550")):
        add(10, f"one standard deviation, median index points at {hhmm(t)}", THESIS_TEXT[key],
            round(float(sd[t]), 3), "intero", same_dec(sd[t], THESIS_TEXT[key], 0))

    # Spacing among the 8 listed strikes closest to the forward: the share of points where it is 5
    # everywhere, whether it is ever finer, and the exceptions.
    sp_reg = spacing[~spacing["quote_date"].isin(EARLY_CLOSES)]
    if sp_reg["quote_date"].nunique() != EXPECTED_REGULAR:
        raise CheckFailed("09_strike_spacing: unexpected number of regular sessions")
    all5 = (sp_reg["gap_min"] == STRIKE_SPACING) & (sp_reg["gap_max"] == STRIKE_SPACING)
    share5 = float(all5.mean())
    never_finer = bool((sp_reg["gap_min"] == STRIKE_SPACING).all())
    exc = sp_reg[~all5].groupby("quote_date").agg(n=("grid_time", "size"), gmax=("gap_max", "max"),
                                                  t0=("grid_time", "min"))
    exc_txt = "; ".join(f"{d} da {hhmm(r.t0)} ({r.n} punti, distanza max {r.gmax:g})" for d, r in exc.iterrows())
    note("quota di (seduta, punto di griglia) con strike a 5 punti fra gli 8 piu' vicini al forward",
         share5, "09_strike_spacing_near_forward_2025.csv, gap_min = gap_max = 5, sedute regolari; "
         f"eccezioni: {exc_txt or 'nessuna'}")
    add(10, "strikes 5 points apart near the money", 5,
        f"{share5:.4f} dei {len(sp_reg)} punti con tutte le distanze = 5; distanza minima sempre 5: {never_finer}",
        f"distanza minima 5 ovunque e quota >= {SPACING_SHARE_MIN:.0%}",
        never_finer and share5 >= SPACING_SHARE_MIN,
        "4 strike quotati per lato attorno al forward, 38 punti di griglia, 247 sedute; "
        f"eccezioni (uno strike non quotato vicino al forward): {exc_txt or 'nessuna'}")

    # p. 11: Table 2.1, its note (the minimum of IV_ATM, the sessions at 15:50) and the number of
    # sessions.
    t21_rows = []
    for label, sample, col, dec, vals in THESIS_T21:
        s = surf_agg[surf_agg["sample"] == sample].set_index("grid_time")
        for t, tv in zip(TABLE_TIMES, vals):
            cv = float(s.loc[t, col])
            t21_rows.append({"riga": label, "campione": sample, "grid_time": t, "valore": cv})
            add(11, f"Tab. 2.1 {label}, {hhmm(t)}", tv, round(cv, 6), f"{dec} decimali",
                same_dec(cv, tv, dec))
    for sample, tv, tt in THESIS_T21_MINIMA:
        s = surf_agg[surf_agg["sample"] == sample]
        i = s["iv_atm_median"].idxmin()
        cv, ct = float(s.loc[i, "iv_atm_median"]), hhmm(s.loc[i, "grid_time"])
        add(11, f"Tab. 2.1 nota: minimo di IV_ATM ({sample})", f"{tv:.3f} at {tt}",
            f"{cv:.6f} at {ct}", "3 decimali e minuto", same_dec(cv, tv, 3) and ct == tt)
        t21_rows.append({"riga": "minimo IV_ATM", "campione": sample, "grid_time": ct + ":00", "valore": cv})
    s = surf_agg[surf_agg["sample"] == "all"].set_index("grid_time")
    n_sk, n_cu = int(s.loc["15:50:00", "n_skew"]), int(s.loc["15:50:00", "n_curvature"])
    add(11, "Tab. 2.1 nota: skew e curvature alle 15:50 su 246 sedute", THESIS_T21_N_1550,
        f"{n_sk}/{n_cu}", "intero", n_sk == n_cu == THESIS_T21_N_1550)
    for sample, n in THESIS_T21_SIZES.items():
        nd = sorted(surf_agg.loc[surf_agg["sample"] == sample, "n_days"].unique())
        add(11, f"Tab. 2.1 numero di sedute ({sample})", n, ";".join(map(str, nd)), "intero", nd == [n])

    # p. 11: the representative sessions, picked again from the daily panel and compared with part
    # 1.
    reg = panel[panel["is_early_close"] == 0].sort_values(["RV_t", "quote_date"], kind="mergesort").reset_index(drop=True)
    if len(reg) != EXPECTED_REGULAR:
        raise CheckFailed(f"daily panel: {len(reg)} regular sessions")
    rank_med, rank_p90 = math.ceil(0.5 * len(reg)), math.ceil(0.9 * len(reg))
    picked = {"median_RV": (reg.loc[rank_med - 1, "quote_date"], rank_med),
              "p90_RV": (reg.loc[rank_p90 - 1, "quote_date"], rank_p90),
              "max_RV": (reg.loc[len(reg) - 1, "quote_date"], len(reg))}
    for role, (d, rk) in picked.items():
        in21 = str(checks21.get(f"rep_{role}" if role != "max_RV" else "rep_stress_2025_04_07", ""))
        note(f"seduta rappresentativa {role}", f"{d} (rango {rk} di {len(reg)})",
             "07_daily_regression_panel_2025.csv, RV_t, nearest rank; parte 1: " + in21)
        add(11, f"seduta scelta per RV giornaliera: {role}", REP_DAYS[role], f"{d} (rango {rk})", "data",
            d == REP_DAYS[role] and in21.startswith(REP_DAYS[role]))

    # IV_ATM and the call wing net of level on the three days; the IV_ATM of the smiles must be the
    # same.
    rep = surf_min[surf_min["quote_date"].isin(REP_DAYS.values())].copy()
    rep["call_wing_net"] = rep["iv_zp1"] - rep["iv_atm"]
    atm = rep.pivot(index="grid_time", columns="quote_date", values="iv_atm")
    cw = rep.pivot(index="grid_time", columns="quote_date", values="call_wing_net")
    smile_atm = smiles.groupby(["quote_date", "grid_time"])["iv_atm"].first().unstack("quote_date")
    if (smile_atm.loc[SMILE_TIMES, list(REP_DAYS.values())] - atm.loc[SMILE_TIMES, list(REP_DAYS.values())]).abs().max().max() > 1e-12:
        raise CheckFailed("IV_ATM of the smiles (part 1) differs from the one in 10_surface_by_minute")
    # ATM level, largest over smallest across the three days.
    for t in SMILE_TIMES:
        ratio = float(atm.loc[t].max() / atm.loc[t].min())
        note(f"rapporto max/min IV_ATM fra le tre sedute alle {hhmm(t)}", ratio,
             "10_surface_by_minute_2025.csv, iv_atm")
        add(11, f"ATM level differs by a factor of about six ({hhmm(t)})", THESIS_TEXT["atm_factor"],
            round(ratio, 2), "intero", round(ratio) == THESIS_TEXT["atm_factor"],
            f"{atm.loc[t].idxmax()} / {atm.loc[t].idxmin()}")
    # IV_ATM from 15:00 to 15:50 on each day.
    for role, d in REP_DAYS.items():
        a0, a1 = float(atm.loc["15:00:00", d]), float(atm.loc["15:50:00", d])
        add(11, f"IV_ATM rises in the last fifty minutes: {d}", "sale", f"{a0:.3f} -> {a1:.3f}",
            "15:00 -> 15:50", a1 > a0)
    # Call wing net of level from 09:40 to 15:00, on each day and as the median across sessions.
    for role, d in REP_DAYS.items():
        c0, c1 = float(cw.loc["09:40:00", d]), float(cw.loc["15:00:00", d])
        add(11, f"call wing net of level rises 09:40 -> 15:00: {d}", "sale", f"{c0:+.4f} -> {c1:+.4f}",
            "IV(+1) - IV_ATM", c1 > c0)
    allcw = surf_min.assign(cwn=surf_min["iv_zp1"] - surf_min["iv_atm"]).groupby("grid_time")["cwn"].median()
    add(11, "call wing net of level rises 09:40 -> 15:00: median across sessions", "sale",
        f"{allcw['09:40:00']:+.4f} -> {allcw['15:00:00']:+.4f}", "IV(+1) - IV_ATM, mediana",
        allcw["15:00:00"] > allcw["09:40:00"])

    # p. 12: usable strikes in the smiles of Fig. 2.1, and the surface of 7 April.
    n_smile = len(smiles)
    n_out = int(((smiles["z"] < Z_RANGE[0]) | (smiles["z"] > Z_RANGE[1])).sum())
    n_pts_smile = int(pts["grid_time"].isin(SMILE_TIMES).sum())
    note("strike OTM utilizzabili negli smile della Fig. 2.1", n_smile,
         f"10_smiles_representative_days_2025.csv; 24 ai tre minuti: {n_pts_smile}")
    note("di cui fuori da z in [-8, 5]", n_out, "10_smiles_representative_days_2025.csv, z")
    add(12, "Fig. 2.1: usable OTM strikes in the smiles", THESIS_TEXT["smile_strikes_total"], n_smile, "intero",
        n_smile == THESIS_TEXT["smile_strikes_total"] == n_pts_smile)
    add(12, "Fig. 2.1: of which outside z in [-8, 5]", THESIS_TEXT["smile_strikes_outside"], n_out, "intero",
        n_out == THESIS_TEXT["smile_strikes_outside"])

    # 7 April: the highest point of the surface in the range of the figure, and the outermost
    # strike of the 12:00 smile.
    st = pts[(pts["quote_date"] == STRESS_DAY) & (pts["z"] >= Z_RANGE[0]) & (pts["z"] <= Z_RANGE[1])]
    i = st["iv"].idxmax()
    top = st.loc[i]
    n_times_top = int(st.loc[st["strike"] == top["strike"], "grid_time"].nunique())
    s12 = st[(st["grid_time"] == "12:00:00") & (st["option_type"] == "P")].sort_values("z")
    outer12 = s12.iloc[0]
    note("7 aprile: punto piu' alto della superficie (z in [-8, 5])",
         f"{top['iv']:.4f} alle {hhmm(top['grid_time'])}, strike {top['strike']:.0f} {top['option_type']}, "
         f"z {top['z']:.2f}, utilizzabile in {n_times_top} punto/i di griglia",
         "10_iv_surface_points_repdays_2025.csv")
    note("7 aprile: strike piu' esterno dello smile delle 12:00",
         f"{outer12['iv']:.4f}, strike {outer12['strike']:.0f} P, z {outer12['z']:.2f}",
         "10_iv_surface_points_repdays_2025.csv")
    add(12, "7 April: far put wing reaches 3.4 at 10:40", f"{THESIS_TEXT['stress_wing_max']} at "
        f"{THESIS_TEXT['stress_wing_time']}", f"{top['iv']:.4f} at {hhmm(top['grid_time'])}",
        "1 decimale e minuto", same_dec(top["iv"], THESIS_TEXT["stress_wing_max"], 1)
        and hhmm(top["grid_time"]) == THESIS_TEXT["stress_wing_time"])
    add(12, "7 April: on a strike usable at that grid point only", 1, n_times_top, "intero",
        n_times_top == 1, f"strike {top['strike']:.0f} {top['option_type']}")
    add(12, "7 April: outermost strike of the 12:00 smile", THESIS_TEXT["stress_12_outer"],
        round(float(outer12["iv"]), 4), "1 decimale", same_dec(outer12["iv"], THESIS_TEXT["stress_12_outer"], 1),
        f"strike {outer12['strike']:.0f} P")

    # p. 14: the second term of d1, and H_OI "several times" more concentrated near expiry.
    d1 = surf_min.assign(t=surf_min["sd_k"] / 2.0).groupby("grid_time")["t"].median()
    note("secondo termine di d1 (mediana di sd_k / 2) alle 09:40", float(d1["09:40:00"]),
         "10_surface_by_minute_2025.csv, sd_k = IV_ATM * sqrt(tau)")
    add(14, "d1 second term at 09:40", THESIS_TEXT["d1_term_0940"], round(float(d1["09:40:00"]), 6), "3 decimali",
        same_dec(d1["09:40:00"], THESIS_TEXT["d1_term_0940"], 3))
    later = d1.drop("09:40:00")
    add(14, "d1 second term smaller after 09:40", "minore", f"max dopo 09:40 = {later.max():.5f}", "confronto",
        bool((later < d1["09:40:00"]).all()))
    # H_OI at the close over its daily median, median over the sessions, for each source.
    for src_lab, src in SOURCE_NAMES.items():
        ratio = float(prof_sum.loc[src, "ratio_median_ok_regular"])
        lvl = float(prof_sum.loc[src, "profile_level_close_over_median"])
        note(f"H_OI alla chiusura / mediana giornaliera, mediana sulle sedute ({src_lab})", ratio,
             "10_gamma_time_profile_checks_summary_2025.csv, ratio_median_ok_regular; "
             f"livello del profilo alla chiusura / mediana: {lvl:.3f}")
        add(14, f"H_OI several times more concentrated near expiry ({src_lab})", "several times",
            round(ratio, 2), f">= {SEVERAL_MIN:g} volte", ratio >= SEVERAL_MIN,
            "mediana sulle 247 sedute di H_OI(15:55) / mediana giornaliera di H_OI")

    # p. 15: strikes in the half-SD bands, by grid time.
    hs = gam_agg[gam_agg["bucket"].isin(NEAR_BUCKETS)].pivot_table(
        index="grid_time", columns=["gamma_source", "bucket"], values="n_strikes_oi_median")
    hs_out = hs.copy()
    hs_out.columns = [f"{a}_{b}" for a, b in hs_out.columns]
    hs_out = hs_out.reset_index()
    both_max = hs.max(axis=1)  # both bands, both sources
    first_le2 = hhmm(both_max[both_max <= 2].index.min())
    first_1 = hhmm(both_max[both_max <= 1].index.min())
    stays_1 = bool((both_max.loc[both_max[both_max <= 1].index.min():] == 1).all())
    note("fascia di mezza SD: prima ora con mediana <= 2 strike in entrambe le fasce e fonti", first_le2,
         "10_gamma_moneyness_agg_2025.csv, n_strikes_oi_median")
    note("fascia di mezza SD: prima ora con mediana 1 strike in entrambe le fasce e fonti", first_1,
         f"idem; poi resta 1 fino alle 15:50: {stays_1}")
    v0940, v1550 = hs.loc["09:40:00"], hs.loc["15:50:00"]
    add(15, "half-SD bucket: median strikes in the morning (09:40)", THESIS_TEXT["half_sd_morning"],
        ";".join(f"{x:g}" for x in v0940), "intero",
        bool((v0940 == THESIS_TEXT["half_sd_morning"]).all()), "entrambe le fasce e fonti")
    add(15, "half-SD bucket: only one by the afternoon (15:50)", THESIS_TEXT["half_sd_afternoon"],
        ";".join(f"{x:g}" for x in v1550), "intero",
        bool((v1550 == THESIS_TEXT["half_sd_afternoon"]).all()),
        f"scende a 2 alle {first_le2} e a 1 alle {first_1} (entrambe le fasce e fonti)")

    # p. 16: Table 2.2. The signed bands are folded into |z| bands day by day and then averaged;
    # the sum of the signed band means must give the same numbers.
    sh = gam_sh[gam_sh["grid_time"].isin(["09:40:00", "15:50:00"])].copy()
    if sh.groupby(["quote_date", "grid_time", "gamma_source"]).size().ne(10).any():
        raise CheckFailed("10_gamma_moneyness_shares: not all 10 bands are there on every day")
    sh["abs_bucket"] = sh["bucket"].map(FOLD)
    if sh["abs_bucket"].isna().any():
        raise CheckFailed(f"unknown bands: {sorted(sh.loc[sh['abs_bucket'].isna(), 'bucket'].unique())}")
    per_day = sh.groupby(["quote_date", "grid_time", "gamma_source", "abs_bucket"])[
        ["share_gamma_oi", "share_gamma_vol"]].sum()
    fold_day = per_day.groupby(["grid_time", "gamma_source", "abs_bucket"]).mean()
    ga = gam_agg[gam_agg["grid_time"].isin(["09:40:00", "15:50:00"])].copy()
    ga["abs_bucket"] = ga["bucket"].map(FOLD)
    fold_agg = ga.groupby(["grid_time", "gamma_source", "abs_bucket"])[
        ["share_gamma_oi_mean", "share_gamma_vol_mean"]].sum()
    n_days_t22 = sorted(sh.groupby(["grid_time", "gamma_source"])["quote_date"].nunique().unique())

    # Each cell against the thesis, and the largest gap between the two ways of folding.
    t22_rows = []
    max_dev = 0.0
    for (panel_id, src_lab, t), vals in THESIS_T22.items():
        src = SOURCE_NAMES[src_lab]
        col = PANEL_COL[panel_id]
        for b, tv in zip(ABS_BUCKETS, vals):
            v_day = float(fold_day.loc[(t, src, b), col])
            v_agg = float(fold_agg.loc[(t, src, b), col + "_mean"])
            max_dev = max(max_dev, abs(v_day - v_agg))
            t22_rows.append({"panel": panel_id, "abs_z_bucket": b, "gamma_source": src_lab,
                             "grid_time": t, "mean_share": v_day, "sum_of_signed_bucket_means": v_agg,
                             "valore_tesi": tv})
            add(16, f"Tab. 2.2 panel {panel_id} {src_lab} {hhmm(t)} |z| {b}", tv, round(v_day, 6), "3 decimali",
                same_dec(v_day, tv, 3))
    if max_dev > 1e-12:
        raise CheckFailed(f"Table 2.2: folding day by day and summing the means differ by {max_dev:.2e}")
    # Median number of strikes in each near-money band.
    for (src_lab, t), tv in THESIS_T22_STRIKES.items():
        sub = gam_agg[(gam_agg["gamma_source"] == SOURCE_NAMES[src_lab]) & (gam_agg["grid_time"] == t)
                      & (gam_agg["bucket"].isin(NEAR_BUCKETS))]
        vals = sorted(sub["n_strikes_oi_median"].unique())
        t22_rows.append({"panel": "A", "abs_z_bucket": "strikes per near-money bucket", "gamma_source": src_lab,
                         "grid_time": t, "mean_share": np.nan, "sum_of_signed_bucket_means": np.nan,
                         "valore_tesi": tv, "n_strikes_median": ";".join(f"{x:g}" for x in vals)})
        add(16, f"Tab. 2.2 strikes per near-money bucket, {src_lab} {hhmm(t)}", tv,
            ";".join(f"{x:g}" for x in vals), "intero", vals == [tv], "fasce (-0.5,0] e (0,0.5]")
    note("Tabella 2.2: sedute per cella", ";".join(map(str, n_days_t22)), "10_gamma_moneyness_shares_2025.csv")

    # p. 17: far put wing, medians of H_OI, correlation.
    w = vendor_agg[(vendor_agg["side"] == "all") & (vendor_agg["grid_time"] == "15:50:00")
                   & (vendor_agg["bucket"] == "(-inf,-3]")]
    if len(w) != 1:
        raise CheckFailed("10_vendor_vs_own_agg: row side=all, 15:50, (-inf,-3] is not unique")
    wr = float(w["exposure_ratio_median"].iloc[0])
    note("ala put lontana (z <= -3) alle 15:50: esposizione gamma x OI vendor / Black '76", wr,
         "10_vendor_vs_own_agg_2025.csv, exposure_ratio_median, side all (mediana su "
         f"{int(w['exposure_ratio_n'].iloc[0])} sedute)")
    add(17, "far put wing (z < -3) vendor / Black '76 gamma x OI exposure at 15:50", THESIS_TEXT["wing_ratio_1550"],
        round(wr, 4), "2 decimali", same_dec(wr, THESIS_TEXT["wing_ratio_1550"], 2))

    # Daily H_OI series of the two sources on the regular days: their medians (the same in the
    # summary and by day) and their correlation.
    pd_reg = prof_day[prof_day["is_early_close"] == 0]
    hp = pd_reg.pivot(index="quote_date", columns="gamma_source", values="h_oi_median_ok")
    if len(hp) != EXPECTED_REGULAR or hp.isna().any().any():
        raise CheckFailed("10_gamma_time_profile_checks_by_day: daily H_OI series incomplete")
    for src_lab, src, key in (("Black76", "Black76_gamma", "hoi_median_b76"), ("Vendor", "CBOE_gamma", "hoi_median_vendor")):
        v_sum = float(prof_sum.loc[src, "median_of_daily_ok_median_h_oi"])
        v_day = float(hp[src].median())
        if abs(v_sum - v_day) > 1e-15:
            raise CheckFailed(f"median of H_OI {src_lab}: summary {v_sum} against by_day {v_day}")
        note(f"mediana sulle sedute della mediana giornaliera di H_OI ({src_lab})", v_sum,
             "10_gamma_time_profile_checks_summary_2025.csv, median_of_daily_ok_median_h_oi")
        add(17, f"median of the daily-median H_OI ({src_lab})", THESIS_TEXT[key], round(v_sum, 6), "4 decimali",
            same_dec(v_sum, THESIS_TEXT[key], 4))
    corr = float(hp["Black76_gamma"].corr(hp["CBOE_gamma"]))
    note("correlazione (Pearson) delle serie giornaliere di H_OI, Black '76 / vendor", corr,
         "10_gamma_time_profile_checks_by_day_2025.csv, h_oi_median_ok, 247 sedute regolari")
    add(17, "the two daily H_OI series correlate at", THESIS_TEXT["hoi_corr"], round(corr, 5), "3 decimali",
        same_dec(corr, THESIS_TEXT["hoi_corr"], 3), "Pearson, 247 sedute regolari")

    # Write the files.
    check = pd.DataFrame(check)
    pd.DataFrame(t21_rows).to_csv(OUTPUT_DIR / OUT_T21, index=False)
    pd.DataFrame(t22_rows).to_csv(OUTPUT_DIR / OUT_T22, index=False)
    hs_out.to_csv(OUTPUT_DIR / OUT_HALF_SD, index=False)
    pd.DataFrame(text).to_csv(OUTPUT_DIR / OUT_TEXT, index=False)
    check.to_csv(OUTPUT_DIR / OUT_CHECK, index=False)

    # Print (the display options apply only here).
    with pd.option_context("display.width", 220, "display.max_colwidth", 110):
        print()
        print("NUMBERS IN THE TEXT")
        print(pd.DataFrame(text)[["voce", "valore"]].to_string(index=False))
        print()
        n_ok = int((check["esito"] == "OK").sum())
        n_diff = int((check["esito"] == "DIVERSO").sum())
        print("CHECK AGAINST THE THESIS (only the items outside Tables 2.1 and 2.2; the tables are in the CSV)")
        tab = check["voce"].str.startswith("Tab. ")
        print(check.loc[~tab, ["pagina", "voce", "valore_tesi", "valore_calcolato", "esito"]].to_string(index=False))
        print(f"  Tables 2.1 and 2.2: {int((check.loc[tab, 'esito'] == 'OK').sum())} OK, "
              f"{int((check.loc[tab, 'esito'] == 'DIVERSO').sum())} DIFFERENT of {int(tab.sum())} cells")
        for _, r in check[check["esito"] == "DIVERSO"].iterrows():
            print(f"  DIFFERENT p. {r['pagina']}: {r['voce']}: thesis {r['valore_tesi']}, "
                  f"computed {r['valore_calcolato']}. {r['nota']}")
        print()
        print(f"Output in {OUTPUT_DIR}")
        print(f"Time: {time.time() - t0:.1f} seconds")
        print(f"VERDICT: {n_ok} OK, {n_diff} DIFFERENT of {len(check)} items of the thesis.")
        print("=" * 140)


def main():
    """Run the five parts in order."""
    surface_descriptives()
    gamma_time_profile()
    vendor_comparison()
    surface_iv_heatmap()
    surface_text_numbers()


if __name__ == "__main__":
    main()
