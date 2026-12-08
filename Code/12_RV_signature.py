"""Step 12: the volatility signature of the SPX and the SPY, and the numbers of the text that come
from it (Appendix B and Table 3.3).

Part 1: realized variance at 1-30 minutes against the one-minute one, SPX and SPY, over the 247
regular sessions: table, daily values, chart.
Part 2: autocorrelation, volatile sessions, the SPX-SPY gap, Table B.1 and the return counts of
Table 3.3, compared with the values in the thesis.

Input:  CBOE/Data/05_spx_minute_bars/, 06_spy_minute_bars/, 07_daily_panel/
Output: CBOE/Data/12_rv_signature/
"""

import time

import numpy as np
import pandas as pd

from common import DATA_DIR, EARLY_CLOSE_DATES, output_dir, path, require

OUTPUT_FOLDER = "12_rv_signature"
OUTPUT_DIR = output_dir(OUTPUT_FOLDER)

# Sampling intervals, in minutes.
K_LIST = [1, 2, 3, 5, 10, 15, 20, 30]


# Part 1: the volatility signature, SPX and SPY side by side.
#
# The comparison with the SPY tells apart two explanations of a rising SPX signature: a lag in the
# computed index (the SPY flat while the SPX rises) or a property of the market (the SPY rising
# like the SPX); if the SPY rises but less, both.
#
# The SPY has no index lag, but the bid-ask bounce pushes its signature down. "Flat": the mean of
# the daily ratios within 5 per cent of 1 up to 15 minutes.
#
# The SPY file is in Italian time: the conversion goes through the time zones, because daylight
# saving time changes on different dates, and every regular session is checked to run from 09:31 to
# 16:00 New York time. Bars are labelled with their closing time, as in the SPX file.
SPX_DIR = DATA_DIR / "05_spx_minute_bars"
SPX_FILE_PATTERN = "05_SPX_{:02d}_RV.csv"

# Clean SPY file written by 06_SPY_minute_bars.py.
SPY_FILE = DATA_DIR / "06_spy_minute_bars" / "06_SPY_2025_1min_clean_RV.csv"
SPY_SOURCE_TZ = "Europe/Rome"
MARKET_TZ = "America/New_York"

# Output files.
OUTPUT_TABLE_NAME = "12_rv_signature_spx_spy_2025.csv"
OUTPUT_DAILY_NAME = "12_rv_signature_spx_spy_daily_2025.csv"
OUTPUT_PLOT_NAME = "12_rv_signature_spx_spy_2025.png"

# The session in minutes after midnight, 09:31-16:00.
SESSION_START = 9 * 60 + 31
SESSION_END = 16 * 60

# The flatness rule: up to 15 minutes, within 5 per cent.
RULE_MAX_K = 15
RULE_TOL = 0.05

# One-minute RV of the SPX on 16 June as written in the daily panel, used to check the SPX data.
ANCHOR_DATE = "2025-06-16"
ANCHOR_RV_DISPLAY = "1.977605e-05"


def find_spy_file():
    """Path of the clean SPY file, or an error that says which script to run first."""
    if SPY_FILE.exists():
        return SPY_FILE
    raise FileNotFoundError(
        f"SPY file not found:\n{SPY_FILE}\n"
        "Run 06_SPY_minute_bars.py first.")


def load_spx() -> pd.DataFrame:
    """One-minute SPX closes from the twelve monthly files of step 05: date, minute after midnight,
    close.
    """
    frames = []
    for m in range(1, 13):
        f = SPX_DIR / SPX_FILE_PATTERN.format(m)
        if not f.exists():
            raise FileNotFoundError(f"SPX file missing:\n{f}")
        frames.append(pd.read_csv(f, usecols=["Underlying", "Date", "time", "close"]))
    d = pd.concat(frames, ignore_index=True)
    d = d[d["Underlying"].astype(str).str.strip() == "SPX"].copy()
    parts = d["time"].astype(str).str.strip().str.split(":", expand=True)
    return pd.DataFrame({
        "date": pd.to_datetime(d["Date"]).dt.strftime("%Y-%m-%d"),
        "minute": parts[0].astype(int) * 60 + parts[1].astype(int),
        "close": pd.to_numeric(d["close"], errors="coerce"),
    })


def load_spy(spy_path):
    """One-minute SPY closes: the end of each bar, moved from Italian time to New York time, as
    date, minute after midnight and close.
    """
    d = pd.read_csv(spy_path, usecols=["Date", "Time Interval", "Close"])
    iv = d["Time Interval"].astype(str).str.split("-", expand=True)
    end_local = pd.to_datetime(d["Date"].astype(str) + " " + iv[1].str.strip(),
                               format="%Y-%m-%d %H:%M")
    end_mkt = (end_local.dt.tz_localize(SPY_SOURCE_TZ)
               .dt.tz_convert(MARKET_TZ).dt.tz_localize(None))
    out = pd.DataFrame({
        "date": end_mkt.dt.strftime("%Y-%m-%d"),
        "minute": end_mkt.dt.hour * 60 + end_mkt.dt.minute,
        "close": pd.to_numeric(d["Close"], errors="coerce"),
    })
    return out


def signature_daily(df: pd.DataFrame, label: str):
    """For each day with a full session: the realized variance at each sampling interval k (the
    mean over the k possible starting minutes, with the first and last price always included), the
    first-order autocorrelation of the one-minute returns, and how many minutes were filled
    forward. Early closes and days with gaps are left out and listed. Stops on a duplicate minute.
    """
    # Minutes of the session with a positive close; a duplicate minute stops the script.
    df = df[(df["minute"] >= SESSION_START) & (df["minute"] <= SESSION_END)
            & (df["close"] > 0)].copy()
    dup = int(df.duplicated(["date", "minute"]).sum())
    if dup:
        raise ValueError(f"{label}: {dup} duplicate date-minute pairs.")

    # Day by day; early closes and days with a gap at the open are set aside.
    rows, early, gaps, first_last = [], [], [], []
    for date, g in df.groupby("date", sort=True):
        g = g.sort_values("minute")
        first_last.append((date, int(g["minute"].min()), int(g["minute"].max())))
        if g["minute"].max() < SESSION_END:
            early.append(date)
            continue
        # One price per minute, missing minutes filled forward.
        s = g.set_index("minute")["close"].reindex(range(SESSION_START, SESSION_END + 1)).ffill()
        if s.isna().any():
            gaps.append(date)
            continue
        lp = np.log(s.to_numpy())
        n = len(lp)
        r1 = np.diff(lp)
        rec = {"date": date, "series": label,
               "n_missing_minutes": int(n - g["minute"].nunique()),
               "acf1_1min": float(np.corrcoef(r1[:-1], r1[1:])[0, 1])}
        # RV at interval k: the mean over the k starting offsets of the sum of squared k-minute
        # returns.
        for k in K_LIST:
            vals = []
            for o in range(k):
                pts = np.unique(np.concatenate(([0], np.arange(o, n, k), [n - 1])))
                vals.append(float(np.sum(np.diff(lp[pts]) ** 2)))
            rec[f"rv_{k}"] = float(np.mean(vals))
        rows.append(rec)
    return pd.DataFrame(rows), early, gaps, pd.DataFrame(first_last, columns=["date", "first", "last"])


def signature_table(daily: pd.DataFrame, label: str) -> pd.DataFrame:
    """For each interval k: mean, standard error and median of the daily ratios RV(k)/RV(1), the
    ratio of the means, and the ratio of the means without April.
    """
    base = daily["rv_1"]
    no_apr = ~daily["date"].str.startswith("2025-04")
    out = []
    for k in K_LIST:
        r = daily[f"rv_{k}"] / base
        out.append({
            "series": label, "k_minutes": k,
            "mean_daily_ratio": float(r.mean()),
            "se_mean_daily_ratio": float(r.std(ddof=1) / np.sqrt(len(r))),
            "median_daily_ratio": float(r.median()),
            "ratio_of_means": float(daily[f"rv_{k}"].mean() / base.mean()),
            "ratio_of_means_no_april": float(daily.loc[no_apr, f"rv_{k}"].mean()
                                             / base[no_apr].mean()),
        })
    return pd.DataFrame(out)


def spearman(a: pd.Series, b: pd.Series) -> float:
    """Spearman rank correlation of a and b."""
    return float(a.rank().corr(b.rank()))


def is_flat(t: pd.DataFrame) -> bool:
    """True if the mean daily ratio is within RULE_TOL of 1 at every k up to RULE_MAX_K."""
    w = t[t["k_minutes"] <= RULE_MAX_K]
    return bool(((w["mean_daily_ratio"] - 1).abs() < RULE_TOL).all())


def rv_signature():
    """Part 1: the signature of the SPX and the SPY on the 247 regular sessions, with checks on the
    data, the table, the daily values, a chart, and a reading by the rule set in advance. Stops at
    the end if a check failed.
    """
    print("=" * 130)
    print("VOLATILITY SIGNATURE: SPX AND SPY, 2025")
    print("=" * 130)

    spy_path = find_spy_file()
    print(f"SPX: {SPX_DIR}")
    print(f"SPY: {spy_path}  (source time zone {SPY_SOURCE_TZ}, converted to {MARKET_TZ})")

    spx_d, spx_early, spx_gaps, _ = signature_daily(load_spx(), "SPX")
    spy_d, spy_early, spy_gaps, spy_fl = signature_daily(load_spy(spy_path), "SPY")

    print(f"SPX: {len(spx_d)} sessions; early closes {spx_early}; with gaps {len(spx_gaps)}")
    print(f"SPY: {len(spy_d)} sessions; early closes {spy_early}; with gaps {len(spy_gaps)}")

    daily = pd.concat([spx_d, spy_d], ignore_index=True)
    daily.to_csv(OUTPUT_DIR / OUTPUT_DAILY_NAME, index=False)

    # Checks: the SPX matches the panel on one day, the SPY sessions run from 09:31 to 16:00 New
    # York time, and both series cover the same 247 sessions.
    print()
    print("CHECKS")
    checks = []

    a = spx_d[spx_d["date"] == ANCHOR_DATE]
    got = f"{a['rv_1'].iloc[0]:.6e}" if len(a) else "assente"
    checks.append(("SPX: the one-minute RV of 16 June reproduces the panel",
                   got == ANCHOR_RV_DISPLAY, f"expected {ANCHOR_RV_DISPLAY}, got {got}"))

    regular = spy_fl[~spy_fl["date"].isin(spy_early)]
    bad_open = regular[regular["first"] != SESSION_START]
    bad_close = regular[regular["last"] != SESSION_END]
    checks.append(("SPY: every regular session opens at 09:31 and closes at 16:00 New York time "
                   "(a check of the time zone)",
                   len(bad_open) == 0 and len(bad_close) == 0,
                   f"{len(regular)} sessions, first bar out of place in {len(bad_open)}, "
                   f"last bar in {len(bad_close)}"
                   + (f"; examples {bad_open['date'].head(3).tolist() + bad_close['date'].head(3).tolist()}"
                      if len(bad_open) or len(bad_close) else "")))

    same = set(spx_d["date"]) == set(spy_d["date"])
    checks.append(("SPX and SPY on the same 247 regular sessions",
                   same and len(spx_d) == 247,
                   f"SPX {len(spx_d)}, SPY {len(spy_d)}, same sets: {same}"))

    for name, ok, det in checks:
        print(f"  [{'OK' if ok else 'FAILED'}] {name}: {det}")

    if not all(ok for _, ok, _ in checks):
        print()
        print("FAILED CHECKS: the comparisons below cannot be trusted.")

    # Tables.
    tab = pd.concat([signature_table(spx_d, "SPX"), signature_table(spy_d, "SPY")], ignore_index=True)
    tab.to_csv(OUTPUT_DIR / OUTPUT_TABLE_NAME, index=False)

    print()
    print("SIGNATURE (ratio to one-minute sampling)")
    print("  mean_daily_ratio: the typical day; ratio_of_means: weighted towards volatile days")
    print(tab.to_string(index=False, float_format=lambda v: f"{v:.4g}"))

    # First-order autocorrelation, and whether RV(5)/RV(1) grows with the level of RV(1).
    print()
    print("FIRST-ORDER AUTOCORRELATION OF ONE-MINUTE RETURNS")
    for lab, d in (("SPX", spx_d), ("SPY", spy_d)):
        x = d["acf1_1min"]
        print(f"  {lab}: mean {x.mean():+.4f}, median {x.median():+.4f}, "
              f"standard error {x.std(ddof=1)/np.sqrt(len(x)):.4f}")

    print()
    print("IS THE UNDERESTIMATE LARGER ON VOLATILE DAYS? (a check of the inference)")
    for lab, d in (("SPX", spx_d), ("SPY", spy_d)):
        rho = spearman(d["rv_5"] / d["rv_1"], d["rv_1"])
        q = pd.qcut(d["rv_1"], 5, labels=False)
        by_q = (d["rv_5"] / d["rv_1"]).groupby(q).mean()
        print(f"  {lab}: rank correlation between RV(5)/RV(1) and RV(1): {rho:+.3f}")
        print(f"        mean RV(5)/RV(1) by quintile of RV(1), from the calmest to the most volatile: "
              + ", ".join(f"{v:.3f}" for v in by_q.values))

    # SPX against SPY on the same day, at 1 and 5 minutes.
    m = spx_d[["date", "rv_1", "rv_5"]].merge(spy_d[["date", "rv_1", "rv_5"]], on="date",
                                              suffixes=("_spx", "_spy"))
    print()
    print("SPX AGAINST SPY, SAME DAY")
    print(f"  RV(1) SPX / RV(1) SPY, mean of the daily ratios: "
          f"{(m['rv_1_spx']/m['rv_1_spy']).mean():.4f}")
    print(f"  RV(5) SPX / RV(5) SPY, mean of the daily ratios: "
          f"{(m['rv_5_spx']/m['rv_5_spy']).mean():.4f}")
    print("  At 5 minutes the index lag matters much less: if the ratio is close to 1")
    print("  at 5 minutes but below 1 at one minute, the SPX loses variance at one minute.")

    # Reading by the rule set in advance: (a) only the SPX rises, so the lag is in the index; (b)
    # the SPY rises almost as much, so it is the market; otherwise both.
    spx_t, spy_t = tab[tab["series"] == "SPX"], tab[tab["series"] == "SPY"]
    spx_rise = float(spx_t.loc[spx_t["k_minutes"] == 5, "mean_daily_ratio"].iloc[0]) - 1
    spy_rise = float(spy_t.loc[spy_t["k_minutes"] == 5, "mean_daily_ratio"].iloc[0]) - 1

    print()
    print("READING BY THE RULE SET IN ADVANCE (typical day, up to 15 minutes, 5%)")
    print(f"  SPX flat: {is_flat(spx_t)}; at 5 minutes {spx_rise:+.1%}")
    print(f"  SPY flat: {is_flat(spy_t)}; at 5 minutes {spy_rise:+.1%}")
    if spy_rise <= 0.005 and spx_rise > 0.005:
        print("  -> (a) The lag is in the INDEX: the SPY does not rise.")
    elif spy_rise >= 0.8 * spx_rise:
        print("  -> (b) The SPY rises too, almost as much as the SPX: it is a property of the MARKET.")
    else:
        print(f"  -> Both: the SPY rises, but less. Share due to the index, at 5 minutes: "
              f"about {(spx_rise - spy_rise) / spx_rise:.0%}.")

    # Chart. The Agg backend opens no window.
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7.2, 4.4))
        for lab, t, mk in (("SPX", spx_t, "o"), ("SPY", spy_t, "s")):
            ax.errorbar(t["k_minutes"], t["mean_daily_ratio"], yerr=2 * t["se_mean_daily_ratio"],
                        marker=mk, capsize=3, label=f"{lab}, giornata tipica (+-2 e.s.)")
            ax.plot(t["k_minutes"], t["ratio_of_means"], ls="--", marker=mk, alpha=0.6,
                    label=f"{lab}, rapporto delle medie")
        ax.axhline(1.0, color="black", lw=0.8)
        ax.axhspan(1 - RULE_TOL, 1 + RULE_TOL, color="grey", alpha=0.15, label=f"+-{RULE_TOL:.0%}")
        ax.set_xscale("log")
        ax.set_xticks(K_LIST)
        ax.set_xticklabels([str(k) for k in K_LIST])
        ax.set_xlabel("intervallo di campionamento (minuti)")
        ax.set_ylabel("varianza realizzata / varianza a 1 minuto")
        ax.set_title("Firma di volatilita' 2025, 247 sessioni regolari: SPX e SPY")
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / OUTPUT_PLOT_NAME, dpi=150)
        print()
        print(f"Chart: {OUTPUT_DIR / OUTPUT_PLOT_NAME}")
    except ImportError:
        print("matplotlib not available: no chart.")

    print(f"Table: {OUTPUT_TABLE_NAME}; daily values: {OUTPUT_DAILY_NAME}")
    print("=" * 130)

    if not all(ok for _, ok, _ in checks):
        raise SystemExit("Part 1: checks FAILED (see above).")


# Part 2: the volatility signature and the RV windows, the numbers in the text.
#
# Recomputes from the daily file of part 1 the numbers in the text (autocorrelation of the
# one-minute returns, volatile sessions, the SPX-SPY gap) and Table B.1, counts the returns of
# Table 3.3 from the panel of 07_Daily_panel.py, and compares everything with the values in the
# thesis.
#
# Volatile sessions: the Spearman correlation between RV(5)/RV(1) and RV(1) is positive and the
# most volatile quintile is above the calmest. SPX-SPY gap: |ratio - 1| smaller at 5 minutes than
# at 1 minute.
#
# OK if the value rounded to the printed precision matches; a DIVERSO does not stop the script,
# only problems with the integrity of the data do.
#
# Input files.
SIGNATURE_DAILY = (OUTPUT_FOLDER, OUTPUT_DAILY_NAME)
SIGNATURE_TABLE = (OUTPUT_FOLDER, OUTPUT_TABLE_NAME)
DAILY_PANEL = ("07_daily_panel", "07_daily_regression_panel_2025.csv")

# Output files.
OUT_NUMBERS = "12_rv_signature_text_numbers_2025.csv"
OUT_QUINTILES = "12_rv5_rv1_by_rv1_quintile_2025.csv"
OUT_THESIS = "12_thesis_check.csv"

# Intervals of Table B.1, quintiles, sessions expected, and the tolerance when the table of part 1
# is recomputed.
TABLE_B1_K = [2, 3, 5, 10, 15, 20, 30]
N_QUINTILES = 5
REGULAR_SESSIONS_EXPECTED = 247
ALL_SESSIONS_EXPECTED = 250
EARLY_CLOSES = set(EARLY_CLOSE_DATES)
TABLE_TOL = 1e-12

# Table B.1 as printed: k -> (mean, s.e., median).
TABLE_B1_THESIS = {
    "SPX": {2: ("1.021", "0.005", "1.024"), 3: ("1.026", "0.007", "1.026"),
            5: ("1.032", "0.009", "1.024"), 10: ("1.026", "0.014", "1.002"),
            15: ("1.026", "0.017", "0.983"), 20: ("1.023", "0.019", "0.969"),
            30: ("1.020", "0.023", "0.955")},
    "SPY": {2: ("0.983", "0.005", "0.978"), 3: ("0.970", "0.006", "0.963"),
            5: ("0.961", "0.009", "0.952"), 10: ("0.943", "0.012", "0.917"),
            15: ("0.939", "0.015", "0.894"), 20: ("0.935", "0.017", "0.890"),
            30: ("0.931", "0.020", "0.874")},
}


class IntegrityError(RuntimeError):
    """Raised when the input data fail an integrity check."""
    pass


def integrity(cond: bool, message: str):
    """Stop with IntegrityError(message) if cond is false."""
    if not cond:
        raise IntegrityError(message)


def _norm(s: str) -> str:
    """A number written as text, without thousands separators, plus signs or the typographic minus.
    """
    return str(s).replace(",", "").replace("−", "-").replace("+", "").strip()


def single(values, label):
    """The only value of a series (missing values aside); stops if there is more than one."""
    u = sorted(values.dropna().unique())
    integrity(len(u) == 1, f"{label}: values not unique {u}")
    return u[0]


def rv_signature_text_numbers():
    """Part 2: the numbers of the text and Table B.1 from the daily file of part 1, and the return
    counts of Table 3.3 from the daily panel, each compared with the thesis. Only problems with the
    integrity of the data stop the script.
    """
    thesis_rows = []
    numbers = []

    # Comparison with the thesis.
    def check(pagina, voce, valore_tesi, valore_calcolato, precisione, nota="", esito=None):
        """Add one item to the comparison with the thesis. precisione is 'dN' (N decimals, with a
        sign when the thesis prints one), 'intero' or 'testo' (with the outcome esito given).
        """
        if esito is None:
            if precisione == "intero":
                shown = f"{int(round(float(valore_calcolato))):,}"
                ok = int(round(float(valore_calcolato))) == int(float(_norm(valore_tesi)))
            elif precisione.startswith("d"):
                nd = int(precisione[1:])
                shown = f"{float(valore_calcolato):+.{nd}f}" if str(valore_tesi).strip()[:1] in "+-−" \
                    else f"{float(valore_calcolato):.{nd}f}"
                ok = float(_norm(shown)) == float(_norm(valore_tesi))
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

    def record(sezione, serie, voce, valore, nota=""):
        """Add one number of the text, with its section, series and a note."""
        numbers.append({"sezione": sezione, "serie": serie, "voce": voce, "valore": valore, "nota": nota})

    # Reading and integrity: two series on the same 247 regular sessions, no early close, positive
    # RV.
    t0 = time.time()
    print("=" * 120)
    print("VOLATILITY SIGNATURE AND RV WINDOWS: NUMBERS IN THE TEXT")
    print("=" * 120)

    for p in (path(SIGNATURE_DAILY), path(SIGNATURE_TABLE), path(DAILY_PANEL)):
        require(p)

    daily = pd.read_csv(path(SIGNATURE_DAILY))
    table = pd.read_csv(path(SIGNATURE_TABLE))
    panel = pd.read_csv(path(DAILY_PANEL))
    daily["date"] = daily["date"].astype(str).str.strip()
    panel["quote_date"] = panel["quote_date"].astype(str).str.strip()

    integrity(set(daily["series"]) == {"SPX", "SPY"}, f"unexpected series in the part 1 file: {set(daily['series'])}")
    integrity(not daily.duplicated(["date", "series"]).any(), "part 1: duplicate date-series pairs")
    series = {s: g.sort_values("date").reset_index(drop=True) for s, g in daily.groupby("series")}
    for s, g in series.items():
        integrity(len(g) == REGULAR_SESSIONS_EXPECTED, f"part 1 {s}: {len(g)} sessions, expected {REGULAR_SESSIONS_EXPECTED}")
        integrity(not (set(g["date"]) & EARLY_CLOSES), f"part 1 {s}: contains early closes")
        integrity((g[[f"rv_{k}" for k in K_LIST]] > 0).all().all(), f"part 1 {s}: RV not positive")
    integrity(set(series["SPX"]["date"]) == set(series["SPY"]["date"]), "part 1: SPX and SPY on different days")

    # The table of part 1 must come back from the daily file.
    for s, g in series.items():
        for k in K_LIST:
            r = g[f"rv_{k}"] / g["rv_1"]
            row = table[(table["series"] == s) & (table["k_minutes"] == k)]
            integrity(len(row) == 1, f"part 1, table: row {s} k={k} missing or repeated")
            row = row.iloc[0]
            integrity(abs(r.mean() - row["mean_daily_ratio"]) <= TABLE_TOL
                      and abs(r.std(ddof=1) / np.sqrt(len(r)) - row["se_mean_daily_ratio"]) <= TABLE_TOL
                      and abs(r.median() - row["median_daily_ratio"]) <= TABLE_TOL,
                      f"part 1: the table does not come back from the daily file ({s}, k={k})")

    # 1. First-order autocorrelation of the one-minute returns.
    print()
    print("FIRST-ORDER AUTOCORRELATION OF ONE-MINUTE RETURNS")
    acf = {}
    for s, g in series.items():
        x = g["acf1_1min"]
        integrity(x.notna().all(), f"part 1 {s}: autocorrelation missing")
        m, se, med = float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x))), float(x.median())
        acf[s] = (m, se)
        record("autocorrelazione", s, "media", m, f"n = {len(x)}")
        record("autocorrelazione", s, "errore standard (sd/sqrt(n))", se)
        record("autocorrelazione", s, "mediana", med)
        print(f"  {s}: mean {m:+.4f}, s.e. {se:.4f}, median {med:+.4f}")
    check(69, "Table B.1 note: mean first-order autocorrelation, SPX (mean)", "+0.019", acf["SPX"][0], "d3")
    check(69, "Table B.1 note: mean first-order autocorrelation, SPX (s.e.)", "0.005", acf["SPX"][1], "d3")
    check(69, "Table B.1 note: mean first-order autocorrelation, SPY (mean)", "-0.019", acf["SPY"][0], "d3")
    check(69, "Table B.1 note: mean first-order autocorrelation, SPY (s.e.)", "0.005", acf["SPY"][1], "d3")

    # 2. Volatile sessions: RV(5)/RV(1) against the level of RV(1), with the Spearman correlation
    # and the means by quintile.
    print()
    print("RV(5)/RV(1) AND THE LEVEL OF RV(1)")
    quint_rows = []
    volatile = {}
    for s, g in series.items():
        ratio = g["rv_5"] / g["rv_1"]
        rho = float(ratio.rank().corr(g["rv_1"].rank()))
        q = pd.qcut(g["rv_1"], N_QUINTILES, labels=False)
        by_q = ratio.groupby(q).agg(["mean", "count"])
        for qi, row in by_q.iterrows():
            quint_rows.append({"serie": s, "quintile_rv1": int(qi) + 1, "n_sessioni": int(row["count"]),
                               "media_rv5_su_rv1": float(row["mean"]),
                               "rv1_min": float(g["rv_1"][q == qi].min()), "rv1_max": float(g["rv_1"][q == qi].max())})
        volatile[s] = (rho, by_q["mean"].to_list())
        record("sessioni_agitate", s, "Spearman RV5/RV1 contro RV1", rho)
        record("sessioni_agitate", s, "media RV5/RV1 per quintile di RV1 (dal piu' calmo)",
               ", ".join(f"{v:.3f}" for v in by_q["mean"]))
        print(f"  {s}: Spearman {rho:+.3f}; by quintile " + ", ".join(f"{v:.3f}" for v in by_q["mean"]))
    pd.DataFrame(quint_rows).to_csv(OUTPUT_DIR / OUT_QUINTILES, index=False)

    rho_spx, q_spx = volatile["SPX"]
    check(27, "five-minute SPX RV ... with larger differences on volatile sessions",
          "differenza maggiore nelle sessioni agitate",
          f"Spearman {rho_spx:+.3f}; quintili " + ", ".join(f"{v:.3f}" for v in q_spx), "testo",
          "criterio: Spearman > 0 e quintile piu' agitato sopra il piu' calmo; il profilo non e' monotono "
          "(il 4o quintile supera il 5o)",
          esito=(rho_spx > 0 and q_spx[-1] > q_spx[0]))

    # 3. The SPX-SPY gap at 1 and 5 minutes.
    m = series["SPX"][["date"] + [f"rv_{k}" for k in K_LIST]].merge(
        series["SPY"][["date"] + [f"rv_{k}" for k in K_LIST]], on="date", suffixes=("_spx", "_spy"))
    integrity(len(m) == REGULAR_SESSIONS_EXPECTED, "SPX and SPY: the merge of the days is incomplete")
    gap = {}
    for k in (1, 5):
        rr = m[f"rv_{k}_spx"] / m[f"rv_{k}_spy"]
        gap[k] = float(rr.mean())
        record("divario_spx_spy", "SPX/SPY", f"media dei rapporti giornalieri RV_SPX/RV_SPY, k = {k}", gap[k])
        record("divario_spx_spy", "SPX/SPY", f"rapporto delle medie RV_SPX/RV_SPY, k = {k}",
               float(m[f"rv_{k}_spx"].mean() / m[f"rv_{k}_spy"].mean()))
    print()
    print(f"SPX-SPY GAP: mean of the daily ratios {gap[1]:.4f} at 1 minute, {gap[5]:.4f} at 5 minutes")
    check(68, "the SPX-SPY gap is much smaller at five minutes", "divario minore a 5 minuti",
          f"RV_SPX/RV_SPY {gap[1]:.3f} a 1 min, {gap[5]:.3f} a 5 min", "testo",
          "media dei rapporti giornalieri; criterio |rapporto - 1| minore a 5 minuti",
          esito=abs(gap[5] - 1) < abs(gap[1] - 1))

    # 4. RV(5)/RV(1), missing minutes, sessions.
    r5 = series["SPX"]["rv_5"] / series["SPX"]["rv_1"]
    record("rapporto_5_1", "SPX", "media dei rapporti giornalieri RV5/RV1", float(r5.mean()))
    check(27, "five-minute SPX RV about 3% higher than one-minute (mean of daily ratios), in per cent", "3",
          100 * (r5.mean() - 1), "intero", f"rapporto medio {r5.mean():.4f}")
    check(68, "SPX mean five-minute to one-minute variance ratio", "1.032", r5.mean(), "d3")
    for s, g in series.items():
        miss = int(g["n_missing_minutes"].sum())
        record("minuti_mancanti", s, "somma di n_missing_minutes", miss, f"massimo {int(g['n_missing_minutes'].max())}")
        check(69, f"No missing minutes ({s})", "0", miss, "intero")
        check(68, f"SPX and SPY compared on the 247 regular sessions ({s})", "247", len(g), "intero")

    # 5. Table B.1.
    for s, by_k in TABLE_B1_THESIS.items():
        for k in TABLE_B1_K:
            row = table[(table["series"] == s) & (table["k_minutes"] == k)].iloc[0]
            tm, tse, tmed = by_k[k]
            check(69, f"Table B.1 {s} k={k}: mean", tm, row["mean_daily_ratio"], "d3")
            check(69, f"Table B.1 {s} k={k}: s.e.", tse, row["se_mean_daily_ratio"], "d3")
            check(69, f"Table B.1 {s} k={k}: median", tmed, row["median_daily_ratio"], "d3")

    # 6. Table 3.3: the number of returns in each window, from the daily panel.
    integrity(len(panel) == ALL_SESSIONS_EXPECTED and panel["quote_date"].is_unique, "07 panel: one row per day expected")
    early = pd.to_numeric(panel["is_early_close"], errors="coerce") == 1
    integrity(set(panel.loc[early, "quote_date"]) == EARLY_CLOSES, "07 panel: unexpected early closes")
    cnt = {c: pd.to_numeric(panel[c], errors="coerce") for c in
           ("n_returns_full_session", "n_returns_open_window", "n_returns_fwd_short")}
    integrity(((cnt["n_returns_open_window"] + cnt["n_returns_fwd_short"]) == cnt["n_returns_full_session"]).all(),
              "07 panel: the opening window plus the following window differ from the whole session")

    # Each count must be the same on every session of its kind; RV_{d-1} uses the previous session
    # when that one is regular.
    rv_reg = single(cnt["n_returns_full_session"][~early], "RV_d, sessioni regolari")
    rv_early = single(cnt["n_returns_full_session"][early], "RV_d, chiusure anticipate")
    open_all = single(cnt["n_returns_open_window"], "SpotRV_open")
    fwd_reg = single(cnt["n_returns_fwd_short"][~early], "FwdRV_short, sessioni regolari")
    ordered = panel.sort_values("quote_date").reset_index(drop=True)
    prev_n = pd.to_numeric(ordered["n_returns_full_session"], errors="coerce").shift(1)
    prev_early = (pd.to_numeric(ordered["is_early_close"], errors="coerce") == 1).shift(1, fill_value=False)
    lag_reg = single(prev_n[(~prev_early) & prev_n.notna()], "RV_{d-1}, sessione precedente regolare")
    for voce, v in (("RV_d, sessione regolare", rv_reg), ("RV_d, chiusura anticipata", rv_early),
                    ("RV_{d-1}, sessione precedente regolare", lag_reg), ("SpotRV_open", open_all),
                    ("FwdRV_short, sessione regolare", fwd_reg)):
        record("tabella_3_3", "SPX", f"rendimenti: {voce}", v)
    record("tabella_3_3", "SPX", "rendimenti: FwdRV_short, chiusura anticipata",
           single(cnt["n_returns_fwd_short"][early], "FwdRV_short, chiusure anticipate"), "non riportato in tesi")
    check(26, "Table 3.3: RV_d returns (09:31,16:00]", "389", rv_reg, "intero")
    check(26, "Table 3.3: RV_{d-1} returns", "389", lag_reg, "intero", "sessione precedente regolare")
    check(26, "Table 3.3: SpotRV_open returns (09:31,10:00]", "29", open_all, "intero")
    check(26, "Table 3.3: FwdRV_short returns (10:00,16:00]", "360", fwd_reg, "intero")
    check(26, "Table 3.3 note: 209 for RV_d on the three early closes", "209", rv_early, "intero")
    check(26, "Table 3.3 note: three early closes", "3", int(early.sum()), "intero")

    # Output and verdict.
    pd.DataFrame(numbers).to_csv(OUTPUT_DIR / OUT_NUMBERS, index=False)
    th = pd.DataFrame(thesis_rows)[["pagina", "voce", "valore_tesi", "valore_calcolato", "precisione", "esito", "nota"]]
    th.to_csv(OUTPUT_DIR / OUT_THESIS, index=False)

    n_ok = int((th["esito"] == "OK").sum())
    n_diff = int((th["esito"] == "DIVERSO").sum())
    print()
    print("=" * 120)
    print(f"COMPARISON WITH THE THESIS: {n_ok} OK, {n_diff} DIFFERENT of {len(th)} items")
    for _, r in th[th["esito"] == "DIVERSO"].iterrows():
        print(f"  DIFFERENT p. {r['pagina']}: {r['voce']} | thesis {r['valore_tesi']} | computed {r['valore_calcolato']} | {r['nota']}")
    print(f"VERDICT: {'all values match' if n_diff == 0 else 'some values are DIFFERENT (see above)'}")
    print(f"Output in {OUTPUT_DIR}")
    print(f"Time: {time.time() - t0:.1f} s")


def main():
    """Run the two parts in order."""
    rv_signature()
    rv_signature_text_numbers()


if __name__ == "__main__":
    main()
