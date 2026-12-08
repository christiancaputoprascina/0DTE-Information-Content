"""Step 06: one-minute bars of SPY and realized variance, used only to compare the volatility
signature with the index (Appendix B, Table B.1).

Part 1: 1- and 10-minute bars from the monthly Bloomberg Excel files.
Part 2: forward realized variance over 30 and 60 minutes.
Part 3: removal of the duplicate minutes left by overlapping exports; returns and RV recomputed.

Input:  CBOE/Data/00_inputs/SPY_excel/ (25_01.xlsx ... 25_12.xlsx)
Output: CBOE/Data/06_spy_minute_bars/
"""

import re

import numpy as np
import pandas as pd

from common import INPUT_DIR, output_dir

# Folders, the twelve monthly Excel files and the output files.
OUTPUT_DIR = output_dir("06_spy_minute_bars")

SPY_EXCEL_DIR = INPUT_DIR / "SPY_excel"
EXCEL_FILES = [SPY_EXCEL_DIR / f"25_{i:02d}.xlsx" for i in range(1, 13)]
SHEET_NAME = "Worksheet"

OUT_1M = OUTPUT_DIR / "06_SPY_2025_1min.csv"
OUT_10M = OUTPUT_DIR / "06_SPY_2025_10min.csv"
OUT_1M_RV = OUTPUT_DIR / "06_SPY_2025_1min_with_RV.csv"
OUT_10M_RV = OUTPUT_DIR / "06_SPY_2025_10min_with_RV.csv"
OUT_CLEAN = OUTPUT_DIR / "06_SPY_2025_1min_clean_RV.csv"

# Columns of the bar files.
BAR_COLUMNS = [
    "Date",
    "Time Interval",
    "Close",
    "Net Chg",
    "Open",
    "High",
    "Low",
    "Tick Count",
    "Volume",
    "Log Return",
]


# Bloomberg opens each day with a row such as 02JAN2025_00:00:00.000000.
DATE_MARKER_RE = re.compile(r"^\d{2}[A-Z]{3}\d{4}_\d{2}:\d{2}:\d{2}\.\d{6}$")


def parse_date_marker(s: str) -> pd.Timestamp:
    """Date of a Bloomberg marker row such as 02JAN2025_00:00:00.000000."""
    d = s.split("_", 1)[0]  # "02JAN2025"
    return pd.to_datetime(d, format="%d%b%Y")


def is_time_interval(s: str) -> bool:
    """True for a time interval such as "09:30 - 09:31"."""
    return isinstance(s, str) and re.match(r"^\d{2}:\d{2}\s*-\s*\d{2}:\d{2}$", s.strip()) is not None


def start_time_from_interval(s: str) -> str:
    """Start time of an interval: "09:30 - 09:31" gives "09:30"."""
    return s.split("-")[0].strip()


def build_minute_bars():
    """Part 1: read the twelve monthly Excel files and write the 1-minute bars, and the 10-minute
    bars resampled from them, with Net Chg and Log Return computed within each day.
    """
    all_rows = []

    for f in EXCEL_FILES:
        if not f.exists():
            raise FileNotFoundError(f"File not found: {f}")

        df = pd.read_excel(f, sheet_name=SHEET_NAME)
        df.columns = [str(c).strip() for c in df.columns]

        # Drop the "Summary" rows.
        df = df[df["Time Interval"].astype(str).str.strip().ne("Summary")].copy()

        current_date = None

        for _, row in df.iterrows():
            ti = row["Time Interval"]
            if not isinstance(ti, str):
                continue
            ti = ti.strip()

            # Date marker.
            if DATE_MARKER_RE.match(ti):
                current_date = parse_date_marker(ti)
                continue

            # Intraday row.
            if current_date is not None and is_time_interval(ti):
                st = start_time_from_interval(ti)  # HH:MM
                dt = pd.to_datetime(f"{current_date.date()} {st}:00")
                all_rows.append({
                    "dt": dt,
                    "Close": row["Close"],
                    "Open": row["Open"],
                    "High": row["High"],
                    "Low": row["Low"],
                    "Tick Count": row["Tick Count"],
                    "Volume": row["Volume"],
                })

    raw = pd.DataFrame(all_rows).dropna(subset=["dt"]).sort_values("dt").set_index("dt")

    # 1 minute: as in the Excel files, plus Date and Log Return (reset every day).
    bars_1m = raw.copy()

    bars_1m["Date"] = bars_1m.index.date.astype(str)
    start_str_1m = bars_1m.index.strftime("%H:%M")
    end_str_1m = (bars_1m.index + pd.Timedelta(minutes=1)).strftime("%H:%M")
    bars_1m["Time Interval"] = start_str_1m + " - " + end_str_1m

    bars_1m["Net Chg"] = bars_1m.groupby("Date")["Close"].diff()
    bars_1m["Log Return"] = bars_1m.groupby("Date")["Close"].transform(lambda s: np.log(s).diff())

    bars_1m = bars_1m[BAR_COLUMNS]
    bars_1m.to_csv(OUT_1M, index=False)
    print(f"Written: {OUT_1M}")
    print(bars_1m.head())
    print(bars_1m.tail())

    # 10 minutes: resampled from the 1-minute bars.
    bars_10m = raw.resample("10min").agg({
        "Open": "first",
        "High": "max",
        "Low": "min",
        "Close": "last",
        "Tick Count": "sum",
        "Volume": "sum",
    }).dropna(subset=["Close"])

    bars_10m["Date"] = bars_10m.index.date.astype(str)
    start_str_10m = bars_10m.index.strftime("%H:%M")
    end_str_10m = (bars_10m.index + pd.Timedelta(minutes=10)).strftime("%H:%M")
    bars_10m["Time Interval"] = start_str_10m + " - " + end_str_10m

    bars_10m["Net Chg"] = bars_10m.groupby("Date")["Close"].diff()
    bars_10m["Log Return"] = bars_10m.groupby("Date")["Close"].transform(lambda s: np.log(s).diff())

    bars_10m = bars_10m[BAR_COLUMNS]
    bars_10m.to_csv(OUT_10M, index=False)
    print(f"\nWritten: {OUT_10M}")
    print(bars_10m.head())
    print(bars_10m.tail())


# Columns of the files with RV.
RV_COLUMNS = BAR_COLUMNS + [
    "RV30", "RV60", "RV30_fwd_excl", "RV60_fwd_excl",
    "Vol_RV30", "Vol_RV60", "Vol_RV30_fwd_excl", "Vol_RV60_fwd_excl",
]


def forward_rolling_sum(series: pd.Series, window: int) -> pd.Series:
    """Forward sum aligned at t: series[t] + ... + series[t + window - 1], computed as a rolling
    sum on the reversed series. NaN when fewer than window values are left.
    """
    return series.iloc[::-1].rolling(window=window, min_periods=window).sum().iloc[::-1]


def realized_variance():
    """Part 2: forward RV over 30 and 60 minutes within each day, with and without the current
    minute, and the matching volatilities. Writes the 1-minute file and a 10-minute file with the
    last row of each 10-minute block.
    """
    df = pd.read_csv(OUT_1M)

    # Date plus the start time of "Time Interval" ("HH:MM - HH:MM").
    start_time = df["Time Interval"].astype(str).str.split("-").str[0].str.strip()
    df["datetime"] = pd.to_datetime(df["Date"].astype(str) + " " + start_time + ":00", errors="coerce")

    df = df.dropna(subset=["datetime"]).sort_values("datetime").reset_index(drop=True)

    df["r"] = pd.to_numeric(df["Log Return"], errors="coerce")
    df["r2"] = df["r"] ** 2

    # RV within each day (reset every day).
    g = df.groupby("Date", sort=False, group_keys=False)

    # Current minute included.
    df["RV30"] = g["r2"].apply(lambda s: forward_rolling_sum(s.fillna(0.0), 30))
    df["RV60"] = g["r2"].apply(lambda s: forward_rolling_sum(s.fillna(0.0), 60))

    # Current minute excluded (a purely forward horizon).
    df["RV30_fwd_excl"] = g["r2"].apply(lambda s: forward_rolling_sum(s.shift(-1).fillna(0.0), 30))
    df["RV60_fwd_excl"] = g["r2"].apply(lambda s: forward_rolling_sum(s.shift(-1).fillna(0.0), 60))

    # Volatility (square root).
    df["Vol_RV30"] = np.sqrt(df["RV30"])
    df["Vol_RV60"] = np.sqrt(df["RV60"])
    df["Vol_RV30_fwd_excl"] = np.sqrt(df["RV30_fwd_excl"])
    df["Vol_RV60_fwd_excl"] = np.sqrt(df["RV60_fwd_excl"])

    df[RV_COLUMNS].to_csv(OUT_1M_RV, index=False)
    print("Saved 1-min:", OUT_1M_RV)

    # 10 minutes: the last row of each 10-minute block.
    df["bin10"] = df["datetime"].dt.floor("10min")
    df10 = df.sort_values("datetime").groupby(["Date", "bin10"], as_index=False).tail(1)

    df10[RV_COLUMNS].to_csv(OUT_10M_RV, index=False)
    print("Saved 10-min:", OUT_10M_RV)

    print("Rows 1-min:", len(df), "Rows 10-min:", len(df10))


def forward_sum(series, window):
    """Sum of the current value and the next window-1 values (t, t+1, ..., t+29 for window=30). NaN
    when the day ends before that.
    """
    return (
        series
        .iloc[::-1]
        .rolling(
            window=window,
            min_periods=window
        )
        .sum()
        .iloc[::-1]
    )


def clean():
    """Part 3: drop the duplicate minutes of the overlapping monthly exports, sort, recompute Log
    Return, RV30, RV60, their forward-only versions, the volatilities and Net Chg, and write the
    clean file.
    """
    df = pd.read_csv(OUT_1M_RV, low_memory=False)

    print(f"Rows at the start: {len(df):,}")

    # 1. Duplicates from the overlapping monthly exports (31 January and 31 October): same Date and
    # Time Interval; the first one is kept.
    df = df.drop_duplicates(
        subset=["Date", "Time Interval"],
        keep="first"
    ).copy()

    print(f"Rows after removing duplicates: {len(df):,}")

    # 2. Sort by date and start time ("15:30 - 15:31" gives "15:30").
    df["_date_sort"] = pd.to_datetime(
        df["Date"],
        errors="raise"
    )

    start_time = df["Time Interval"].str.extract(
        r"^\s*(\d{1,2}:\d{2})"
    )[0]

    df["_time_sort"] = pd.to_timedelta(
        start_time + ":00"
    )

    df = (
        df
        .sort_values(
            ["_date_sort", "_time_sort"],
            kind="mergesort"
        )
        .reset_index(drop=True)
    )

    # 3. Close as a number.
    df["Close"] = pd.to_numeric(
        df["Close"],
        errors="coerce"
    )

    # 4. Log Return_t = ln(Close_t / Close_t-1), within each day: the first minute of every day
    # stays NaN.
    df["Log Return"] = (
        df
        .groupby("Date", sort=False)["Close"]
        .transform(
            lambda x: np.log(x / x.shift(1))
        )
    )

    # 5. Squared returns. The first one of each day (NaN) counts as 0 in the RV, as in part 2.
    ret2 = df["Log Return"] ** 2

    first_row_day = (
        df
        .groupby("Date", sort=False)
        .cumcount()
        .eq(0)
    )

    ret2_for_rv = ret2.copy()

    ret2_for_rv.loc[
        first_row_day & ret2_for_rv.isna()
    ] = 0.0

    # 6. RV30 and RV60 (current minute included).
    for window in [30, 60]:

        rv_col = f"RV{window}"

        df[rv_col] = (
            ret2_for_rv
            .groupby(df["Date"], sort=False)
            .transform(
                lambda x: forward_sum(x, window)
            )
        )

    # 7. RV30_fwd_excl and RV60_fwd_excl: Return^2(t+1) + ... + Return^2(t+30 or t+60). The shift
    # leaves NaN on the last row of the day, which counts as 0, as in part 2.
    ret2_next = (
        ret2
        .groupby(df["Date"], sort=False)
        .shift(-1)
    )

    last_row_day = (
        df
        .groupby("Date", sort=False)
        .cumcount(ascending=False)
        .eq(0)
    )

    ret2_next.loc[
        last_row_day & ret2_next.isna()
    ] = 0.0

    for window in [30, 60]:

        col = f"RV{window}_fwd_excl"

        df[col] = (
            ret2_next
            .groupby(df["Date"], sort=False)
            .transform(
                lambda x: forward_sum(x, window)
            )
        )

    # 8. Volatility = square root of the RV.
    df["Vol_RV30"] = np.sqrt(df["RV30"])
    df["Vol_RV60"] = np.sqrt(df["RV60"])

    df["Vol_RV30_fwd_excl"] = np.sqrt(
        df["RV30_fwd_excl"]
    )

    df["Vol_RV60_fwd_excl"] = np.sqrt(
        df["RV60_fwd_excl"]
    )

    # 9. Net Chg recomputed after dropping the duplicates.
    df["Net Chg"] = (
        df
        .groupby("Date", sort=False)["Close"]
        .diff()
    )

    df = df.drop(
        columns=[
            "_date_sort",
            "_time_sort"
        ]
    )

    df.to_csv(
        OUT_CLEAN,
        index=False
    )

    # Summary and a first look at the clean file.
    print()
    print("Done.")
    print(f"File saved as: {OUT_CLEAN}")
    print()
    print(
        "Duplicates left:",
        df.duplicated(
            subset=["Date", "Time Interval"]
        ).sum()
    )
    print()
    print(
        df[
            [
                "Date", "Time Interval", "Close", "Net Chg", "Log Return",
                "RV30", "RV60", "RV30_fwd_excl", "RV60_fwd_excl",
                "Vol_RV30", "Vol_RV60", "Vol_RV30_fwd_excl", "Vol_RV60_fwd_excl",
            ]
        ].head(10)
    )


def main():
    """Part 1 if the Excel files are there (otherwise the existing 1-minute CSV is used), then
    parts 2 and 3.
    """
    # Without the Bloomberg Excel files, part 1 is skipped if the 1-minute CSV already exists.
    if all(f.exists() for f in EXCEL_FILES):
        build_minute_bars()
    elif OUT_1M.exists():
        missing = [f.name for f in EXCEL_FILES if not f.exists()]
        print(f"NOTE: {len(missing)} SPY Excel files missing in {SPY_EXCEL_DIR} ({', '.join(missing[:3])}...).")
        print(f"        Part 1 skipped: parts 2 and 3 start again from the existing file {OUT_1M.name}.")
    else:
        raise FileNotFoundError(
            f"The SPY Excel files are missing in {SPY_EXCEL_DIR} and there is no {OUT_1M.name}: cannot go on."
        )
    realized_variance()
    clean()


if __name__ == "__main__":
    main()
