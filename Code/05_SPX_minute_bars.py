"""Step 05: one-minute bars of the S&P 500 index (SPX) and daily realized variance.

For each monthly Bloomberg Excel file the script converts the times from Rome to New York and
labels each bar at the end of its interval. It keeps the days of the file's month and the bars up
to each day's close (13:00 on the early closes), then computes the returns between consecutive
closes and the daily RV, repeated on every row. It is the only implementation of realized variance
in the pipeline.

Input:  CBOE/Data/00_inputs/SPX_excel/ (Jan.xlsx ... Dec.xlsx)
Output: CBOE/Data/05_spx_minute_bars/ (05_SPX_01_RV.csv ... 05_SPX_12_RV.csv)
"""

import re
from datetime import datetime, time
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from common import DATA_DIR, EARLY_CLOSE_TIMES_HHMM, INPUT_DIR, REGULAR_CLOSE, output_dir

# Underlying, folders and output prefix.
UNDERLYING = "SPX"

SPX_EXCEL_DIR = INPUT_DIR / "SPX_excel"
OUTPUT_DIR = output_dir("05_spx_minute_bars")
OUTPUT_FILE_PREFIX = "05_"

# The times in the Excel files are Rome time (the first bar of the day is "15:30 - 15:31", that is
# 09:30 ET). ZoneInfo also handles the weeks when Rome and New York are five hours apart instead of
# six, because daylight saving time starts and ends on different dates.
SOURCE_TZ = "Europe/Rome"

# Output and filters in New York time.
TARGET_TZ = "America/New_York"

# Market close: 16:00, or 13:00 on the early closes, where the bars after the close are dropped
# (EARLY_CLOSE_TIMES_HHMM in common.py, format HH:MM).
DEFAULT_MARKET_CLOSE = REGULAR_CLOSE[:5]  # "16:00"

# The Close of the Bloomberg bar "15:30 - 15:31" is the price at the end of the interval, so the
# bar is labelled with the end time, like the MFIV timestamps (390 bars, 09:31-16:00). The daily RV
# is the same either way, but the intraday windows are not shifted by one minute.
LABEL_AT_INTERVAL_END = True

# RV column: "daily" is the daily RV repeated on every row of the day, "interval" the contribution
# of each interval, "cumulative" the RV accumulated during the day.
RV_MODE = "daily"


# Month names as they appear in the file names and in the Bloomberg date markers.
MONTHS = {
    "JAN": 1,
    "FEB": 2,
    "MAR": 3,
    "APR": 4,
    "MAY": 5,
    "JUN": 6,
    "JUL": 7,
    "AUG": 8,
    "SEP": 9,
    "SEPT": 9,
    "OCT": 10,
    "NOV": 11,
    "DEC": 12,
}


def get_month_from_filename(input_file):
    """Month number from the file name (Jan.xlsx gives 1). Raises ValueError for any other name."""
    stem = input_file.stem.strip().upper()

    if stem not in MONTHS:
        raise ValueError(f"Month not recognised from the file name: {input_file.name}")

    return MONTHS[stem]


def get_output_filename(month_number):
    """Name of the monthly output file, such as 05_SPX_01_RV.csv."""
    return f"{OUTPUT_FILE_PREFIX}SPX_{month_number:02d}_RV.csv"


def clean_column_name(col):
    """Column name in lower case without spaces or underscores, for matching."""
    return (
        str(col)
        .strip()
        .lower()
        .replace(" ", "")
        .replace("_", "")
    )


def find_column(df, possible_names):
    """First column of df that matches one of possible_names, ignoring case, spaces and
    underscores.
    """
    cleaned_columns = {
        clean_column_name(c): c
        for c in df.columns
    }

    for name in possible_names:
        key = clean_column_name(name)

        if key in cleaned_columns:
            return cleaned_columns[key]

    raise ValueError(f"Column not found. Looked for one of: {possible_names}")


def is_date_marker(value):
    """True for the rows that open a new day in the Bloomberg sheet, such as
    02JAN2025_00:00:00.000000.
    """
    if pd.isna(value):
        return False

    s = str(value).strip().upper()

    pattern = r"^\d{2}(JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|SEPT|OCT|NOV|DEC)\d{4}_"

    return re.match(pattern, s) is not None


def parse_date_marker(value):
    """Date of a marker row such as 02JAN2025_00:00:00.000000."""
    s = str(value).strip().upper()
    date_part = s.split("_")[0]

    match = re.match(
        r"^(\d{2})(JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|SEPT|OCT|NOV|DEC)(\d{4})$",
        date_part
    )

    if match is None:
        raise ValueError(f"Date format not recognised: {value}")

    day = int(match.group(1))
    month_text = match.group(2)
    year = int(match.group(3))

    month = MONTHS[month_text]

    return datetime(year, month, day).date()


def parse_interval_time(value):
    """Time of a Bloomberg interval such as "15:30 - 15:31": the end (15:31) with
    LABEL_AT_INTERVAL_END = True, the start (15:30) otherwise.
    """
    if pd.isna(value):
        return None

    if isinstance(value, time):
        return value.strftime("%H:%M")

    if isinstance(value, pd.Timestamp):
        return value.strftime("%H:%M")

    s = str(value).strip()

    matches = re.findall(r"(\d{1,2}):(\d{2})", s)

    if not matches:
        return None

    if LABEL_AT_INTERVAL_END and len(matches) >= 2:
        hour, minute = matches[1]
    else:
        hour, minute = matches[0]

    return f"{int(hour):02d}:{int(minute):02d}"


def convert_to_target_time(date_value, time_value):
    """Date and HH:MM time in SOURCE_TZ (Rome), converted to TARGET_TZ (New York)."""
    hour, minute = map(int, time_value.split(":"))

    dt_source = datetime(
        date_value.year,
        date_value.month,
        date_value.day,
        hour,
        minute,
        tzinfo=ZoneInfo(SOURCE_TZ)
    )

    dt_target = dt_source.astimezone(ZoneInfo(TARGET_TZ))

    return dt_target.date(), dt_target.strftime("%H:%M")


def time_to_minutes(value):
    """HH:MM as minutes after midnight, or NaN."""
    if pd.isna(value):
        return np.nan

    s = str(value).strip()

    match = re.search(r"(\d{1,2}):(\d{2})", s)

    if match is None:
        return np.nan

    hour = int(match.group(1))
    minute = int(match.group(2))

    return hour * 60 + minute


def to_numeric_clean(series):
    """Text to numbers, dropping thousands separators; empty values become NaN."""
    return pd.to_numeric(
        series.astype(str)
        .str.replace(",", "", regex=False)
        .str.strip()
        .replace({"": np.nan, "nan": np.nan, "None": np.nan}),
        errors="coerce"
    )


def convert_single_file(input_file):
    """Turn one monthly Excel file into the CSV of one-minute bars with the daily RV, and print
    what was kept and what was dropped.
    """
    expected_month = get_month_from_filename(input_file)

    print(f"\nConverting: {input_file.name}")
    print(f"Expected month: {expected_month:02d}")

    # Read the sheet and find the columns, whatever their exact names.
    raw = pd.read_excel(input_file, sheet_name=0)
    raw.columns = [str(c).strip() for c in raw.columns]

    time_col = find_column(raw, ["Time Interval", "TimeInterval", "Time"])
    open_col = find_column(raw, ["Open"])
    close_col = find_column(raw, ["Close"])
    high_col = find_column(raw, ["High"])
    low_col = find_column(raw, ["Low"])
    net_change_col = find_column(raw, ["Net Chg", "Net Change", "NetChange"])
    tick_count_col = find_column(raw, ["Tick Count", "TickCount"])
    volume_col = find_column(raw, ["Volume", "Volumr"])

    # Walk down the sheet: a date marker starts a new day, and the rows after it are that day's
    # bars. Rows without a time or a close, and the summary row, are skipped.
    rows = []
    current_date = None

    for _, row in raw.iterrows():
        time_value = row[time_col]

        if is_date_marker(time_value):
            current_date = parse_date_marker(time_value)
            continue

        if pd.isna(time_value):
            continue

        if str(time_value).strip().lower() == "summary":
            continue

        if current_date is None:
            continue

        interval_time = parse_interval_time(time_value)

        if interval_time is None:
            continue

        if pd.isna(row[close_col]):
            continue

        target_date, target_time = convert_to_target_time(
            current_date,
            interval_time
        )

        rows.append({
            "Underlying": UNDERLYING,
            "Date": target_date,
            "time": target_time,
            "open": row[open_col],
            "close": row[close_col],
            "high": row[high_col],
            "low": row[low_col],
            "net change": row[net_change_col],
            "tick count": row[tick_count_col],
            "volume": row[volume_col],
        })

    # One row per bar, in New York time.
    df = pd.DataFrame(rows)

    if df.empty:
        print(f"WARNING: no valid data found in {input_file.name}")
        return

    rows_initial = len(df)

    # Month filter: keep the dates that fall in the file's month after the conversion to New York.
    # The bar at midnight in Italy on the first of the month is still the afternoon of the day
    # before in New York.
    df["Date"] = pd.to_datetime(df["Date"])

    df = df[df["Date"].dt.month == expected_month].copy()

    rows_after_month_filter = len(df)
    rows_removed_wrong_month = rows_initial - rows_after_month_filter

    if df.empty:
        print(f"WARNING: no data left after the month filter in {input_file.name}")
        return

    # Time filter, with each day's close.
    df["_date_str"] = df["Date"].dt.strftime("%Y-%m-%d")

    df["_close_minutes"] = df["_date_str"].map(
        lambda d: time_to_minutes(EARLY_CLOSE_TIMES_HHMM.get(d, DEFAULT_MARKET_CLOSE))
    )

    df["_time_minutes"] = df["time"].apply(time_to_minutes)

    rows_before_time_filter = len(df)

    early_rows_before = int(df["_date_str"].isin(EARLY_CLOSE_TIMES_HHMM).sum())

    df = df[df["_time_minutes"] <= df["_close_minutes"]].copy()

    rows_after_time_filter = len(df)
    rows_removed_after_close = rows_before_time_filter - rows_after_time_filter

    early_rows_after = int(df["_date_str"].isin(EARLY_CLOSE_TIMES_HHMM).sum())

    df = df.drop(columns=["_time_minutes", "_close_minutes", "_date_str"])

    if df.empty:
        print(f"WARNING: no data left after the close filter in {input_file.name}")
        return

    # Numbers.
    numeric_cols = [
        "open",
        "close",
        "high",
        "low",
        "net change",
        "tick count",
        "volume",
    ]

    for col in numeric_cols:
        df[col] = to_numeric_clean(df[col])

    df = df.dropna(subset=["close"]).copy()

    # Prices that are not positive (the log would be -inf) are reported and dropped.
    non_positive = int((df["close"] <= 0).sum())

    if non_positive > 0:
        print(f"WARNING: {non_positive} rows with close <= 0, dropped")
        df = df[df["close"] > 0].copy()

    if df.empty:
        print(f"WARNING: no data left after the numeric cleaning in {input_file.name}")
        return

    # Sort.
    df = df.sort_values(
        ["Underlying", "Date", "time"]
    ).reset_index(drop=True)

    # Realized variance, after the month and close filters: squared log returns between consecutive
    # closes, summed over the day.
    df["log_return"] = (
        np.log(df["close"])
        - np.log(df.groupby(["Underlying", "Date"])["close"].shift(1))
    )

    df["rv_interval"] = df["log_return"] ** 2

    daily_rv = (
        df.groupby(["Underlying", "Date"], as_index=False)["rv_interval"]
        .sum()
        .rename(columns={"rv_interval": "daily_RV"})
    )

    df = df.merge(
        daily_rv,
        on=["Underlying", "Date"],
        how="left"
    )

    # RV column according to RV_MODE.
    if RV_MODE == "daily":
        df["RV"] = df["daily_RV"]

    elif RV_MODE == "interval":
        df["RV"] = df["rv_interval"]

    elif RV_MODE == "cumulative":
        df["RV"] = (
            df.groupby(["Underlying", "Date"])["rv_interval"]
            .cumsum()
        )

    else:
        raise ValueError("RV_MODE must be 'daily', 'interval' or 'cumulative'")

    # Final output.
    final_df = df[
        [
            "Underlying",
            "Date",
            "time",
            "open",
            "close",
            "high",
            "low",
            "net change",
            "tick count",
            "volume",
            "RV",
        ]
    ].copy()

    final_df["Date"] = final_df["Date"].dt.strftime("%Y-%m-%d")

    output_file = OUTPUT_DIR / get_output_filename(expected_month)

    final_df.to_csv(
        output_file,
        index=False,
        encoding="utf-8-sig"
    )

    # Check per day: number of bars and last time kept.
    per_day = (
        final_df.groupby("Date")
        .agg(n=("close", "size"), last=("time", "max"))
    )

    print(f"Written: {output_file.name}")
    print(f"Valid rows at the start:              {rows_initial}")
    print(f"Dropped, outside the month:           {rows_removed_wrong_month}")
    print(f"Dropped, after the close:             {rows_removed_after_close}")
    print(f"Final rows:                           {len(final_df)}")
    print(f"Bars per day: min {per_day['n'].min()} max {per_day['n'].max()}")
    print(f"Last time kept: {sorted(per_day['last'].unique())}")

    if early_rows_before > 0:
        print(f"  early close this month: {early_rows_before} rows before, "
              f"{early_rows_after} after the filter")


def spx_minute_bars():
    """Convert every monthly SPX Excel file in SPX_excel/, in month order."""
    if not SPX_EXCEL_DIR.exists():
        raise FileNotFoundError(
            f"SPX Excel folder not found: {SPX_EXCEL_DIR}"
        )

    print(f"Data folder:         {DATA_DIR}")
    print(f"Excel files in:      {SPX_EXCEL_DIR}")
    print(f"CSV files to:        {OUTPUT_DIR}")
    print(f"Default close:       {DEFAULT_MARKET_CLOSE}")
    print(f"Early close: {EARLY_CLOSE_TIMES_HHMM}")
    print(f"Label at interval end: {LABEL_AT_INTERVAL_END}")

    # Monthly Excel files, skipping Office lock files (~$) and files with other names.
    excel_files = []

    for file in SPX_EXCEL_DIR.iterdir():
        if not file.is_file():
            continue

        if file.name.startswith("~$"):
            continue

        if file.suffix.lower() not in [".xlsx", ".xls"]:
            continue

        try:
            get_month_from_filename(file)
            excel_files.append(file)
        except ValueError:
            continue

    excel_files = sorted(
        excel_files,
        key=lambda x: get_month_from_filename(x)
    )

    print("\nExcel files found:")

    for file in excel_files:
        print(f"- {file.name}")

    if not excel_files:
        raise FileNotFoundError(
            f"No monthly Excel files found in: {SPX_EXCEL_DIR}. "
            "The files must be named Jan.xlsx, Feb.xlsx, ..., Dec.xlsx"
        )

    for file in excel_files:
        convert_single_file(file)

    print("\nConversion done.")


def main():
    """Run step 05."""
    spx_minute_bars()


if __name__ == "__main__":
    main()
