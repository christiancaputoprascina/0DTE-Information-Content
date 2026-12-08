"""Step 01: keep only the 0DTE quotes from the raw Cboe files.

Each raw file holds one trading day of SPXW quotes at one-minute intervals, for every expiration.
For each day the script reads the file once with DuckDB and writes a CSV that has
  - only the rows whose quote date equals the expiration date (the 0DTE contracts),
  - quote_datetime split into quote_date and quote_time,
  - a new expiration_time column (16:00:00, or 13:00:00 on early closes),
  - no quotes after the close.
Row order and values stay as they are in the Cboe file.

Input:  CBOE/Data/00_inputs/CBOE_raw/UnderlyingOptionsIntervals_60sec_calcs_oi_YYYY-MM-DD.zip
        (as downloaded from Cboe DataShop), or the same files already unzipped (.csv)
Output: CBOE/Data/01_filter_0dte/, one CSV per day plus a report with the row counts
"""

import csv
import re
import tempfile
import time
import zipfile
from pathlib import Path

import duckdb

from common import INPUT_DIR, YEAR, close_time, output_dir

# Input folder, output folder and report file.
RAW_DIR = INPUT_DIR / "CBOE_raw"
OUTPUT_DIR = output_dir("01_filter_0dte")
REPORT_FILE = OUTPUT_DIR / f"01_filter_report_{YEAR}.csv"

THREADS = 8  # DuckDB threads

# Raw file names look like UnderlyingOptionsIntervals_60sec_calcs_oi_2025-01-02.zip.
RAW_PATTERN = re.compile(r"UnderlyingOptionsIntervals_60sec_calcs_oi_(\d{4})-(\d{2})-(\d{2})\.(csv|zip)$")

# Sanity range for the daily count: a normal day has about 455k 0DTE rows.
EXPECTED_0DTE_ROWS = (300_000, 650_000)


def sql_path(path) -> str:
    """Quote a file path for use inside a DuckDB query."""
    return "'" + str(path).replace("\\", "/").replace("'", "''") + "'"


def sql_string(value: str) -> str:
    """Quote a text value as an SQL string literal."""
    return "'" + value.replace("'", "''") + "'"


def sql_identifier(name: str) -> str:
    """Quote a column name for SQL."""
    return '"' + name.replace('"', '""') + '"'


def read_raw(path) -> str:
    """DuckDB read_csv call for a raw file. Every column is read as text, so the values are written
    out exactly as they appear in the Cboe file.
    """
    return f"""
        read_csv(
            {sql_path(path)},
            header = true,
            all_varchar = true,
            ignore_errors = false
        )
    """


def raw_inputs() -> list[tuple[str, Path]]:
    """Find the raw files of the year, one per day. When a day has both the zip and the unzipped
    CSV, the CSV is used.
    """
    by_day = {}
    for f in sorted(RAW_DIR.glob(f"UnderlyingOptionsIntervals_60sec_calcs_oi_{YEAR}-*")):
        m = RAW_PATTERN.search(f.name)
        if m:
            day = "-".join(m.groups()[:3])
            if m.group(4) == "csv" or day not in by_day:
                by_day[day] = f
    return sorted(by_day.items())


def unzip_csv(zip_file: Path, folder: str) -> Path:
    """Extract the CSV inside a raw zip into `folder` and return its path. Each zip should contain
    exactly one CSV.
    """
    with zipfile.ZipFile(zip_file) as z:
        members = [n for n in z.namelist() if n.lower().endswith(".csv")]
        if len(members) != 1:
            raise ValueError(f"{zip_file.name}: expected one CSV, found {len(members)}")
        return Path(z.extract(members[0], folder))


def raw_columns(con, path) -> list[str]:
    """Column names of a raw file, as DuckDB reads them."""
    return [row[0] for row in con.execute(f"DESCRIBE SELECT * FROM {read_raw(path)}").fetchall()]


def datetime_column(columns: list[str]) -> str:
    """Name of the timestamp column: some Cboe files call it quote_datetime, others
    quoted_datetime.
    """
    for name in ("quote_datetime", "quoted_datetime"):
        if name in columns:
            return name
    raise ValueError("Column quote_datetime or quoted_datetime not found.")


def output_columns(columns: list[str], dt_col: str) -> str:
    """Build the SELECT list of the output file. The timestamp is split into quote_date and
    quote_time, expiration_time goes right after expiration, and every other column keeps its
    original position.
    """
    parts = []
    for col in columns:
        col_sql = sql_identifier(col)
        if col == dt_col:
            parts.append(f"substr(trim({col_sql}), 1, 10) AS quote_date")
            parts.append(f"substr(trim({col_sql}), 12, 8) AS quote_time")
        elif col == "expiration":
            parts.append(col_sql)
            parts.append("expiration_time")
        else:
            parts.append(col_sql)
    return ",\n            ".join(parts)


def filter_day(con, raw_file, output_file, session_close: str) -> dict:
    """Filter one day of quotes and write the result to `output_file`. Returns the row counts and
    the first and last quote times kept, which end up in the report.
    """
    columns = raw_columns(con, raw_file)
    dt_col = datetime_column(columns)
    if "expiration" not in columns:
        raise ValueError(f"Column expiration not found in {raw_file.name}")

    # A row is 0DTE when its quote date equals the expiration date, and it is kept if it was quoted
    # no later than the close.
    dt_sql = sql_identifier(dt_col)
    is_0dte = f"substr(trim({dt_sql}), 1, 10) = trim({sql_identifier('expiration')})"
    quote_time = f"trim(substr(trim({dt_sql}), 12, 8))"
    in_session = f"{quote_time} <= {sql_string(session_close)}"

    # Counts for the report: all rows, 0DTE rows, rows kept, first and last time kept.
    total_rows, rows_0dte, rows_kept, first_time, last_time = con.execute(f"""
        SELECT
            COUNT(*),
            SUM(CASE WHEN {is_0dte} THEN 1 ELSE 0 END),
            SUM(CASE WHEN {is_0dte} AND {in_session} THEN 1 ELSE 0 END),
            MIN(CASE WHEN {is_0dte} AND {in_session} THEN {quote_time} END),
            MAX(CASE WHEN {is_0dte} AND {in_session} THEN {quote_time} END)
        FROM {read_raw(raw_file)}
    """).fetchone()
    rows_0dte = rows_0dte or 0
    rows_kept = rows_kept or 0

    # Write the kept rows to a fresh CSV, with expiration_time added next to expiration.
    if output_file.exists():
        output_file.unlink()

    con.execute(f"""
        COPY (
            WITH src AS (
                SELECT
                    *,
                    {sql_string(session_close)} AS expiration_time
                FROM {read_raw(raw_file)}
                WHERE {is_0dte}
            )
            SELECT
                {output_columns(columns, dt_col)}
            FROM src
            WHERE {in_session}
        )
        TO {sql_path(output_file)}
        (
            HEADER,
            DELIMITER ','
        )
    """)

    return {
        "total_rows": total_rows,
        "rows_0dte": rows_0dte,
        "rows_removed_after_close": rows_0dte - rows_kept,
        "rows_kept": rows_kept,
        "first_time_kept": first_time,
        "last_time_kept": last_time,
    }


def main():
    """Run the filter on every raw file of the year, print one line per day and write the report.
    """
    raw_files = raw_inputs()
    if not raw_files:
        raise FileNotFoundError(f"No raw Cboe files for {YEAR} (zip or CSV) in {RAW_DIR}")

    con = duckdb.connect()
    con.execute(f"SET threads = {THREADS}")
    con.execute("SET preserve_insertion_order = true")  # keep the row order of the raw file

    # Console header.
    print("=" * 100)
    print("0DTE FILTER: 0DTE rows, quote_date/quote_time, expiration_time, cut at the close")
    print(f"Input:  {RAW_DIR} ({len(raw_files)} files)")
    print(f"Output: {OUTPUT_DIR}")
    print("=" * 100)

    # The report gets one row per day.
    start_all = time.time()
    with open(REPORT_FILE, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow([
            "input_file", "output_file", "expiration_time", "total_rows", "rows_0dte",
            "rows_removed_after_close", "rows_kept", "first_time_kept", "last_time_kept",
            "elapsed_seconds",
        ])

        for i, (day, raw_file) in enumerate(raw_files, start=1):
            # Output name and closing time of the day (13:00 on early closes).
            y, m, d = day.split("-")
            session_close = close_time(day)
            output_file = OUTPUT_DIR / f"01_0DTE_{y}_{m}_{d}.csv"

            # Zips are extracted one at a time into a temporary folder that is deleted right after.
            start = time.time()
            with tempfile.TemporaryDirectory(prefix="cboe_raw_") as tmp:
                csv_file = unzip_csv(raw_file, tmp) if raw_file.suffix == ".zip" else raw_file
                stats = filter_day(con, csv_file, output_file, session_close)
            elapsed = time.time() - start

            # Report row, console line, and a warning if the 0DTE count looks unusual.
            writer.writerow([
                raw_file.name, output_file.name, session_close, stats["total_rows"],
                stats["rows_0dte"], stats["rows_removed_after_close"], stats["rows_kept"],
                stats["first_time_kept"], stats["last_time_kept"], round(elapsed, 2),
            ])

            print(f"[{i}/{len(raw_files)}] {output_file.name}: {stats['rows_kept']:,} rows kept "
                  f"of {stats['rows_0dte']:,} 0DTE ({stats['total_rows']:,} in the file), "
                  f"times {stats['first_time_kept']}-{stats['last_time_kept']}, "
                  f"expiry {session_close}, {elapsed:.1f} s")
            if not EXPECTED_0DTE_ROWS[0] <= stats["rows_0dte"] <= EXPECTED_0DTE_ROWS[1]:
                print("    WARNING: the number of 0DTE rows is far from the usual ~455k.")

    # Where the report went and how long the run took.
    print("=" * 100)
    print(f"Report: {REPORT_FILE}")
    print(f"Total time: {(time.time() - start_all) / 60:.1f} minutes")


if __name__ == "__main__":
    main()
