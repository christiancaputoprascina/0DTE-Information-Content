"""common.py: paths, the 2025 calendar and small helpers shared by the scripts.

Every script Code/NN_Name.py writes to CBOE/Data/NN_name/ and reads the outputs of the earlier
scripts plus CBOE/Data/00_inputs/. To keep the data in another folder, set the environment
variable ODTE_DATA_DIR.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def _fix_hash_seed():
    """Restart the running script with PYTHONHASHSEED=0 if it is not set yet. The last digits of
    the pyfixest estimates depend on Python's hash seed, so without this two runs could differ
    slightly.
    """
    main_file = getattr(sys.modules.get("__main__"), "__file__", None)
    if main_file and os.environ.get("PYTHONHASHSEED") != "0":
        os.environ["PYTHONHASHSEED"] = "0"
        os.execv(sys.executable, [sys.executable, main_file, *sys.argv[1:]])


# Runs as soon as a script imports this module.
_fix_hash_seed()

# Paths.
CODE_DIR = Path(__file__).absolute().parent  # .../Code
ROOT = CODE_DIR.parent  # project folder, with Code/ and CBOE/
DATA_DIR = Path(os.environ["ODTE_DATA_DIR"]) if os.environ.get("ODTE_DATA_DIR") else ROOT / "CBOE" / "Data"
INPUT_DIR = DATA_DIR / "00_inputs"


def output_dir(name: str) -> Path:
    """Output folder CBOE/Data/<name>/, created if it does not exist."""
    folder = DATA_DIR / name
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def path(pair) -> Path:
    """Path of a file inside CBOE/Data, given as (folder, file name)."""
    return DATA_DIR / pair[0] / pair[1]


def require(p: Path):
    """Stop with a clear error when a file the script needs is missing."""
    if not p.exists():
        raise FileNotFoundError(f"Required file not found:\n{p}")


# The 2025 calendar.
YEAR = 2025

# Market close, New York time. In 2025 the NYSE closed at 13:00 on three days, and the SPXW options
# expiring on those days stopped trading at 13:00 as well.
REGULAR_CLOSE = "16:00:00"
EARLY_CLOSE = "13:00:00"
EARLY_CLOSE_DATES = ("2025-07-03", "2025-11-28", "2025-12-24")

# The same information in the formats the scripts use.
EARLY_CLOSE_TIMES = {d: EARLY_CLOSE for d in EARLY_CLOSE_DATES}  # "13:00:00"
EARLY_CLOSE_TIMES_HHMM = {d: EARLY_CLOSE[:5] for d in EARLY_CLOSE_DATES}  # "13:00"
EARLY_CLOSE_SECONDS = {d: 13 * 3600 for d in EARLY_CLOSE_DATES}
REGULAR_CLOSE_SECONDS = 16 * 3600


def close_time(quote_date) -> str:
    """Closing time of the session as HH:MM:SS (13:00:00 on the early closes)."""
    return EARLY_CLOSE_TIMES.get(str(quote_date)[:10], REGULAR_CLOSE)


def close_seconds(quote_date) -> int:
    """Closing time of the session in seconds after midnight."""
    return EARLY_CLOSE_SECONDS.get(str(quote_date)[:10], REGULAR_CLOSE_SECONDS)


# FOMC announcements and CPI releases in 2025.
FOMC_DATES = ("2025-01-29", "2025-03-19", "2025-05-07", "2025-06-18",
              "2025-07-30", "2025-09-17", "2025-10-29", "2025-12-10")
CPI_DATES = ("2025-01-15", "2025-02-12", "2025-03-12", "2025-04-10",
             "2025-05-13", "2025-06-11", "2025-07-15", "2025-08-12",
             "2025-09-11", "2025-10-24", "2025-12-18")

# Session with the highest realized variance of 2025 (the tariff episode), and the number of April
# sessions.
STRESS_DAY = "2025-04-07"
N_APRIL_SESSIONS = 21


# Small helpers for dates, numbers and CSV files.
def clean_date_series(series: pd.Series) -> pd.Series:
    """Turn dates or timestamps into YYYY-MM-DD strings. Values that cannot be read become NaN."""
    return pd.to_datetime(
        series.astype(str).str[:10], errors="coerce"
    ).dt.strftime("%Y-%m-%d")


def to_numeric_series(series: pd.Series) -> pd.Series:
    """Convert text to numbers, dropping thousands separators. Anything that is not a number
    becomes NaN.
    """
    return pd.to_numeric(
        series.astype(str).str.replace(",", "", regex=False).str.strip(),
        errors="coerce",
    )


def to_numeric_col(df: pd.DataFrame, col: str) -> pd.Series:
    """to_numeric_series applied to one column of a DataFrame."""
    return to_numeric_series(df[col])


def safe_write_csv(df: pd.DataFrame, path: Path, overwrite: bool = True):
    """Write a DataFrame to CSV without the index. With overwrite=True (the default) the old file
    is deleted first.
    """
    if path.exists() and overwrite:
        path.unlink()

    df.to_csv(path, index=False)


def nw_lag_length(T: int) -> int:
    """Newey-West lag for T observations: floor(4 (T/100)^(2/9))."""
    return int(np.floor(4.0 * ((float(T) / 100.0) ** (2.0 / 9.0))))


def make_log_column(df: pd.DataFrame, source_col: str, log_col: str):
    """Add df[log_col] = log(df[source_col]), with NaN where the value is missing or not positive.
    """
    x = pd.to_numeric(df[source_col], errors="coerce")
    df[log_col] = np.where(x > 0, np.log(x), np.nan)
