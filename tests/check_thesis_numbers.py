"""check_thesis_numbers.py: summary of the comparisons between the outputs and the numbers in the
thesis (the NN_thesis_check.csv files written by the scripts).

  python3 tests/check_thesis_numbers.py

Expected: 610 comparisons. 601 match (OK), 6 are informational (INFO), and 3 (DIVERSO) are about
the wording of three sentences rather than about numbers. The exit code is 0 when the result is
as expected.
"""

import sys
from pathlib import Path

# The scripts' folder, so that common can be imported.
sys.path.insert(0, str(Path(__file__).absolute().parents[1] / "Code"))

import pandas as pd  # noqa: E402

from common import DATA_DIR  # noqa: E402

# Expected count for each outcome (column esito). DIVERSO means different.
EXPECTED = {"OK": 601, "INFO": 6, "DIVERSO": 3}
# The three known differences: sentences whose wording, not the number, differs from the thesis.
KNOWN_DIFFERENCES = {
    ("09_thesis_check.csv", "agreement closer near ATM"),
    ("10_thesis_check.csv", "factor of about six"),
    ("11_thesis_check.csv", "give the same strips"),
}


def main():
    """Count the outcomes in every *_thesis_check.csv, list any difference that is not one of the
    three known ones, and exit with 0 only if the totals are the expected ones.
    """
    files = sorted(DATA_DIR.glob("*/*_thesis_check.csv"))
    if not files:
        sys.exit(f"No *_thesis_check.csv files in {DATA_DIR}: run the pipeline first.")

    # One line per file with the count of each outcome. Every DIVERSO row that is not a known
    # difference is collected.
    totals, unexpected = {}, []
    print(f"{'file':42s} {'OK':>5s} {'INFO':>5s} {'DIVERSO':>8s}")
    for f in files:
        d = pd.read_csv(f)
        counts = d["esito"].astype(str).value_counts().to_dict()
        for k, v in counts.items():
            totals[k] = totals.get(k, 0) + v
        print(f"{f.parent.name + '/' + f.name:42s} {counts.get('OK', 0):5d} {counts.get('INFO', 0):5d} "
              f"{counts.get('DIVERSO', 0):8d}")
        for _, row in d[d["esito"].astype(str) == "DIVERSO"].iterrows():
            voce = str(row["voce"])
            if not any(f.name == name and key in voce for name, key in KNOWN_DIFFERENCES):
                unexpected.append(f"{f.name}, p. {row['pagina']}: {voce}")

    # Totals and verdict.
    n = sum(totals.values())
    print(f"\nTotal: {n} comparisons, " + ", ".join(f"{k} {v}" for k, v in sorted(totals.items())))
    if totals == EXPECTED and not unexpected:
        print("Result as expected: every number checked is reproduced.")
        sys.exit(0)
    for item in unexpected:
        print(f"Unexpected difference: {item}")
    print(f"Result differs from the expected {EXPECTED}.")
    sys.exit(1)


if __name__ == "__main__":
    main()
