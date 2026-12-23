"""
One-time download of the real Loughran-McDonald Master Dictionary CSV into
data/raw/. Requires internet access (not runnable in the sandboxed build
environment this project was assembled in).

The file is hosted by the University of Notre Dame Software Repository
for Accounting and Finance (SRAF); the exact filename/version changes as
McDonald updates it, so this script points at the human-facing download
page rather than guessing a versioned URL, and asks you to drop the
downloaded CSV at the path below -- this keeps the pipeline from silently
depending on a specific dictionary vintage/URL that may 404 later.

    1. Visit https://sraf.nd.edu/loughranmcdonald-master-dictionary/
    2. Download the current "Master Dictionary" CSV
    3. Save it to: data/raw/loughran_mcdonald_master_dict.csv
       (must have at least columns: Word, Negative, Positive, Uncertainty,
       Litigious -- nonzero = word carries that tag)

Run this script afterward only to verify the file is in place and
readable by text_features.load_lm_dictionary().
"""
from pathlib import Path

TARGET = Path(__file__).resolve().parents[1] / "data" / "raw" / "loughran_mcdonald_master_dict.csv"

if __name__ == "__main__":
    if TARGET.exists():
        import csv
        with open(TARGET, newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            n = sum(1 for _ in reader)
        print(f"OK: {TARGET} exists with {n} rows.")
    else:
        print(
            f"NOT FOUND: {TARGET}\n"
            "Download the Loughran-McDonald Master Dictionary CSV from\n"
            "https://sraf.nd.edu/loughranmcdonald-master-dictionary/ and save it there."
        )
