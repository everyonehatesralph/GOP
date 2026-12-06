"""Step 7 - split the comments into labeling sheets, one per member.

The ML model (step 8) needs correct answers to learn from and to be graded
against. Those answers have to come from people, not from VADER: if you
train on VADER's labels, the "accuracy" only measures how well the model
copies VADER.

Each sheet has columns: id, text, label. Fill `label` with ONE of:
    pos    the comment is positive (praise, hope, thanks, support)
    neg    the comment is negative (anger, disgust, blame, sarcasm, complaint)
    neu    neutral (a question, a plain fact, no clear feeling)
    skip   spam, off-topic, or not about garbage at all

Label the meaning, not the words: sarcasm like "Wow galing, ang linis talaga 🙄"
is neg. Do not look at the lexicon scores while labeling.

Open the sheet in Excel or Google Sheets. When saving from Excel choose
"CSV UTF-8 (Comma delimited)" so emoji survive. Keep the file name.

Running this again only creates sheets for comments that are not in any
existing sheet (e.g. after you collected more), so it never overwrites labels.

Usage:
    python scripts/07_make_label_sheets.py --members M1 M2 M3 M4
"""
from __future__ import annotations

import argparse
import sys

import pandas as pd

from common import LABEL_DIR, RAW_CSV, ensure_dirs, read_csv, write_csv


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--members", nargs="+", default=["M1", "M2", "M3", "M4"], help="member tags (default M1 M2 M3 M4)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    ensure_dirs()
    if not RAW_CSV.exists():
        sys.exit("outputs/raw_comments.csv not found. Run 03_build_raw.py first.")
    raw = read_csv(RAW_CSV)[["id", "text"]]

    already = set()
    for path in LABEL_DIR.glob("*.csv"):
        already |= set(read_csv(path)["id"])
    todo = raw[~raw["id"].isin(already)].sample(frac=1, random_state=args.seed).reset_index(drop=True)
    if todo.empty:
        print(f"Every comment already has a sheet in {LABEL_DIR}. Nothing to do.")
        return

    for i, member in enumerate(args.members):
        part = todo.iloc[i::len(args.members)].copy()
        part["label"] = ""
        path = LABEL_DIR / f"label_{member}.csv"
        n = 2
        while path.exists():
            path = LABEL_DIR / f"label_{member}_{n}.csv"
            n += 1
        write_csv(part[["id", "text", "label"]], path)
        print(f"  {len(part):>4} comments -> {path.name}")
    print(f"\nFill the 'label' column with pos / neg / neu / skip, then run 08_ml.py.")


if __name__ == "__main__":
    main()
