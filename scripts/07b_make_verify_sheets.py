"""Step 7b - blind verification sheets for AI-assisted labels.

When the main labels come from an AI annotator (labeling/ai_labels.csv), the
group checks them: each member labels a random sample WITHOUT seeing the AI's
label, using the same guide (pos / neg / neu / skip). Step 8 then reports how
often humans and the AI agree (percent agreement and Cohen's kappa), and grades
every method on these human labels. These comments are never used to train the
ML models, so that grading is fair.

Writes verification/verify_<member>.csv with columns id, text, label (blank).
Refuses to overwrite sheets that already exist.

Usage:
    python scripts/07b_make_verify_sheets.py --members M1 M2 M3 M4 --per-member 50
"""
from __future__ import annotations

import argparse
import sys

from common import RAW_CSV, VERIFY_DIR, read_csv, write_csv


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--members", nargs="+", default=["M1", "M2", "M3", "M4"])
    parser.add_argument("--per-member", type=int, default=50)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    VERIFY_DIR.mkdir(parents=True, exist_ok=True)
    if any(VERIFY_DIR.glob("*.csv")):
        sys.exit(f"Verification sheets already exist in {VERIFY_DIR}. Delete them first to redraw the sample.")
    raw = read_csv(RAW_CSV)[["id", "text"]]
    sample = raw.sample(n=args.per_member * len(args.members), random_state=args.seed).reset_index(drop=True)
    for i, member in enumerate(args.members):
        part = sample.iloc[i * args.per_member:(i + 1) * args.per_member].copy()
        part["label"] = ""
        path = VERIFY_DIR / f"verify_{member}.csv"
        write_csv(part[["id", "text", "label"]], path)
        print(f"  {len(part)} comments -> {path.name}")
    print("\nLabel these blind (don't look at ai_labels.csv), then re-run 08_ml.py.")


if __name__ == "__main__":
    main()
