"""OPTIONAL - not needed for the required outputs.
Run it if the group wants to double-check the AI-assisted labels by hand.

It makes verification sheets to double-check AI-assisted labels.

If the main labels were made with AI help (supporting_files/data/labeling/ai_labels.csv),
we need to check them ourselves. Each member labels a random sample of
comments WITHOUT looking at the AI's labels. task4_ml.py then compares our labels
with the AI's and reports how often they agree.

These comments are also kept out of the ML training, so task4_ml.py can test
every method on labels that a person made.

Writes supporting_files/data/verification/verify_M1.csv, verify_M2.csv, ...
with the columns id, text, label (label is blank for us to fill).

How to run:
    python supporting_files/optional_scripts/make_verify_sheets.py
"""
import sys
from pathlib import Path

# The shared helpers (common.py) live with the main scripts, so tell Python where to look.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "PH_garbage" / "scripts"))

from common import RAW_CSV, VERIFY_DIR, read_csv, write_csv

MEMBERS = ["M1", "M2", "M3", "M4"]
COMMENTS_PER_MEMBER = 50
SEED = 2026    # a fixed seed gives the same random sample every time


def main():
    VERIFY_DIR.mkdir(parents=True, exist_ok=True)
    if any(VERIFY_DIR.glob("*.csv")):
        sys.exit(f"Verification sheets already exist in {VERIFY_DIR}. Delete them first to redraw the sample.")

    comments = read_csv(RAW_CSV)[["id", "text"]]

    # Pick the random sample for the whole group, then cut it into equal parts.
    sample_size = COMMENTS_PER_MEMBER * len(MEMBERS)
    sample = comments.sample(n=sample_size, random_state=SEED).reset_index(drop=True)

    for position, member in enumerate(MEMBERS):
        start = position * COMMENTS_PER_MEMBER
        end = start + COMMENTS_PER_MEMBER
        sheet = sample.iloc[start:end].copy()
        sheet["label"] = ""

        path = VERIFY_DIR / f"verify_{member}.csv"
        write_csv(sheet[["id", "text", "label"]], path)
        print(f"  {len(sheet)} comments -> {path.name}")

    print("\nLabel these blind (don't look at ai_labels.csv), then re-run task4_ml.py.")


if __name__ == "__main__":
    main()
