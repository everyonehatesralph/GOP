"""Step 7 - make labeling sheets so the group can label comments by hand.

The ML model needs the correct answer (label) for each comment to learn from.
This script splits the comments into one sheet per member:

    supporting_files/data/labeling/label_M1.csv, label_M2.csv, ...

In each sheet, fill the "label" column with:
    pos   the comment is positive
    neg   the comment is negative
    neu   the comment is neutral
    skip  spam, or not about garbage

Label what the comment MEANS, not the words it uses. Sarcasm such as
"Wow ang linis talaga" under a photo of trash is neg. Do not look at the
lexicon scores while labeling.

Comments that already have a sheet are not given out again, so it is safe
to run this again after collecting more comments.

How to run:
    python required_by_instructions/scripts/07_make_label_sheets.py
"""
import sys

from common import LABEL_DIR, RAW_CSV, make_folders, read_csv, write_csv

MEMBERS = ["M1", "M2", "M3", "M4"]
SEED = 42      # a fixed seed gives the same shuffle every time


def main():
    make_folders()
    if not RAW_CSV.exists():
        sys.exit("required_by_instructions/raw_comments.csv not found. Run 03_build_raw.py first.")
    comments = read_csv(RAW_CSV)[["id", "text"]]

    # Find the comments that are already in a sheet.
    ids_already_in_a_sheet = set()
    for path in LABEL_DIR.glob("*.csv"):
        ids_already_in_a_sheet |= set(read_csv(path)["id"])

    # Shuffle the rest, so each member gets a mix from every post.
    to_label = comments[~comments["id"].isin(ids_already_in_a_sheet)]
    to_label = to_label.sample(frac=1, random_state=SEED).reset_index(drop=True)
    if to_label.empty:
        print(f"Every comment already has a sheet in {LABEL_DIR}. Nothing to do.")
        return

    # Deal the comments out like cards: member 1 gets rows 0, 4, 8, ... and so on.
    for position, member in enumerate(MEMBERS):
        sheet = to_label.iloc[position::len(MEMBERS)].copy()
        sheet["label"] = ""

        # Do not overwrite an existing sheet: use label_M1_2.csv, label_M1_3.csv, ...
        path = LABEL_DIR / f"label_{member}.csv"
        number = 2
        while path.exists():
            path = LABEL_DIR / f"label_{member}_{number}.csv"
            number += 1

        write_csv(sheet[["id", "text", "label"]], path)
        print(f"  {len(sheet):>4} comments -> {path.name}")

    print("\nFill the 'label' column with pos / neg / neu / skip, then run 08_ml.py.")


if __name__ == "__main__":
    main()
