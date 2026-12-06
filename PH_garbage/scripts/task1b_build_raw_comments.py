"""Task 1, part B - build raw_comments.csv from the comments we collected.

Reads every CSV file in supporting_files/data/manual/ and joins them.
(Files whose name starts with "_" are skipped, for example _TEMPLATE.csv.)

What this step does to the comments:
  1. removes personal information (links, @mentions, emails, phone numbers)
  2. drops comments that have no letters and no emoji
  3. drops comments longer than MAX_CHARS, because the instructions ask for
     SHORT comments and long ones are often personal stories
  4. removes duplicate comments
  5. gives every comment an id

How to run:
    python PH_garbage/scripts/task1b_build_raw_comments.py
"""
import re
import sys

import emoji
import pandas as pd

from common import (MANUAL_DIR, RAW_CSV, make_comment_id, make_folders, read_csv,
                    remove_personal_info, remove_placeholders, write_csv)

# Comments longer than this number of characters are dropped.
MAX_CHARS = 500

# The columns of raw_comments.csv, in order.
COLUMNS = ["id", "platform", "source_url", "timestamp", "reactions", "collected_by", "text"]


def load_collected_comments():
    """Read all the CSV files in the manual folder and join them into one table."""
    tables = []
    for path in sorted(MANUAL_DIR.glob("*.csv")):
        if path.name.startswith("_"):
            continue

        table = read_csv(path)
        table.columns = [name.strip().lower() for name in table.columns]

        if "text" not in table.columns:
            print(f"  skipped {path.name}: no 'text' column")
            continue

        # Add any column the file does not have, so every table looks the same.
        for column in COLUMNS:
            if column not in table.columns:
                table[column] = ""

        print(f"  {len(table):>5} rows  <- {path.relative_to(MANUAL_DIR.parent)}")
        tables.append(table[COLUMNS[1:]])        # every column except "id"

    if not tables:
        sys.exit("No input files. Run task1a_import_spreadsheet.py or add CSVs to supporting_files/data/manual/.")
    return pd.concat(tables, ignore_index=True)


def has_content(text):
    """True if the comment has at least one letter or one emoji."""
    text = remove_placeholders(text)
    has_letter = re.search(r"[^\W\d_]", text) is not None
    has_emoji = emoji.emoji_count(text) > 0
    return has_letter or has_emoji


def main():
    make_folders()
    comments = load_collected_comments()
    count_read = len(comments)

    # 1. remove personal information
    comments["text"] = comments["text"].map(remove_personal_info)

    # 2. drop comments with no letters and no emoji
    comments = comments[comments["text"].map(has_content)]
    count_empty = count_read - len(comments)

    # 3. drop comments that are too long
    is_too_long = comments["text"].str.len() > MAX_CHARS
    count_too_long = int(is_too_long.sum())
    comments = comments[~is_too_long]

    # 4. remove duplicates (same text, ignoring capital letters and extra spaces)
    comments["_key"] = comments["text"].str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
    count_before = len(comments)
    comments = comments.drop_duplicates("_key")
    count_duplicates = count_before - len(comments)

    # 5. give every comment an id
    comments["id"] = comments["text"].map(make_comment_id)
    comments["platform"] = comments["platform"].replace("", "unknown")

    comments = comments[COLUMNS].reset_index(drop=True)
    write_csv(comments, RAW_CSV)

    # Report what happened.
    print(f"\nRead {count_read} | dropped {count_empty} empty, {count_too_long} over {MAX_CHARS} chars, "
          f"{count_duplicates} duplicates | kept {len(comments)}")
    print("\nBy platform:\n" + comments["platform"].value_counts().to_string())
    by_member = comments["collected_by"].replace("", "(untagged)").value_counts()
    print("\nBy member:\n" + by_member.to_string())
    if len(comments) < 1000:
        print(f"\nWARNING: only {len(comments)} comments. Task 1 asks for 1000+. Add more comments.")
    print(f"\nSaved -> {RAW_CSV}")


if __name__ == "__main__":
    main()
