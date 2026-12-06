"""Task 1, part A - copy the comments from our group spreadsheet into the project.

Our spreadsheet has three columns:
    Article link | Page Name | Comment text

A row with a link starts a new post. The rows under it (with the link cell
empty) are the comments on that post.

We only keep the comment text and the link of the public post. We do NOT
keep the page name or any commenter name.

How to run:
    python PH_garbage/scripts/task1a_import_spreadsheet.py "path/to/Affective Computing.xlsx"

Then run task1b_build_raw_comments.py.
"""
import sys

import openpyxl
import pandas as pd

from common import MANUAL_DIR, make_folders, write_csv


def get_platform(link):
    """Work out the platform name from the post link."""
    link = link.lower()
    if "youtu" in link:
        return "YouTube"
    if "facebook.com" in link or "fb.watch" in link:
        return "Facebook"
    if "tiktok" in link:
        return "TikTok"
    if "twitter.com" in link or "x.com" in link:
        return "X"
    return ""


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    spreadsheet_path = sys.argv[1]

    make_folders()
    workbook = openpyxl.load_workbook(spreadsheet_path, read_only=True, data_only=True)
    sheet = workbook.worksheets[0]

    comments = []
    current_link = ""
    for row_number, row in enumerate(sheet.iter_rows(values_only=True)):
        if row_number == 0:
            continue                       # skip the header row
        row = list(row) + [None, None, None]   # make sure the row has 3 cells

        link_cell = row[0]
        comment_cell = row[2]

        # A filled link cell means a new post starts here.
        if link_cell and str(link_cell).strip():
            current_link = str(link_cell).strip()

        if comment_cell is None:
            continue
        text = str(comment_cell).strip()
        if text == "":
            continue

        comments.append({
            "text": text,
            "timestamp": "",
            "reactions": "",
            "source_url": current_link,
            "platform": get_platform(current_link),
            "collected_by": "",
        })

    table = pd.DataFrame(comments)
    output_path = MANUAL_DIR / "spreadsheet_comments.csv"
    write_csv(table, output_path)

    print(f"{len(table)} comments from {table['source_url'].nunique()} posts -> {output_path}")
    print(table["platform"].value_counts().to_string())


if __name__ == "__main__":
    main()
