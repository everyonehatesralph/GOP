"""Step 3 - merge YouTube + manually copied comments into outputs/raw_comments.csv.

Sources:
  data/youtube/*.csv   written by 02_collect_youtube.py
  data/manual/*.csv    comments you copied by hand from public Facebook/TikTok/X
                       posts. Columns: text,timestamp,reactions,source_url,platform,collected_by
                       Only `text` is required. Files starting with "_" are ignored
                       (so _TEMPLATE.csv is skipped).

What this step does:
  * re-applies the privacy scrub (in case a hand-copied comment had a name/link)
  * drops comments that are empty, emoji-free punctuation, or longer than
    --max-chars (the brief asks for SHORT comments, and long ones are often
    personal stories, which the ethics rules say to avoid)
  * removes duplicates (same text, ignoring case/spaces)
  * gives each comment a stable id derived from its text

Usage:
    python scripts/03_build_raw.py
    python scripts/03_build_raw.py --max-chars 300
"""
from __future__ import annotations

import argparse
import re
import sys

import emoji
import pandas as pd

from common import (MANUAL_DIR, RAW_CSV, YT_DIR, comment_id, ensure_dirs, read_csv, scrub_personal_info,
                    strip_placeholders, write_csv)

COLUMNS = ["id", "platform", "source_url", "timestamp", "reactions", "collected_by", "text"]


def load_sources() -> pd.DataFrame:
    frames = []
    for folder, default_platform in ((YT_DIR, "YouTube"), (MANUAL_DIR, "")):
        for path in sorted(folder.glob("*.csv")):
            if path.name.startswith("_"):
                continue
            df = read_csv(path)
            df.columns = [c.strip().lower() for c in df.columns]
            if "text" not in df.columns:
                print(f"  skipped {path.name}: no 'text' column")
                continue
            for col in COLUMNS:
                if col not in df.columns:
                    df[col] = ""
            if default_platform:
                df["platform"] = df["platform"].replace("", default_platform)
            print(f"  {len(df):>5} rows  <- {path.relative_to(folder.parent.parent)}")
            frames.append(df[COLUMNS[1:]])
    if not frames:
        sys.exit("No input files. Run 02_collect_youtube.py and/or add CSVs to data/manual/.")
    return pd.concat(frames, ignore_index=True)


def has_content(text: str) -> bool:
    """True if there is at least one letter or emoji once placeholders are removed."""
    t = strip_placeholders(text)
    return bool(re.search(r"[^\W\d_]", t)) or emoji.emoji_count(t) > 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--max-chars", type=int, default=500, help="drop comments longer than this (default 500)")
    args = parser.parse_args()

    ensure_dirs()
    df = load_sources()
    n_in = len(df)

    df["text"] = df["text"].map(scrub_personal_info)
    df = df[df["text"].map(has_content)]
    n_empty = n_in - len(df)

    too_long = df["text"].str.len() > args.max_chars
    df = df[~too_long]

    df["_key"] = df["text"].str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
    before = len(df)
    df = df.drop_duplicates("_key")
    n_dup = before - len(df)

    df["id"] = df["text"].map(comment_id)
    df["platform"] = df["platform"].replace("", "unknown")
    df = df[COLUMNS].reset_index(drop=True)
    write_csv(df, RAW_CSV)

    print(f"\nRead {n_in} | dropped {n_empty} empty, {int(too_long.sum())} over {args.max_chars} chars, "
          f"{n_dup} duplicates | kept {len(df)}")
    print("\nBy platform:\n" + df["platform"].value_counts().to_string())
    by_member = df["collected_by"].replace("", "(untagged)").value_counts()
    print("\nBy member:\n" + by_member.to_string())
    if len(df) < 1000:
        print(f"\nWARNING: only {len(df)} comments. Task 1 asks for 1000+. Add more videos or manual comments.")
    print(f"\nSaved -> {RAW_CSV}")


if __name__ == "__main__":
    main()
