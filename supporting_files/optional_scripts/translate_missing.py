"""OPTIONAL - not needed for the required outputs.
Our team already translated the comments by hand (translations.csv), so we
only run this if new comments are added and nobody has translated them yet.

It translates comments to English so the lexicons can read them.

Why: VADER, TextBlob and AFINN only know English words. A comment like
"Grabe ang baho, walang disiplina" scores as neutral even though it is
clearly negative. task3_lexicon.py scores BOTH the original and the English version.

The translations are kept in supporting_files/data/translations.csv with
two columns: text (the original comment) and text_en (the English version).

This script only translates comments that are NOT in that file yet. It uses
Google Translate's free web address, which detects Tagalog, Cebuano/Bisaya
and English by itself. Google sometimes blocks this address for a while
(error 429). Progress is saved after every batch, so just run it again later.

How to run:
    python supporting_files/optional_scripts/translate_missing.py
"""
import re
import sys
import time
from pathlib import Path

import pandas as pd
import requests

# The shared helpers (common.py) live with the main scripts, so tell Python where to look.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "PH_garbage" / "scripts"))

from common import RAW_CSV, TRANSLATIONS_CSV, make_folders, read_csv, remove_placeholders, write_csv

GOOGLE_TRANSLATE_URL = "https://translate.googleapis.com/translate_a/single"
BATCH_SIZE = 10            # comments sent in one request
MAX_BATCH_CHARS = 3000     # a request must not be longer than this
DELAY_SECONDS = 1.0        # wait between requests so we do not flood Google
MAX_TRIES = 3              # how many times to try one request


class RateLimited(Exception):
    """Google answered 429 (too many requests): we are blocked for a while."""


def request_translation(text):
    """Ask Google to translate a block of text. Returns None if it keeps failing."""
    for attempt in range(MAX_TRIES):
        is_last_try = attempt == MAX_TRIES - 1
        try:
            response = requests.post(
                GOOGLE_TRANSLATE_URL,
                params={"client": "gtx", "sl": "auto", "tl": "en", "dt": "t"},   # auto-detect -> English
                data={"q": text},
                timeout=30,
            )
            if response.status_code == 200:
                # The answer is a list of pieces; join the translated pieces together.
                pieces = response.json()[0] or []
                return "".join(piece[0] for piece in pieces if piece and piece[0])
            if response.status_code == 429 and is_last_try:
                raise RateLimited()
            problem = f"HTTP {response.status_code}"
        except (requests.RequestException, ValueError, IndexError, TypeError) as error:
            problem = type(error).__name__

        if not is_last_try:
            wait_seconds = 5 * 3 ** attempt        # 5 seconds, then 15 seconds
            print(f"    retry in {wait_seconds}s ({problem})")
            time.sleep(wait_seconds)
    return None


def translate_batch(comments):
    """Translate a list of comments in one request (one comment per line)."""
    # Put each comment on a single line, without our [link] / @user placeholders.
    one_line_each = [re.sub(r"\s+", " ", remove_placeholders(comment)).strip() for comment in comments]

    answer = request_translation("\n".join(one_line_each))
    if answer is None:
        return None

    translated_lines = [line.strip() for line in answer.split("\n")]
    if len(translated_lines) == len(one_line_each):
        # If a translation came back empty, keep the original comment.
        return [translated or original for translated, original in zip(translated_lines, one_line_each)]

    # Google merged or split some lines, so redo this batch one comment at a time.
    results = []
    for original in one_line_each:
        translated = request_translation(original) if original else ""
        if translated is None:
            return None
        results.append(translated.strip() or original)
    return results


def split_into_batches(comments):
    """Group the comments into batches that are small enough for one request."""
    batch = []
    batch_chars = 0
    for comment in comments:
        batch_is_full = len(batch) >= BATCH_SIZE or batch_chars + len(comment) > MAX_BATCH_CHARS
        if batch and batch_is_full:
            yield batch
            batch = []
            batch_chars = 0
        batch.append(comment)
        batch_chars += len(comment) + 1
    if batch:
        yield batch


def save_translations(translations):
    """Save the dictionary {original comment: English version} as a CSV."""
    table = pd.DataFrame({"text": list(translations), "text_en": list(translations.values())})
    write_csv(table, TRANSLATIONS_CSV)


def main():
    make_folders()
    if not RAW_CSV.exists():
        sys.exit("PH_garbage/raw_comments.csv not found. Run task1b_build_raw_comments.py first.")
    comments = read_csv(RAW_CSV)

    # Load the translations we already have.
    translations = {}
    if TRANSLATIONS_CSV.exists():
        saved = read_csv(TRANSLATIONS_CSV)
        translations = dict(zip(saved["text"], saved["text_en"]))

    not_translated_yet = [text for text in comments["text"] if text not in translations]
    print(f"{len(comments)} comments | {len(translations)} already translated | {len(not_translated_yet)} to go")

    done_count = 0
    failures_in_a_row = 0
    for batch in split_into_batches(not_translated_yet):
        try:
            translated = translate_batch(batch)
        except RateLimited:
            print("  Google is temporarily blocking requests from this connection (HTTP 429).\n"
                  "  Progress is saved. Wait about an hour (or switch networks, e.g. phone hotspot), then re-run.")
            break

        if translated is None:
            failures_in_a_row += 1
            if failures_in_a_row >= 3:
                print("  The translator keeps refusing requests. Progress saved; wait a while and re-run.")
                break
            continue

        failures_in_a_row = 0
        translations.update(zip(batch, translated))
        save_translations(translations)
        done_count += len(batch)
        print(f"  {done_count}/{len(not_translated_yet)}")
        time.sleep(DELAY_SECONDS)

    # Only rewrite the file if we added something, so nothing saved is lost.
    if done_count > 0:
        save_translations(translations)

    covered = int(comments["text"].isin(translations).sum())
    print(f"\n{covered}/{len(comments)} comments have an English version -> {TRANSLATIONS_CSV}")
    if covered < len(comments):
        print("Re-run this script to finish the rest (it resumes).")


if __name__ == "__main__":
    main()
