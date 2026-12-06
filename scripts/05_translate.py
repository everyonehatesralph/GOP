"""Step 5 - translate comments to English so the lexicons can read them.

Why: VADER, TextBlob and AFINN only know English words. A Taglish/Bisaya
comment like "Grabe ang baho, walang disiplina" scores as neutral even
though it is clearly negative. Step 6 scores BOTH the original and the
English version, so you can show this gap in the presentation.

Uses Google Translate's free public web endpoint (the one browser
extensions use), which auto-detects Tagalog, Cebuano/Bisaya and English
line by line. Comments are sent in batches of 10 (one per line), so 1,000
comments take about 100 requests. If a batch comes back with the wrong
number of lines, that batch is redone one comment at a time.

The endpoint is unofficial and can briefly refuse requests. Progress is
saved after every batch, and re-running resumes where it stopped.

Usage:
    python scripts/05_translate.py
    python scripts/05_translate.py --limit 50     # quick test on 50 comments
"""
from __future__ import annotations

import argparse
import re
import sys
import time

import pandas as pd
import requests

from common import RAW_CSV, TRANSLATIONS_CSV, ensure_dirs, read_csv, strip_placeholders, write_csv

ENDPOINT = "https://translate.googleapis.com/translate_a/single"
MAX_BATCH_CHARS = 3000


class RateLimited(Exception):
    """Google answered 429 'too many requests' repeatedly: a temporary block on this connection."""


def request_translation(text: str, retries: int = 3) -> str | None:
    """Translate a block of text (may contain newlines). None after repeated non-429 failures."""
    for attempt in range(retries):
        try:
            r = requests.post(ENDPOINT, params={"client": "gtx", "sl": "auto", "tl": "en", "dt": "t"},
                              data={"q": text}, timeout=30)
            if r.status_code == 200:
                return "".join(seg[0] for seg in (r.json()[0] or []) if seg and seg[0])
            if r.status_code == 429 and attempt == retries - 1:
                raise RateLimited()
            reason = f"HTTP {r.status_code}"
        except (requests.RequestException, ValueError, IndexError, TypeError) as e:
            reason = type(e).__name__
        wait = 5 * 3 ** attempt  # 5, 15 s
        if attempt < retries - 1:
            print(f"    retry in {wait}s ({reason})")
            time.sleep(wait)
    return None


def translate_batch(texts: list[str]) -> list[str] | None:
    flat = [re.sub(r"\s+", " ", strip_placeholders(t)).strip() for t in texts]
    result = request_translation("\n".join(flat))
    if result is None:
        return None
    parts = [p.strip() for p in result.split("\n")]
    if len(parts) == len(flat):
        return [p or f for p, f in zip(parts, flat)]
    # Lines got merged or split: redo this batch one comment at a time.
    singles = []
    for f in flat:
        one = request_translation(f) if f else ""
        if one is None:
            return None
        singles.append(one.strip() or f)
    return singles


def batches(texts: list[str], size: int):
    batch, chars = [], 0
    for t in texts:
        if batch and (len(batch) >= size or chars + len(t) > MAX_BATCH_CHARS):
            yield batch
            batch, chars = [], 0
        batch.append(t)
        chars += len(t) + 1
    if batch:
        yield batch


def save(cache: dict[str, str]) -> None:
    write_csv(pd.DataFrame({"text": list(cache), "text_en": list(cache.values())}), TRANSLATIONS_CSV)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--limit", type=int, help="only translate this many new comments (for testing)")
    parser.add_argument("--batch-size", type=int, default=10, help="comments per request (default 10)")
    parser.add_argument("--delay", type=float, default=1.0, help="seconds between requests (default 1.0)")
    args = parser.parse_args()

    ensure_dirs()
    if not RAW_CSV.exists():
        sys.exit("outputs/raw_comments.csv not found. Run 03_build_raw.py first.")
    raw = read_csv(RAW_CSV)

    # Cache is keyed by text (not id) so it survives re-running step 3.
    cache: dict[str, str] = {}
    if TRANSLATIONS_CSV.exists():
        done = read_csv(TRANSLATIONS_CSV)
        cache = dict(zip(done["text"], done["text_en"]))
    todo = [t for t in raw["text"] if t not in cache]
    if args.limit:
        todo = todo[:args.limit]
    print(f"{len(raw)} comments | {len(cache)} already translated | {len(todo)} to go")

    done_n, failures = 0, 0
    for batch in batches(todo, max(1, args.batch_size)):
        try:
            out = translate_batch(batch)
        except RateLimited:
            print("  Google is temporarily blocking requests from this connection (HTTP 429).\n"
                  "  Progress is saved. Wait about an hour (or switch networks, e.g. phone hotspot), then re-run.")
            break
        if out is None:
            failures += 1
            if failures >= 3:
                print("  The translator keeps refusing requests. Progress saved; wait a while and re-run.")
                break
            continue
        failures = 0
        cache.update(zip(batch, out))
        save(cache)
        done_n += len(batch)
        print(f"  {done_n}/{len(todo)}")
        time.sleep(args.delay)

    save(cache)
    covered = int(raw["text"].isin(cache).sum())
    print(f"\n{covered}/{len(raw)} comments have an English version -> {TRANSLATIONS_CSV}")
    if covered < len(raw):
        print("Re-run this script to finish the rest (it resumes).")


if __name__ == "__main__":
    main()
