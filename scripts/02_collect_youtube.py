"""Step 2 - collect public comments from the videos listed in videos.csv.

videos.csv has two columns: url,member  (member = M1..M4, who picked the video).
Lines starting with # are ignored.

Only the comment text, timestamp and like count are kept. The API also sends
the commenter's name, channel and photo; those fields are dropped here and
never written to disk. @mentions, links, emails and PH phone numbers inside
the text are replaced or removed (see common.scrub_personal_info).

Usage:
    python scripts/02_collect_youtube.py
    python scripts/02_collect_youtube.py --max-per-video 300 --order time

Quota: 1 unit per 100 comments, so 1,000+ comments costs about 10-20 units.
"""
from __future__ import annotations

import argparse
import csv
import re
import sys

import pandas as pd

from common import (VIDEOS_CSV, YT_COMMENTS_CSV, YouTubeError, ensure_dirs, scrub_personal_info,
                    write_csv, youtube_api_key, youtube_get)

VIDEO_ID_RE = re.compile(r"(?:v=|youtu\.be/|/shorts/|/embed/|/live/)([\w-]{11})")


def video_id_from(url: str) -> str | None:
    url = url.strip()
    if re.fullmatch(r"[\w-]{11}", url):
        return url
    m = VIDEO_ID_RE.search(url)
    return m.group(1) if m else None


def read_videos() -> list[tuple[str, str]]:
    if not VIDEOS_CSV.exists():
        sys.exit(f"{VIDEOS_CSV} not found. Create it with a header line: url,member")
    lines = [ln for ln in VIDEOS_CSV.read_text(encoding="utf-8-sig").splitlines()
             if ln.strip() and not ln.lstrip().startswith("#")]
    out, seen = [], set()
    for row in csv.DictReader(lines):
        vid = video_id_from(row.get("url") or "")
        if not vid:
            if (row.get("url") or "").strip():
                print(f"  skipped (not a YouTube video link): {row.get('url')}")
            continue
        if vid not in seen:
            seen.add(vid)
            out.append((vid, (row.get("member") or "").strip()))
    return out


def fetch_comments(vid: str, key: str, limit: int, order: str, include_replies: bool) -> list[dict]:
    rows, token = [], None
    while len(rows) < limit:
        params = {"part": "snippet,replies" if include_replies else "snippet", "videoId": vid,
                  "maxResults": 100, "order": order, "textFormat": "plainText", "key": key}
        if token:
            params["pageToken"] = token
        data = youtube_get("commentThreads", params)
        for thread in data.get("items", []):
            snippets = [thread["snippet"]["topLevelComment"]["snippet"]]
            if include_replies:
                snippets += [r["snippet"] for r in thread.get("replies", {}).get("comments", [])]
            for s in snippets:
                # Deliberately NOT stored: authorDisplayName, authorChannelUrl,
                # authorProfileImageUrl, authorChannelId.
                rows.append({
                    "platform": "YouTube",
                    "source_url": f"https://www.youtube.com/watch?v={vid}",
                    "timestamp": s.get("publishedAt", ""),
                    "reactions": s.get("likeCount", 0),
                    "text": scrub_personal_info(s.get("textDisplay", "")),
                })
        token = data.get("nextPageToken")
        if not token:
            break
    return rows[:limit]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--max-per-video", type=int, default=400, help="cap per video so one video can't dominate (default 400)")
    parser.add_argument("--order", choices=["relevance", "time"], default="relevance",
                        help="relevance = top comments first (default); time = newest first")
    parser.add_argument("--include-replies", action="store_true", help="also keep up to 5 replies per thread")
    args = parser.parse_args()

    key = youtube_api_key()
    ensure_dirs()
    videos = read_videos()
    if not videos:
        sys.exit("videos.csv has no video links yet. Add lines like:\n"
                 "https://www.youtube.com/watch?v=VIDEO_ID,M1")

    all_rows = []
    for vid, member in videos:
        try:
            rows = fetch_comments(vid, key, args.max_per_video, args.order, args.include_replies)
        except YouTubeError as e:
            hint = e.fatal_hint()
            if hint:
                print(f"\nStopped: {hint}")
                break  # keep what we already have
            if e.reason == "commentsDisabled":
                print(f"  {vid}: comments are turned off, skipped")
            elif e.reason == "videoNotFound" or e.status == 404:
                print(f"  {vid}: video not found or private, skipped")
            else:
                print(f"  {vid}: error {e}, skipped")
            continue
        for r in rows:
            r["collected_by"] = member
        all_rows.extend(rows)
        print(f"  {vid} [{member or 'no member'}]: {len(rows)} comments")

    if not all_rows:
        sys.exit("No comments collected.")
    df = pd.DataFrame(all_rows)
    write_csv(df, YT_COMMENTS_CSV)
    print(f"\n{len(df)} comments from {df['source_url'].nunique()} videos -> {YT_COMMENTS_CSV}")
    print("Next: python scripts/03_build_raw.py")


if __name__ == "__main__":
    main()
