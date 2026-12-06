"""Step 1 - find public YouTube videos about garbage in the Philippines.

Searches the YouTube Data API and lists candidate videos with their comment
counts, so the group can pick videos that actually have enough comments.
Nothing is collected here; you choose videos and put them in videos.csv.

Usage:
    python scripts/01_find_videos.py
    python scripts/01_find_videos.py --query "basura Cebu" --query "plastic sachet"

Quota: each search costs 100 units (free daily quota is 10,000), so the
default 10 queries use about 1,000 units.
"""
from __future__ import annotations

import argparse
import sys

import pandas as pd

from common import CANDIDATES_CSV, YouTubeError, ensure_dirs, write_csv, youtube_api_key, youtube_get

# Garbage-only angles. "-flood -baha" keeps results out of the other group's flood-control topic.
DEFAULT_QUERIES = [
    "basura Pilipinas -baha -flood",
    "garbage problem Philippines -flood",
    "waste segregation Philippines",
    "plastic pollution Philippines",
    "landfill Philippines",
    "Manila Bay garbage",
    "sachet plastic waste Philippines",
    "nagtapon ng basura",
    "basura sa kalsada",
    "basura Cagayan de Oro",
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--query", action="append", help="search phrase (repeatable). Default: built-in garbage queries")
    parser.add_argument("--max-per-query", type=int, default=25, help="videos per query, 1-50 (default 25)")
    parser.add_argument("--region", default="PH", help="region code for search (default PH)")
    args = parser.parse_args()

    key = youtube_api_key()
    ensure_dirs()
    queries = args.query or DEFAULT_QUERIES
    found: dict[str, str] = {}  # video_id -> first query that found it

    try:
        for q in queries:
            data = youtube_get("search", {
                "part": "snippet", "q": q, "type": "video", "regionCode": args.region,
                "maxResults": max(1, min(args.max_per_query, 50)), "order": "relevance", "key": key,
            })
            ids = [item["id"]["videoId"] for item in data.get("items", [])]
            for vid in ids:
                found.setdefault(vid, q)
            print(f"  {len(ids):>3} videos  <- {q}")

        rows = []
        id_list = list(found)
        for i in range(0, len(id_list), 50):
            data = youtube_get("videos", {"part": "snippet,statistics", "id": ",".join(id_list[i:i + 50]), "key": key})
            for item in data.get("items", []):
                stats, snip = item.get("statistics", {}), item["snippet"]
                rows.append({
                    "comment_count": int(stats.get("commentCount", 0)),  # missing means comments are off
                    "title": snip["title"],
                    "channel": snip["channelTitle"],
                    "published": snip["publishedAt"][:10],
                    "url": f"https://www.youtube.com/watch?v={item['id']}",
                    "found_by_query": found[item["id"]],
                })
    except YouTubeError as e:
        sys.exit(e.fatal_hint() or f"YouTube API error: {e}")

    if not rows:
        sys.exit("No videos found. Try different --query phrases.")
    df = pd.DataFrame(rows).sort_values("comment_count", ascending=False)
    write_csv(df, CANDIDATES_CSV)
    usable = df[df["comment_count"] >= 50]
    print(f"\n{len(df)} unique videos, {len(usable)} with 50+ comments "
          f"(~{usable['comment_count'].sum():,} comments on those).")
    print(f"Saved -> {CANDIDATES_CSV}")
    print("Next: open it, pick on-topic videos, and copy their URLs into videos.csv with a member tag.")


if __name__ == "__main__":
    main()
