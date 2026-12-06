"""Shared paths and text helpers for the garbage sentiment pipeline.

Every numbered script imports from here, so folder locations and the
privacy scrub live in one place.
"""
from __future__ import annotations

import hashlib
import os
import re
import sys
from pathlib import Path

import pandas as pd

# Windows consoles default to cp1252 and crash on emoji; never let a print kill a run.
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)  # show progress live
    sys.stderr.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
except Exception:
    pass

# GARBAGE_ROOT lets a test run point the whole pipeline at a scratch folder.
ROOT = Path(os.environ.get("GARBAGE_ROOT", Path(__file__).resolve().parent.parent))
DATA = ROOT / "data"
YT_DIR = DATA / "youtube"
MANUAL_DIR = DATA / "manual"
LABEL_DIR = ROOT / "labeling"
VERIFY_DIR = ROOT / "verification"
OUT = ROOT / "outputs"

VIDEOS_CSV = ROOT / "videos.csv"
CANDIDATES_CSV = DATA / "candidate_videos.csv"
YT_COMMENTS_CSV = YT_DIR / "youtube_comments.csv"
TRANSLATIONS_CSV = DATA / "translations.csv"

RAW_CSV = OUT / "raw_comments.csv"
CLEAN_CSV = OUT / "cleaned_comments.csv"
LEXICON_CSV = OUT / "lexicon_results.csv"
ML_RESULTS_TXT = OUT / "ml_results.txt"
CONFUSION_PNG = OUT / "confusion_matrix.png"

LABELS = ["negative", "neutral", "positive"]


def ensure_dirs() -> None:
    for d in (DATA, YT_DIR, MANUAL_DIR, LABEL_DIR, OUT):
        d.mkdir(parents=True, exist_ok=True)


def load_env() -> None:
    """Read KEY=VALUE lines from ROOT/.env without needing python-dotenv."""
    env_file = ROOT / ".env"
    if not env_file.exists():
        return
    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def read_csv(path: Path) -> pd.DataFrame:
    """Read a CSV that may have been re-saved by Excel in a non-UTF-8 encoding."""
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return pd.read_csv(path, encoding=enc, dtype=str, keep_default_na=False)
        except UnicodeDecodeError:
            continue
    raise RuntimeError(f"Could not decode {path}")


def write_csv(df: pd.DataFrame, path: Path) -> None:
    # utf-8-sig so Excel shows emoji and ñ correctly when the file is double-clicked.
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")


# ---------------------------------------------------------------------------
# Privacy scrub: applied to every comment before it is ever written to disk.
# The brief forbids usernames, links to personal accounts and personal info.
# ---------------------------------------------------------------------------
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
MENTION_RE = re.compile(r"(?<![\w@])@[\w.\-]+")
PH_PHONE_RE = re.compile(r"(?:\+?63|0)\s?9\d{2}[\s-]?\d{3}[\s-]?\d{4}")

LINK_TOKEN = "[link]"
USER_TOKEN = "@user"


def scrub_personal_info(text: str) -> str:
    text = str(text)
    text = EMAIL_RE.sub(" ", text)
    text = URL_RE.sub(f" {LINK_TOKEN} ", text)
    text = MENTION_RE.sub(f" {USER_TOKEN} ", text)
    text = PH_PHONE_RE.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


def strip_placeholders(text: str) -> str:
    """Remove the [link] / @user placeholders but keep case, punctuation and emoji.

    Lexicons (VADER especially) use capitals, '!!!' and emoji as signals, so
    they get this light version, not the fully cleaned tokens.
    """
    text = str(text).replace(LINK_TOKEN, " ").replace(USER_TOKEN, " ")
    return re.sub(r"\s+", " ", text).strip()


# ---------------------------------------------------------------------------
# YouTube Data API v3 (official API: no scraping, so it fits the brief's rules)
# ---------------------------------------------------------------------------
YOUTUBE_API = "https://www.googleapis.com/youtube/v3"


class YouTubeError(Exception):
    def __init__(self, status: int, reason: str, message: str):
        super().__init__(f"{status} {reason}: {message}")
        self.status, self.reason, self.message = status, reason, message

    def fatal_hint(self) -> str | None:
        """A plain-language fix for errors that should stop the whole run, else None."""
        if "API key not valid" in self.message or self.reason == "keyInvalid":
            return "Your YOUTUBE_API_KEY was rejected. Check the key pasted in .env."
        if self.reason in ("accessNotConfigured", "SERVICE_DISABLED") or "has not been used" in self.message:
            return ("YouTube Data API v3 is not enabled for your key's Google Cloud project. "
                    "Enable it in the Cloud Console (APIs & Services > Library), wait a minute, retry.")
        if self.reason in ("quotaExceeded", "dailyLimitExceeded", "rateLimitExceeded"):
            return "Daily YouTube quota used up. It resets at midnight Pacific time (about 3-4 pm PH time)."
        return None


def youtube_api_key() -> str:
    load_env()
    key = os.environ.get("YOUTUBE_API_KEY", "").strip()
    if not key or key == "paste-your-key-here":
        sys.exit("No API key. Copy .env.example to .env and paste your YouTube Data API key into it.")
    return key


def youtube_get(endpoint: str, params: dict) -> dict:
    import requests  # local import: only the collection scripts need it

    resp = requests.get(f"{YOUTUBE_API}/{endpoint}", params=params, timeout=30)
    if resp.status_code == 200:
        return resp.json()
    try:
        err = resp.json()["error"]
        reason = (err.get("errors") or [{}])[0].get("reason", "") or err.get("status", "")
        message = err.get("message", "")
    except Exception:
        reason, message = "", resp.text[:300]
    raise YouTubeError(resp.status_code, reason, message)


def comment_id(text: str) -> str:
    """Stable id derived from the text, so re-running the merge keeps ids (and labels) aligned.

    The leading "c" stops Excel / Google Sheets from turning ids like "0570342570"
    or "5376492e61" into numbers, which would silently detach labels from comments.
    """
    return "c" + hashlib.sha1(text.strip().lower().encode("utf-8")).hexdigest()[:10]
