"""Shared settings and helper functions used by every step.

All the folder paths are written here once, so the numbered scripts do not
have to repeat them. If a folder is renamed, this is the only file to change.
"""
import hashlib
import re
import sys
from pathlib import Path

import pandas as pd

# Windows terminals can crash when a comment with emoji is printed.
# This tells Python to replace characters the terminal cannot show.
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    sys.stderr.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
except Exception:
    pass


# ---------------------------------------------------------------------------
# Folders
# ---------------------------------------------------------------------------
# This file is in  <project>/required_by_instructions/scripts/
# so the project folder is three levels up from this file.
PROJECT_DIR = Path(__file__).resolve().parent.parent.parent

REQUIRED_DIR = PROJECT_DIR / "required_by_instructions"   # files the instructions ask for
SUPPORT_DIR = PROJECT_DIR / "supporting_files"            # everything else we need
DATA_DIR = SUPPORT_DIR / "data"
MANUAL_DIR = DATA_DIR / "manual"                          # the comments we collected
LABEL_DIR = DATA_DIR / "labeling"                         # sentiment labels for the ML step
VERIFY_DIR = DATA_DIR / "verification"                    # the labels we double-check by hand
EXTRAS_DIR = SUPPORT_DIR / "extras"                       # extra charts for the slides

# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------
TRANSLATIONS_CSV = DATA_DIR / "translations.csv"

RAW_CSV = REQUIRED_DIR / "raw_comments.csv"               # Task 1
CLEAN_CSV = REQUIRED_DIR / "cleaned_comments.csv"         # Task 2
LEXICON_CSV = REQUIRED_DIR / "lexicon_results.csv"        # Task 3
ML_RESULTS_TXT = REQUIRED_DIR / "ml_results.txt"          # Task 4
CONFUSION_PNG = REQUIRED_DIR / "confusion_matrix.png"     # Task 4

# The three sentiment classes, always in this order.
LABELS = ["negative", "neutral", "positive"]


def make_folders():
    """Create the project folders if they do not exist yet."""
    for folder in (DATA_DIR, MANUAL_DIR, LABEL_DIR, REQUIRED_DIR, EXTRAS_DIR):
        folder.mkdir(parents=True, exist_ok=True)


def read_csv(path):
    """Read a CSV file as text.

    Excel sometimes saves CSV files in a different encoding, so we try the
    common ones until one works. Every column is read as text so that ids
    and labels are never changed into numbers.
    """
    for encoding in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return pd.read_csv(path, encoding=encoding, dtype=str, keep_default_na=False)
        except UnicodeDecodeError:
            continue
    raise RuntimeError(f"Could not read {path}")


def write_csv(table, path):
    """Save a table as CSV. 'utf-8-sig' makes Excel show emoji and ñ correctly."""
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False, encoding="utf-8-sig")


# ---------------------------------------------------------------------------
# Privacy: remove personal information from a comment
# ---------------------------------------------------------------------------
# The instructions say we must not store usernames, links or personal details.
# Each pattern below finds one kind of personal information.
EMAIL_PATTERN = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
URL_PATTERN = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
MENTION_PATTERN = re.compile(r"(?<![\w@])@[\w.\-]+")
PH_PHONE_PATTERN = re.compile(r"(?:\+?63|0)\s?9\d{2}[\s-]?\d{3}[\s-]?\d{4}")

# What we write in place of a link or a mention.
LINK_TOKEN = "[link]"
USER_TOKEN = "@user"


def remove_personal_info(text):
    """Replace links and @mentions with placeholders; delete emails and phone numbers."""
    text = str(text)
    text = EMAIL_PATTERN.sub(" ", text)
    text = URL_PATTERN.sub(f" {LINK_TOKEN} ", text)
    text = MENTION_PATTERN.sub(f" {USER_TOKEN} ", text)
    text = PH_PHONE_PATTERN.sub(" ", text)
    text = re.sub(r"\s+", " ", text)      # many spaces -> one space
    return text.strip()


def remove_placeholders(text):
    """Take out the [link] and @user placeholders but keep everything else.

    The lexicons use capital letters, '!!!' and emoji as clues, so for them
    we only remove the placeholders and leave the rest of the comment as it is.
    """
    text = str(text).replace(LINK_TOKEN, " ").replace(USER_TOKEN, " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def make_comment_id(text):
    """Make a short id from the comment text.

    The same text always gives the same id, so the ids stay the same every
    time we rebuild the dataset. The id starts with the letter "c" so that
    Excel does not turn it into a number.
    """
    cleaned = text.strip().lower().encode("utf-8")
    return "c" + hashlib.sha1(cleaned).hexdigest()[:10]
