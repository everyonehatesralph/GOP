"""Step 6 (Task 3) - lexicon-based sentiment with VADER, TextBlob and AFINN.

A lexicon is a dictionary of words with a sentiment score. All three
lexicons only know ENGLISH words, so we score every comment twice:

  ..._orig  the comment as it was written (Tagalog / Bisaya / English)
  ..._en    the English translation from supporting_files/data/translations.csv

Comparing the two shows how much sentiment the lexicons miss in Filipino text.

How each lexicon gives a label:
  VADER     compound score: >= 0.05 positive, <= -0.05 negative, else neutral
  TextBlob  polarity:       > 0 positive, < 0 negative, 0 neutral
  AFINN     total score:    > 0 positive, < 0 negative, 0 neutral
  Majority  the label at least two of the three agree on (else neutral)

Files it makes:
  required_by_instructions/lexicon_results.csv
  required_by_instructions/chart_lexicon_distribution.png
  required_by_instructions/chart_vader_compound.png
  supporting_files/extras/lexicon_summary.txt   (numbers and examples for the slides)

How to run:
    python required_by_instructions/scripts/06_lexicon.py
"""
import sys
from collections import Counter

import matplotlib.pyplot as plt
import pandas as pd
from afinn import Afinn
from matplotlib.colors import to_rgba
from textblob import TextBlob
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

import charts
from common import (EXTRAS_DIR, LABELS, LEXICON_CSV, RAW_CSV, REQUIRED_DIR, TRANSLATIONS_CSV,
                    make_folders, read_csv, remove_placeholders, write_csv)

VADER = SentimentIntensityAnalyzer()
AFINN = Afinn(language="en", emoticons=True)

# Short names used in the column names, and the names we show in charts.
METHODS = ["vader", "textblob", "afinn", "majority"]
METHOD_NAMES = {"vader": "VADER", "textblob": "TextBlob", "afinn": "AFINN", "majority": "Majority vote"}

# The two versions of each comment that we score.
VERSION_NAMES = {"orig": "original text", "en": "English translation"}


# ---------------------------------------------------------------------------
# Turning scores into labels
# ---------------------------------------------------------------------------

def label_from_sign(score):
    """Positive number -> positive, negative number -> negative, zero -> neutral."""
    if score > 0:
        return "positive"
    if score < 0:
        return "negative"
    return "neutral"


def label_from_vader(compound):
    """VADER's standard cut-offs: scores between -0.05 and 0.05 count as neutral."""
    if compound >= 0.05:
        return "positive"
    if compound <= -0.05:
        return "negative"
    return "neutral"


def majority_label(three_labels):
    """The label that at least two lexicons agree on. If all three differ, neutral."""
    most_common_label, votes = Counter(three_labels).most_common(1)[0]
    if votes >= 2:
        return most_common_label
    return "neutral"


def score_comment(text):
    """Score one comment with all three lexicons."""
    text = remove_placeholders(text)

    vader_compound = VADER.polarity_scores(text)["compound"]
    textblob_result = TextBlob(text).sentiment
    afinn_score = AFINN.score(text)

    result = {
        "vader_compound": round(vader_compound, 4),
        "vader_label": label_from_vader(vader_compound),
        "textblob_polarity": round(textblob_result.polarity, 4),
        "textblob_subjectivity": round(textblob_result.subjectivity, 4),
        "textblob_label": label_from_sign(textblob_result.polarity),
        "afinn_score": afinn_score,
        "afinn_label": label_from_sign(afinn_score),
    }
    result["majority_label"] = majority_label(
        [result["vader_label"], result["textblob_label"], result["afinn_label"]])
    return result


def label_percentages(results, version):
    """For each method, the % of comments that are negative / neutral / positive."""
    rows = {}
    for method in METHODS:
        column = f"{method}_label_{version}"
        shares = results[column].value_counts(normalize=True)
        rows[method] = shares.reindex(LABELS, fill_value=0) * 100
    return pd.DataFrame(rows).T


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------

def plot_distribution(percentages, comment_count):
    """Stacked bar chart: one bar per lexicon (and per version) split into the 3 labels."""
    versions = list(percentages)          # ["orig"] or ["orig", "en"]
    bars = [(method, version) for method in METHODS for version in versions]

    fig, ax = plt.subplots(figsize=(10, 0.55 * len(bars) + 1.6))
    y_positions = list(range(len(bars)))[::-1]     # first bar at the top

    for (method, version), y in zip(bars, y_positions):
        left = 0.0
        for label in LABELS:
            width = percentages[version].loc[method, label]
            color = charts.SENTIMENT_COLORS[label]
            is_first_bar = (method, version) == bars[0]
            ax.barh(y, width, left=left, height=0.62, color=color,
                    edgecolor=charts.BACKGROUND, linewidth=2,
                    label=label if is_first_bar else None)
            if width >= 7:        # only write the number if the segment is wide enough
                ax.text(left + width / 2, y, f"{width:.0f}%", ha="center", va="center", fontsize=10,
                        color=charts.text_color_on(to_rgba(color)))
            left += width

    bar_names = []
    for method, version in bars:
        if len(versions) > 1:
            bar_names.append(f"{METHOD_NAMES[method]} · {VERSION_NAMES[version]}")
        else:
            bar_names.append(METHOD_NAMES[method])

    ax.set_yticks(y_positions)
    ax.set_yticklabels(bar_names)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)

    title = "Sentiment distribution by lexicon"
    if len(versions) > 1:
        title += ": original vs. English-translated comments"
    ax.set_title(title, pad=28)
    ax.legend(ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=10, handlelength=1, borderaxespad=0.3)
    fig.text(0.0, -0.02,
             f"n = {comment_count} comments. Lexicons only know English words, "
             "so untranslated Filipino text falls to neutral.",
             fontsize=9, color=charts.TEXT_LIGHT, ha="left")
    fig.savefig(REQUIRED_DIR / "chart_lexicon_distribution.png")
    plt.close(fig)


def plot_vader_scores(results, versions):
    """Histogram of VADER compound scores, one panel per version."""
    panel_titles = {"orig": "Original text", "en": "English translation"}
    fig, axes = plt.subplots(1, len(versions), figsize=(5.2 * len(versions), 3.6), sharey=True, squeeze=False)
    bins = [i / 10 for i in range(-10, 11)]        # -1.0, -0.9, ... 1.0

    for ax, version, color in zip(axes[0], versions, charts.SERIES_COLORS):
        scores = results[f"vader_compound_{version}"].astype(float)
        ax.hist(scores, bins=bins, color=color, edgecolor=charts.BACKGROUND, linewidth=2)
        for cutoff in (-0.05, 0.05):               # dashed lines at the neutral cut-offs
            ax.axvline(cutoff, color=charts.TEXT_LIGHT, linewidth=1, linestyle=(0, (3, 3)))
        ax.set_title(panel_titles[version], fontsize=12)
        ax.set_xlabel("VADER compound score  (-1 negative ... +1 positive)")
        ax.yaxis.grid(True, color=charts.GRID, linewidth=0.8)
        ax.set_axisbelow(True)

    axes[0][0].set_ylabel("comments")
    fig.suptitle("VADER compound scores (dashed lines = neutral band)", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(REQUIRED_DIR / "chart_vader_compound.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Text summary for the slides
# ---------------------------------------------------------------------------

def build_summary(results, versions, percentages, translated_count):
    """Write the numbers and example comments as lines of text."""
    lines = [f"Lexicon-based sentiment summary  (n = {len(results)} comments, {translated_count} translated)", ""]

    # 1. Label percentages
    for version in versions:
        lines.append(f"Label distribution (%) on {VERSION_NAMES[version]}:")
        lines.append(percentages[version].rename(index=METHOD_NAMES).round(1).to_string())
        lines.append("")

    # 2. How often a lexicon gives the same label before and after translation
    if "en" in versions:
        for method in ("vader", "textblob", "afinn"):
            same = (results[f"{method}_label_orig"] == results[f"{method}_label_en"]).mean() * 100
            lines.append(f"{METHOD_NAMES[method]}: same label before and after translation for {same:.0f}% of comments")
        lines.append("")

    # 3. How often two lexicons agree with each other
    lines.append("Agreement between lexicons (same label, % of comments):")
    last_version = versions[-1]          # the English version when we have it
    for first, second in (("vader", "textblob"), ("vader", "afinn"), ("textblob", "afinn")):
        agree = (results[f"{first}_label_{last_version}"] == results[f"{second}_label_{last_version}"]).mean() * 100
        lines.append(f"  {METHOD_NAMES[first]} vs {METHOD_NAMES[second]}: {agree:.0f}%")
    lines.append("")

    # 4. The most negative and most positive comments according to VADER
    has_english = "en" in versions
    sorted_by_vader = results.sort_values(f"vader_compound_{last_version}")
    examples = (("Most negative (VADER)", sorted_by_vader.head(5)),
                ("Most positive (VADER)", sorted_by_vader.tail(5)[::-1]))
    for title, rows in examples:
        lines.append(title + ":")
        for _, row in rows.iterrows():
            score = float(row[f"vader_compound_{last_version}"])
            lines.append(f"  {score:+.3f}  {row['text']}")
            if has_english and row["text_en"] and row["text_en"] != row["text"]:
                lines.append(f"          EN: {row['text_en']}")
        lines.append("")

    # 5. Comments that were neutral in the original but not after translation
    if has_english:
        was_neutral = results["vader_label_orig"] == "neutral"
        not_neutral_now = results["vader_label_en"] != "neutral"
        changed = results[was_neutral & not_neutral_now].head(8)
        lines.append("Neutral on the original but not after translation (the lexicons missed the Filipino words):")
        for _, row in changed.iterrows():
            lines.append(f"  [{row['vader_label_en']}] {row['text']}")
            lines.append(f"          EN: {row['text_en']}")
    return lines


def main():
    charts.setup()
    make_folders()
    if not RAW_CSV.exists():
        sys.exit("required_by_instructions/raw_comments.csv not found. Run 03_build_raw.py first.")
    results = read_csv(RAW_CSV)[["id", "text"]]

    # Attach the English translation of each comment (matched by the comment text).
    if TRANSLATIONS_CSV.exists():
        translations = read_csv(TRANSLATIONS_CSV)[["text", "text_en"]].drop_duplicates("text")
        results = results.merge(translations, on="text", how="left")
        results["text_en"] = results["text_en"].fillna("")
    else:
        results["text_en"] = ""

    translated_count = int((results["text_en"] != "").sum())
    if translated_count > 0:
        versions = ["orig", "en"]
    else:
        versions = ["orig"]
        print("No translations found (step 5 skipped). Scoring original text only.")
    if 0 < translated_count < len(results):
        print(f"WARNING: only {translated_count}/{len(results)} comments are translated. Untranslated rows use "
              "the original text in the *_en columns. Finish step 5 for a fair comparison.")

    # Score every comment, once per version.
    for version in versions:
        if version == "orig":
            texts = results["text"]
        else:
            # Use the translation; if a comment has none, fall back to the original.
            texts = results["text_en"].where(results["text_en"] != "", results["text"])

        scores = pd.DataFrame([score_comment(text) for text in texts])
        scores.columns = [f"{name}_{version}" for name in scores.columns]
        results = pd.concat([results, scores], axis=1)

    write_csv(results, LEXICON_CSV)

    # Charts
    percentages = {version: label_percentages(results, version) for version in versions}
    plot_distribution(percentages, len(results))
    plot_vader_scores(results, versions)

    # Text summary
    summary_lines = build_summary(results, versions, percentages, translated_count)
    summary_path = EXTRAS_DIR / "lexicon_summary.txt"
    summary_path.write_text("\n".join(summary_lines), encoding="utf-8")

    # Print the first part of the summary (the percentage tables).
    lines_to_print = 2 + 7 * len(versions)
    print("\n".join(summary_lines[:lines_to_print]))
    print(f"Saved -> {LEXICON_CSV}")
    print(f"Saved -> {REQUIRED_DIR / 'chart_lexicon_distribution.png'}, chart_vader_compound.png; {summary_path}")


if __name__ == "__main__":
    main()
