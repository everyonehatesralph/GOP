"""Step 6 - lexicon-based sentiment with VADER, TextBlob and AFINN.

Scores every comment twice when a translation exists (step 5):
  *_orig  on the original Taglish/Bisaya/English text
  *_en    on the English translation
Comparing the two is your evidence for "why lexicons differ from ML".

Lexicons get the lightly cleaned text (case, punctuation and emoji kept),
NOT the stopword-free tokens: VADER uses "!!!", CAPS, emoji and "not" as signals.

Labels:
  VADER     compound >= 0.05 positive, <= -0.05 negative, else neutral (VADER authors' cut-offs)
  TextBlob  polarity > 0 positive, < 0 negative, 0 neutral
  AFINN     score > 0 positive, < 0 negative, 0 neutral
  majority  label at least two of the three agree on (all three differ -> neutral)

Outputs:
  outputs/lexicon_results.csv
  outputs/chart_lexicon_distribution.png
  outputs/chart_vader_compound.png
  outputs/lexicon_summary.txt          (percentages + sample outputs for the slides)

Usage:
    python scripts/06_lexicon.py
"""
from __future__ import annotations

import sys
from collections import Counter

import matplotlib.pyplot as plt
import pandas as pd
from afinn import Afinn
from matplotlib.colors import to_rgba
from textblob import TextBlob
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

import charts
from common import LABELS, LEXICON_CSV, OUT, RAW_CSV, TRANSLATIONS_CSV, ensure_dirs, read_csv, strip_placeholders, write_csv

VADER = SentimentIntensityAnalyzer()
AFINN = Afinn(language="en", emoticons=True)
METHODS = ["vader", "textblob", "afinn", "majority"]
METHOD_NAMES = {"vader": "VADER", "textblob": "TextBlob", "afinn": "AFINN", "majority": "Majority vote"}


def sign_label(x: float) -> str:
    return "positive" if x > 0 else "negative" if x < 0 else "neutral"


def vader_label(c: float) -> str:
    return "positive" if c >= 0.05 else "negative" if c <= -0.05 else "neutral"


def majority(labels: list[str]) -> str:
    label, n = Counter(labels).most_common(1)[0]
    return label if n >= 2 else "neutral"


def score(text: str) -> dict:
    t = strip_placeholders(text)
    compound = VADER.polarity_scores(t)["compound"]
    blob = TextBlob(t).sentiment
    af = AFINN.score(t)
    out = {
        "vader_compound": round(compound, 4), "vader_label": vader_label(compound),
        "textblob_polarity": round(blob.polarity, 4), "textblob_subjectivity": round(blob.subjectivity, 4),
        "textblob_label": sign_label(blob.polarity),
        "afinn_score": af, "afinn_label": sign_label(af),
    }
    out["majority_label"] = majority([out["vader_label"], out["textblob_label"], out["afinn_label"]])
    return out


def distribution(df: pd.DataFrame, suffix: str) -> pd.DataFrame:
    rows = {}
    for m in METHODS:
        col = f"{m}_label_{suffix}"
        rows[m] = df[col].value_counts(normalize=True).reindex(LABELS, fill_value=0) * 100
    return pd.DataFrame(rows).T


def plot_distribution(dists: dict[str, pd.DataFrame], n: int) -> None:
    versions = list(dists)  # ["orig"] or ["orig", "en"]
    vname = {"orig": "original text", "en": "English translation"}
    rows = [(m, v) for m in METHODS for v in versions]
    fig, ax = plt.subplots(figsize=(10, 0.55 * len(rows) + 1.6))
    y = list(range(len(rows)))[::-1]
    for (m, v), yy in zip(rows, y):
        left = 0.0
        for lab in LABELS:
            w = dists[v].loc[m, lab]
            # edgecolor = surface gives the 2px gap between segments
            ax.barh(yy, w, left=left, height=0.62, color=charts.SENTIMENT_COLORS[lab],
                    edgecolor=charts.SURFACE, linewidth=2, label=lab if (m, v) == rows[0] else None)
            if w >= 7:
                ax.text(left + w / 2, yy, f"{w:.0f}%", ha="center", va="center", fontsize=10,
                        color=charts.ink_on(to_rgba(charts.SENTIMENT_COLORS[lab])))
            left += w
    ax.set_yticks(y)
    ax.set_yticklabels([f"{METHOD_NAMES[m]} · {vname[v]}" if len(versions) > 1 else METHOD_NAMES[m] for m, v in rows])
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
    fig.text(0.0, -0.02, f"n = {n} comments. Lexicons only know English words, so untranslated Filipino text falls to neutral.",
             fontsize=9, color=charts.TEXT_2, ha="left")
    fig.savefig(OUT / "chart_lexicon_distribution.png")
    plt.close(fig)


def plot_vader(df: pd.DataFrame, versions: list[str]) -> None:
    vname = {"orig": "Original text", "en": "English translation"}
    fig, axes = plt.subplots(1, len(versions), figsize=(5.2 * len(versions), 3.6), sharey=True, squeeze=False)
    bins = [i / 10 for i in range(-10, 11)]
    for ax, v, color in zip(axes[0], versions, charts.SERIES):
        ax.hist(df[f"vader_compound_{v}"].astype(float), bins=bins, color=color,
                edgecolor=charts.SURFACE, linewidth=2)
        for x in (-0.05, 0.05):
            ax.axvline(x, color=charts.TEXT_2, linewidth=1, linestyle=(0, (3, 3)))
        ax.set_title(vname[v], fontsize=12)
        ax.set_xlabel("VADER compound score  (-1 negative ... +1 positive)")
        ax.yaxis.grid(True, color=charts.GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    axes[0][0].set_ylabel("comments")
    fig.suptitle("VADER compound scores (dashed lines = neutral band)", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "chart_vader_compound.png")
    plt.close(fig)


def main() -> None:
    charts.setup()
    ensure_dirs()
    if not RAW_CSV.exists():
        sys.exit("outputs/raw_comments.csv not found. Run 03_build_raw.py first.")
    df = read_csv(RAW_CSV)[["id", "text"]]

    if TRANSLATIONS_CSV.exists():
        tr = read_csv(TRANSLATIONS_CSV)[["text", "text_en"]].drop_duplicates("text")
        df = df.merge(tr, on="text", how="left")
        df["text_en"] = df["text_en"].fillna("")
    else:
        df["text_en"] = ""
    n_en = int((df["text_en"] != "").sum())
    versions = ["orig"] + (["en"] if n_en else [])
    if n_en == 0:
        print("No translations found (step 5 skipped). Scoring original text only.")
    elif n_en < len(df):
        print(f"WARNING: only {n_en}/{len(df)} comments are translated. Untranslated rows use the original "
              "text in the *_en columns. Finish step 5 for a fair comparison.")

    for v in versions:
        source = df["text"] if v == "orig" else df["text_en"].where(df["text_en"] != "", df["text"])
        scores = pd.DataFrame([score(t) for t in source])
        scores.columns = [f"{c}_{v}" for c in scores.columns]
        df = pd.concat([df, scores], axis=1)

    write_csv(df, LEXICON_CSV)
    dists = {v: distribution(df, v) for v in versions}
    plot_distribution(dists, len(df))
    plot_vader(df, versions)

    # ---- text summary for the slides -------------------------------------
    lines = [f"Lexicon-based sentiment summary  (n = {len(df)} comments, {n_en} translated)", ""]
    for v in versions:
        lines.append(f"Label distribution (%) on {'original text' if v == 'orig' else 'English translation'}:")
        lines.append(dists[v].rename(index=METHOD_NAMES).round(1).to_string())
        lines.append("")
    if "en" in versions:
        for m in ("vader", "textblob", "afinn"):
            same = (df[f"{m}_label_orig"] == df[f"{m}_label_en"]).mean() * 100
            lines.append(f"{METHOD_NAMES[m]}: same label before and after translation for {same:.0f}% of comments")
        lines.append("")
    lines.append("Agreement between lexicons (same label, % of comments):")
    v = versions[-1]
    for a, b in (("vader", "textblob"), ("vader", "afinn"), ("textblob", "afinn")):
        agree = (df[f"{a}_label_{v}"] == df[f"{b}_label_{v}"]).mean() * 100
        lines.append(f"  {METHOD_NAMES[a]} vs {METHOD_NAMES[b]}: {agree:.0f}%")
    lines.append("")

    show_col = "text_en" if "en" in versions else "text"
    ranked = df.sort_values(f"vader_compound_{v}")
    for title, part in (("Most negative (VADER)", ranked.head(5)), ("Most positive (VADER)", ranked.tail(5)[::-1])):
        lines.append(title + ":")
        for _, r in part.iterrows():
            lines.append(f"  {float(r[f'vader_compound_{v}']):+.3f}  {r['text']}")
            if show_col == "text_en" and r["text_en"] and r["text_en"] != r["text"]:
                lines.append(f"          EN: {r['text_en']}")
        lines.append("")
    if "en" in versions:
        flipped = df[(df["vader_label_orig"] == "neutral") & (df["vader_label_en"] != "neutral")].head(8)
        lines.append("Neutral on the original but not after translation (the lexicons missed the Filipino words):")
        for _, r in flipped.iterrows():
            lines.append(f"  [{r['vader_label_en']}] {r['text']}")
            lines.append(f"          EN: {r['text_en']}")
    (OUT / "lexicon_summary.txt").write_text("\n".join(lines), encoding="utf-8")

    print("\n".join(lines[: 2 + 7 * len(versions)]))
    print(f"Saved -> {LEXICON_CSV}")
    print(f"Saved -> {OUT / 'chart_lexicon_distribution.png'}, chart_vader_compound.png, lexicon_summary.txt")


if __name__ == "__main__":
    main()
