"""Step 8 - TF-IDF + Logistic Regression / Naive Bayes, graded against the reference labels.

Trains on 80% of the human-labeled comments and tests on the other 20%.
The lexicons (step 6) are graded on the SAME 20%, so "which method performed
best" is a fair comparison. 5-fold cross-validation is also reported because
a single 20% test split of ~200 comments can swing by a few points.

TF-IDF reads the cleaned ORIGINAL text (step 4), not the translation, so it
can learn Filipino words like "baho", "kalat", "hugaw" that lexicons ignore.

Outputs (in outputs/):
  ml_results.txt                metrics, comparison table, top words, mistakes
  confusion_matrix.png          Logistic Regression and Naive Bayes
  confusion_matrix_lexicons.png VADER / TextBlob / AFINN on the same test set
  chart_model_comparison.png    macro-F1 of every method
  chart_human_labels.png        the human-labeled emotional distribution
  ml_test_predictions.csv       every test comment with each method's guess

Usage:
    python scripts/08_ml.py
"""
from __future__ import annotations

import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgba
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, cohen_kappa_score, confusion_matrix,
                             precision_recall_fscore_support)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

import charts
from common import (CLEAN_CSV, CONFUSION_PNG, LABEL_DIR, LABELS, LEXICON_CSV, ML_RESULTS_TXT, OUT,
                    VERIFY_DIR, ensure_dirs, read_csv, write_csv)

LABEL_MAP = {"pos": "positive", "positive": "positive", "p": "positive",
             "neg": "negative", "negative": "negative",
             "neu": "neutral", "neutral": "neutral",
             "skip": "skip", "x": "skip", "irrelevant": "skip", "spam": "skip"}
SEED = 42


def sheet_ids(folder) -> set[str]:
    """Every id listed in a folder's sheets, labeled or not."""
    ids: set[str] = set()
    for path in folder.glob("*.csv"):
        df = read_csv(path)
        df.columns = [c.strip().lower() for c in df.columns]
        if "id" in df.columns:
            ids |= set(df["id"].str.strip())
    return ids


def load_labels(folder=LABEL_DIR, required: bool = True) -> tuple[pd.DataFrame, list[str]]:
    frames, problems = [], []
    paths = sorted(folder.glob("*.csv"))
    if not paths:
        if not required:
            return pd.DataFrame(columns=["id", "label"]), []
        sys.exit("No label sheets in labeling/. Run 07_make_label_sheets.py and fill them in.")
    for path in paths:
        df = read_csv(path)
        df.columns = [c.strip().lower() for c in df.columns]
        if not {"id", "label"} <= set(df.columns):
            problems.append(f"{path.name}: missing id/label column")
            continue
        raw = df["label"].str.strip().str.lower()
        df["label"] = raw.map(LABEL_MAP)
        bad = df[(raw != "") & df["label"].isna()]
        for idx in bad.index[:5]:
            problems.append(f"{path.name}: id {df.at[idx, 'id']} has unknown label '{raw[idx]}' (use pos/neg/neu/skip)")
        if len(bad) > 5:
            problems.append(f"{path.name}: ...and {len(bad) - 5} more unknown labels")
        frames.append(df.dropna(subset=["label"])[["id", "label"]])
    labels = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["id", "label"])
    conflicts = labels.groupby("id")["label"].nunique()
    for cid in conflicts[conflicts > 1].index[:5]:
        problems.append(f"id {cid} has different labels in different sheets; using the first one")
    return labels.drop_duplicates("id"), problems


def metrics(y_true, y_pred, labels) -> dict:
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    return {"accuracy": accuracy_score(y_true, y_pred), "precision": p, "recall": r, "f1": f}


def make_pipeline(model) -> Pipeline:
    # Text is already tokenized and cleaned by step 4, so split on spaces only.
    vec = TfidfVectorizer(tokenizer=str.split, token_pattern=None, lowercase=False,
                          ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    return Pipeline([("tfidf", vec), ("clf", model)])


def plot_confusions(items: list[tuple[str, np.ndarray, dict]], labels: list[str], path) -> None:
    fig, axes = plt.subplots(1, len(items), figsize=(4.6 * len(items), 4.4), squeeze=False)
    for ax, (name, cm, m) in zip(axes[0], items):
        row_pct = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        ax.imshow(row_pct, cmap=charts.BLUES, vmin=0, vmax=1)
        for i in range(len(labels)):
            for j in range(len(labels)):
                ax.text(j, i, f"{cm[i, j]}\n({row_pct[i, j]:.0%})", ha="center", va="center", fontsize=10,
                        color=charts.ink_on(charts.BLUES(row_pct[i, j])))
        ax.set_xticks(range(len(labels)), labels)
        ax.set_yticks(range(len(labels)), labels)
        ax.set_xlabel("predicted")
        ax.set_ylabel("true label")
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(f"{name}\naccuracy {m['accuracy']:.1%} · macro-F1 {m['f1']:.3f}", fontsize=11)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_comparison(table: pd.DataFrame) -> None:
    t = table.sort_values("f1")
    groups = {"ML (TF-IDF)": charts.SERIES[0], "Lexicon · English": charts.SERIES[1],
              "Lexicon · original": charts.SERIES[2]}
    fig, ax = plt.subplots(figsize=(9, 0.45 * len(t) + 1.4))
    ax.barh(range(len(t)), t["f1"], color=[groups[g] for g in t["group"]], height=0.62,
            edgecolor=charts.SURFACE, linewidth=2)
    for i, v in enumerate(t["f1"]):
        ax.text(v + 0.01, i, f"{v:.2f}", va="center", fontsize=10, color=charts.TEXT_2)
    ax.set_yticks(range(len(t)), t.index)
    ax.set_xlim(0, 1)
    ax.set_xlabel("macro-F1 on the held-out test comments (higher is better)")
    ax.xaxis.grid(True, color=charts.GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for g, c in groups.items() if g in set(t["group"])]
    ax.legend(handles, [g for g in groups if g in set(t["group"])], ncol=3, loc="lower left",
              bbox_to_anchor=(0, 1.0), fontsize=10, handlelength=1)
    ax.set_title("Which method agrees best with the labels?", pad=28)
    fig.savefig(OUT / "chart_model_comparison.png")
    plt.close(fig)


def plot_human(counts: pd.Series, title: str = "Human-labeled sentiment") -> None:
    total = counts.sum()
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.bar(counts.index, counts.values, color=[charts.SENTIMENT_COLORS[l] for l in counts.index],
           width=0.6, edgecolor=charts.SURFACE, linewidth=2)
    for i, v in enumerate(counts.values):
        ax.text(i, v + total * 0.01, f"{v}  ({v / total:.0%})", ha="center", va="bottom", fontsize=10)
    ax.set_ylabel("comments")
    ax.yaxis.grid(True, color=charts.GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", length=0)
    ax.set_title(f"{title} ({total} comments)")
    fig.savefig(OUT / "chart_human_labels.png")
    plt.close(fig)


def top_features(pipe: Pipeline, k: int = 15) -> list[str]:
    vocab = np.array(pipe.named_steps["tfidf"].get_feature_names_out())
    clf = pipe.named_steps["clf"]
    coef = clf.coef_
    lines = []
    if coef.shape[0] == 1:  # binary: one row, positive weights favour classes_[1]
        coef = np.vstack([-coef[0], coef[0]])
    for cls, w in zip(clf.classes_, coef):
        lines.append(f"  {cls:<9} {', '.join(vocab[np.argsort(w)[::-1][:k]])}")
    return lines


def main() -> None:
    charts.setup()
    ensure_dirs()
    if not CLEAN_CSV.exists():
        sys.exit("outputs/cleaned_comments.csv not found. Run 04_preprocess.py first.")

    labels, problems = load_labels()
    for p in problems:
        print("  NOTE:", p)
    clean = read_csv(CLEAN_CSV)[["id", "text", "clean_text"]]
    data = clean.merge(labels, on="id", how="inner")
    # Comments in the blind human verification sample are never trained on, so they can
    # grade every method on human labels (see the "human-verified" section of the report).
    held_out = sheet_ids(VERIFY_DIR)
    data = data[~data["id"].isin(held_out)]
    ai_labeled = (LABEL_DIR / "ai_labels.csv").exists()
    label_source = ("AI-assisted labels (Claude, rubric in labeling/AI_LABELING_RUBRIC.md)"
                    if ai_labeled else "human labels")

    n_labeled = len(data)
    n_skip = int((data["label"] == "skip").sum())
    data = data[data["label"] != "skip"]
    n_empty = int((data["clean_text"].str.strip() == "").sum())
    data = data[data["clean_text"].str.strip() != ""].reset_index(drop=True)

    counts = data["label"].value_counts().reindex(LABELS).dropna().astype(int)
    present = list(counts.index)
    if len(data) < 60 or len(present) < 2 or counts.min() < 5:
        sys.exit(f"Not enough labels yet: {len(data)} usable ({counts.to_dict()}). "
                 "Need at least 60, with 5+ in each class. Keep labeling.")

    train, test = train_test_split(data, test_size=0.2, stratify=data["label"], random_state=SEED)
    n_folds = int(min(5, counts.min()))
    cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=SEED)

    models = {"Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
              "Naive Bayes": MultinomialNB()}
    out = [
        "ML-based sentiment analysis (TF-IDF + Logistic Regression / Naive Bayes)",
        "=" * 72,
        f"Labels: {label_source}",
        f"Labeled comments: {n_labeled}  (skipped as spam/off-topic: {n_skip}; "
        f"no words left after cleaning: {n_empty}; held out for human verification: {len(held_out)})",
        f"Usable: {len(data)}  ->  train {len(train)} / test {len(test)}  (80/20 stratified split, seed {SEED})",
        "Label distribution: " + ", ".join(f"{l} {n} ({n / len(data):.0%})" for l, n in counts.items()),
        "TF-IDF: unigrams + bigrams, min_df=2, sublinear tf, on cleaned original text (step 4)",
        "",
    ]

    rows, cms, preds, fitted = {}, [], {}, {}
    for name, model in models.items():
        pipe = make_pipeline(model).fit(train["clean_text"], train["label"])
        y_pred = pipe.predict(test["clean_text"])
        m = metrics(test["label"], y_pred, present)
        cv_f1 = cross_val_score(make_pipeline(model), data["clean_text"], data["label"], cv=cv, scoring="f1_macro")
        cm = confusion_matrix(test["label"], y_pred, labels=present)
        rows[name] = {**m, "group": "ML (TF-IDF)"}
        cms.append((name, cm, m))
        preds[name] = y_pred
        fitted[name] = pipe
        vocab = len(pipe.named_steps["tfidf"].vocabulary_)
        out += [
            f"--- {name} " + "-" * (66 - len(name)),
            f"Vocabulary size: {vocab:,} terms",
            f"Accuracy {m['accuracy']:.3f} | macro precision {m['precision']:.3f} | "
            f"macro recall {m['recall']:.3f} | macro F1 {m['f1']:.3f}",
            f"{n_folds}-fold cross-validated macro F1: {cv_f1.mean():.3f} +/- {cv_f1.std():.3f}",
            "",
            classification_report(test["label"], y_pred, labels=present, digits=3, zero_division=0),
            "Confusion matrix (rows = true label, columns = predicted):",
            pd.DataFrame(cm, index=present, columns=present).to_string(),
            "",
        ]
    plot_confusions(cms, present, CONFUSION_PNG)

    # ---- lexicons on the same test comments --------------------------------
    pred_df = test[["id", "text", "label"]].rename(columns={"label": "true_label"}).copy()
    for name, p in preds.items():
        pred_df[name] = p
    if LEXICON_CSV.exists():
        lex = read_csv(LEXICON_CSV)
        suffixes = [s for s in ("en", "orig") if f"vader_label_{s}" in lex.columns]
        lex_test = test[["id"]].merge(lex, on="id", how="left")
        lex_cms = []
        for s in suffixes:
            tag = "English" if s == "en" else "original"
            for m_key, m_name in (("vader", "VADER"), ("textblob", "TextBlob"), ("afinn", "AFINN"),
                                  ("majority", "Lexicon majority")):
                col = f"{m_key}_label_{s}"
                y_pred = lex_test[col].fillna("neutral").values
                label = f"{m_name} ({tag})"
                m = metrics(test["label"], y_pred, present)
                rows[label] = {**m, "group": f"Lexicon · {tag}"}
                pred_df[label] = y_pred
                if s == suffixes[0] and m_key != "majority":
                    lex_cms.append((label, confusion_matrix(test["label"], y_pred, labels=present), m))
        plot_confusions(lex_cms, present, OUT / "confusion_matrix_lexicons.png")
    else:
        out.append("(lexicon_results.csv not found: run 06_lexicon.py to compare lexicons on the same test set)")

    table = pd.DataFrame(rows).T
    table[["accuracy", "precision", "recall", "f1"]] = table[["accuracy", "precision", "recall", "f1"]].astype(float)
    table = table.sort_values("f1", ascending=False)
    plot_comparison(table)
    plot_human(counts, "AI-assisted labels" if ai_labeled else "Human-labeled sentiment")
    write_csv(pred_df, OUT / "ml_test_predictions.csv")

    best = table.index[0]
    out += [
        f"--- Comparison on the same {len(test)} test comments (sorted by macro F1) " + "-" * 10,
        table[["accuracy", "precision", "recall", "f1"]].round(3).to_string(),
        "",
        f"Best by macro F1: {best}",
        f"Note: with {len(test)} test comments, differences under ~0.03 F1 are within noise.",
        "Macro F1 averages the three classes equally, so a method cannot win just by",
        "predicting the majority class. Prefer it over accuracy when classes are unbalanced.",
        "",
        "--- Words that push Logistic Regression toward each label " + "-" * 14,
        *top_features(fitted["Logistic Regression"]),
        "",
    ]
    ml_best = max(models, key=lambda n: rows[n]["f1"])
    wrong = pred_df[pred_df["true_label"] != pred_df[ml_best]].head(12)
    out.append(f"--- Sample mistakes by {ml_best} (label -> predicted) " + "-" * 10)
    for _, r in wrong.iterrows():
        out.append(f"  [{r['true_label']} -> {r[ml_best]}] {r['text']}")
    out.append("")

    # ---- blind human verification ------------------------------------------
    verify, vproblems = load_labels(VERIFY_DIR, required=False)
    for p in vproblems:
        print("  NOTE (verification):", p)
    if held_out and verify.empty:
        out.append(f"--- Human verification: {len(held_out)} comments held out in verification/, "
                   "not labeled yet. Fill them in and re-run.")
    elif not verify.empty:
        both = verify.rename(columns={"label": "human"}).merge(labels.rename(columns={"label": "ref"}), on="id")
        vl = [l for l in LABELS + ["skip"] if l in set(both["human"]) | set(both["ref"])]
        kappa = cohen_kappa_score(both["human"], both["ref"])
        out += [
            "--- Human verification of the labels " + "-" * 35,
            f"{len(both)} comments labeled blind by group members, compared with the "
            f"{'AI-assisted' if ai_labeled else 'main'} labels:",
            f"Agreement {(both['human'] == both['ref']).mean():.1%} | Cohen's kappa {kappa:.3f}"
            "  (0.41-0.60 moderate, 0.61-0.80 substantial, above 0.80 almost perfect)",
            "Rows = group member's label, columns = reference label:",
            pd.DataFrame(confusion_matrix(both["human"], both["ref"], labels=vl), index=vl, columns=vl).to_string(),
            "",
        ]
        # Grade every method on these human labels. No model was trained on these comments.
        hv = both[both["human"].isin(LABELS)].merge(clean[["id", "clean_text"]], on="id")
        hv_labels = [l for l in LABELS if l in set(hv["human"])]
        hrows = {name: metrics(hv["human"], pipe.predict(hv["clean_text"]), hv_labels) for name, pipe in fitted.items()}
        if ai_labeled:
            hrows["AI labels (Claude)"] = metrics(hv["human"], hv["ref"], hv_labels)
        if LEXICON_CSV.exists():
            lex_h = hv[["id"]].merge(read_csv(LEXICON_CSV), on="id", how="left")
            for m_key, m_name in (("vader", "VADER"), ("textblob", "TextBlob"), ("afinn", "AFINN"),
                                  ("majority", "Lexicon majority")):
                for s, tag in (("en", "English"), ("orig", "original")):
                    col = f"{m_key}_label_{s}"
                    if col in lex_h.columns:
                        hrows[f"{m_name} ({tag})"] = metrics(hv["human"], lex_h[col].fillna("neutral"), hv_labels)
        htable = pd.DataFrame(hrows).T.astype(float).sort_values("f1", ascending=False)
        out += [
            f"--- Every method graded on the {len(hv)} human-verified comments (sorted by macro F1) ---",
            htable[["accuracy", "precision", "recall", "f1"]].round(3).to_string(),
            "",
            f"Best on human labels: {htable.index[0]}. With only {len(hv)} comments, treat gaps under ~0.05 F1 as ties.",
        ]

    ML_RESULTS_TXT.write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out[:7]))
    print(table[["accuracy", "f1"]].round(3).to_string())
    print(f"\nSaved -> {ML_RESULTS_TXT}")
    print(f"Saved -> {CONFUSION_PNG}, confusion_matrix_lexicons.png, chart_model_comparison.png, "
          "chart_human_labels.png, ml_test_predictions.csv")


if __name__ == "__main__":
    main()
