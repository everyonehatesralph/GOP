"""Task 4 - machine learning sentiment analysis.

What this script does, in order:
  1. loads the cleaned comments (Task 2) and their sentiment labels
  2. splits them: 80% to train the models, 20% to test them
  3. turns the text into numbers with TF-IDF
  4. trains Logistic Regression and Naive Bayes
  5. measures accuracy, precision, recall, F1 and the confusion matrix
  6. tests the lexicons (Task 3) on the SAME test comments, so the
     comparison between ML and lexicons is fair
  7. if we filled the verification sheets, compares our own labels with
     the main labels and tests every method on our labels

Files it makes:
  PH_garbage/ml_results.txt         all the numbers
  PH_garbage/confusion_matrix.png   Logistic Regression and Naive Bayes
  supporting_files/extras/confusion_matrix_lexicons.png
  supporting_files/extras/chart_model_comparison.png
  supporting_files/extras/chart_human_labels.png
  supporting_files/extras/ml_test_predictions.csv   each test comment with every method's guess

How to run:
    python PH_garbage/scripts/task4_ml.py
"""
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, cohen_kappa_score, confusion_matrix,
                             precision_recall_fscore_support)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

import charts
from common import (CLEAN_CSV, CONFUSION_PNG, EXTRAS_DIR, LABEL_DIR, LABELS, LEXICON_CSV, ML_RESULTS_TXT,
                    VERIFY_DIR, make_folders, read_csv, write_csv)

# What we may type in a label sheet -> the full label name.
LABEL_SHORTCUTS = {
    "pos": "positive", "positive": "positive", "p": "positive",
    "neg": "negative", "negative": "negative",
    "neu": "neutral", "neutral": "neutral",
    "skip": "skip", "x": "skip", "irrelevant": "skip", "spam": "skip",
}

# A fixed seed makes the random train/test split the same on every run.
SEED = 42

# The lexicon columns made by task3_lexicon.py: (name in the column, name we show).
LEXICON_METHODS = [("vader", "VADER"), ("textblob", "TextBlob"), ("afinn", "AFINN"),
                   ("majority", "Lexicon majority")]

SCORE_COLUMNS = ["accuracy", "precision", "recall", "f1"]


# ---------------------------------------------------------------------------
# Loading the labels
# ---------------------------------------------------------------------------

def get_ids_in_sheets(folder):
    """Every comment id listed in a folder's sheets, labeled or not."""
    ids = set()
    for path in folder.glob("*.csv"):
        sheet = read_csv(path)
        sheet.columns = [name.strip().lower() for name in sheet.columns]
        if "id" in sheet.columns:
            ids |= set(sheet["id"].str.strip())
    return ids


def load_labels(folder, required=True):
    """Read every label sheet in a folder.

    Returns a table with the columns id and label, and a list of problems
    we found (for example a label we do not recognize).
    """
    empty_table = pd.DataFrame(columns=["id", "label"])
    paths = sorted(folder.glob("*.csv"))
    if not paths:
        if required:
            sys.exit("No label sheets in supporting_files/data/labeling/. "
                     "Put ai_labels.csv there, or make sheets to fill in by hand with "
                     "supporting_files/optional_scripts/make_label_sheets.py.")
        return empty_table, []

    tables = []
    problems = []
    for path in paths:
        sheet = read_csv(path)
        sheet.columns = [name.strip().lower() for name in sheet.columns]
        if "id" not in sheet.columns or "label" not in sheet.columns:
            problems.append(f"{path.name}: missing id/label column")
            continue

        typed = sheet["label"].str.strip().str.lower()
        sheet["label"] = typed.map(LABEL_SHORTCUTS)      # unknown labels become empty (NaN)

        # Report labels that were typed but are not in our shortcut list.
        unknown = sheet[(typed != "") & sheet["label"].isna()]
        for row_index in unknown.index[:5]:
            problems.append(f"{path.name}: id {sheet.at[row_index, 'id']} has unknown label "
                            f"'{typed[row_index]}' (use pos/neg/neu/skip)")
        if len(unknown) > 5:
            problems.append(f"{path.name}: ...and {len(unknown) - 5} more unknown labels")

        tables.append(sheet.dropna(subset=["label"])[["id", "label"]])

    labels = pd.concat(tables, ignore_index=True) if tables else empty_table

    # The same comment should not have two different labels.
    labels_per_id = labels.groupby("id")["label"].nunique()
    for comment_id in labels_per_id[labels_per_id > 1].index[:5]:
        problems.append(f"id {comment_id} has different labels in different sheets; using the first one")

    return labels.drop_duplicates("id"), problems


# ---------------------------------------------------------------------------
# Model and scores
# ---------------------------------------------------------------------------

def calculate_scores(true_labels, predicted_labels, classes):
    """Accuracy plus macro precision, recall and F1.

    "Macro" means we compute the score for each class and then average them,
    so the biggest class does not decide the result.
    """
    precision, recall, f1, _ = precision_recall_fscore_support(
        true_labels, predicted_labels, labels=classes, average="macro", zero_division=0)
    return {
        "accuracy": accuracy_score(true_labels, predicted_labels),
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def build_model(classifier):
    """TF-IDF followed by a classifier, as one pipeline.

    TF-IDF settings:
      tokenizer=str.split   the text is already cleaned in Task 2, so just split on spaces
      ngram_range=(1, 2)    use single words and pairs of words
      min_df=2              ignore words that appear in only one comment
      sublinear_tf=True     a word repeated many times counts a little more, not many times more
    """
    tfidf = TfidfVectorizer(tokenizer=str.split, token_pattern=None, lowercase=False,
                            ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    return Pipeline([("tfidf", tfidf), ("clf", classifier)])


def top_words_per_class(model, how_many=15):
    """The words that push Logistic Regression most strongly toward each label."""
    words = np.array(model.named_steps["tfidf"].get_feature_names_out())
    classifier = model.named_steps["clf"]
    weights = classifier.coef_
    if weights.shape[0] == 1:
        # With only two classes there is one row of weights:
        # positive weights favour the second class, negative the first.
        weights = np.vstack([-weights[0], weights[0]])

    lines = []
    for class_name, class_weights in zip(classifier.classes_, weights):
        strongest = np.argsort(class_weights)[::-1][:how_many]
        lines.append(f"  {class_name:<9} {', '.join(words[strongest])}")
    return lines


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------

def plot_confusion_matrices(items, classes, path):
    """Draw one confusion matrix per method, side by side.

    items is a list of (method name, confusion matrix, scores).
    Each cell shows the count and the % of that true label.
    """
    fig, axes = plt.subplots(1, len(items), figsize=(4.6 * len(items), 4.4), squeeze=False)
    for ax, (name, matrix, scores) in zip(axes[0], items):
        row_totals = np.maximum(matrix.sum(axis=1, keepdims=True), 1)
        row_share = matrix / row_totals
        ax.imshow(row_share, cmap=charts.BLUES, vmin=0, vmax=1)
        for row in range(len(classes)):
            for column in range(len(classes)):
                share = row_share[row, column]
                ax.text(column, row, f"{matrix[row, column]}\n({share:.0%})",
                        ha="center", va="center", fontsize=10,
                        color=charts.text_color_on(charts.BLUES(share)))
        ax.set_xticks(range(len(classes)), classes)
        ax.set_yticks(range(len(classes)), classes)
        ax.set_xlabel("predicted")
        ax.set_ylabel("true label")
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title(f"{name}\naccuracy {scores['accuracy']:.1%} · macro-F1 {scores['f1']:.3f}", fontsize=11)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_comparison(score_table):
    """Bar chart of macro-F1 for every method, best at the top."""
    table = score_table.sort_values("f1")
    group_colors = {"ML (TF-IDF)": charts.SERIES_COLORS[0],
                    "Lexicon · English": charts.SERIES_COLORS[1],
                    "Lexicon · original": charts.SERIES_COLORS[2]}
    groups_used = set(table["group"])

    fig, ax = plt.subplots(figsize=(9, 0.45 * len(table) + 1.4))
    bar_colors = [group_colors[group] for group in table["group"]]
    ax.barh(range(len(table)), table["f1"], color=bar_colors, height=0.62,
            edgecolor=charts.BACKGROUND, linewidth=2)
    for position, f1 in enumerate(table["f1"]):
        ax.text(f1 + 0.01, position, f"{f1:.2f}", va="center", fontsize=10, color=charts.TEXT_LIGHT)

    ax.set_yticks(range(len(table)), table.index)
    ax.set_xlim(0, 1)
    ax.set_xlabel("macro-F1 on the held-out test comments (higher is better)")
    ax.xaxis.grid(True, color=charts.GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)

    legend_boxes = [plt.Rectangle((0, 0), 1, 1, color=color)
                    for group, color in group_colors.items() if group in groups_used]
    legend_names = [group for group in group_colors if group in groups_used]
    ax.legend(legend_boxes, legend_names, ncol=3, loc="lower left",
              bbox_to_anchor=(0, 1.0), fontsize=10, handlelength=1)
    ax.set_title("Which method agrees best with the labels?", pad=28)
    fig.savefig(EXTRAS_DIR / "chart_model_comparison.png")
    plt.close(fig)


def plot_label_counts(counts, title):
    """Bar chart of how many comments have each label."""
    total = counts.sum()
    fig, ax = plt.subplots(figsize=(7, 3.6))
    bar_colors = [charts.SENTIMENT_COLORS[label] for label in counts.index]
    ax.bar(counts.index, counts.values, color=bar_colors, width=0.6,
           edgecolor=charts.BACKGROUND, linewidth=2)
    for position, count in enumerate(counts.values):
        ax.text(position, count + total * 0.01, f"{count}  ({count / total:.0%})",
                ha="center", va="bottom", fontsize=10)
    ax.set_ylabel("comments")
    ax.yaxis.grid(True, color=charts.GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", length=0)
    ax.set_title(f"{title} ({total} comments)")
    fig.savefig(EXTRAS_DIR / "chart_human_labels.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Human verification (only runs when the verification sheets are filled)
# ---------------------------------------------------------------------------

def human_verification_report(our_labels, main_labels, cleaned, trained_models, labels_are_ai):
    """Compare the labels we made by hand with the main labels.

    Then test every method on our hand-made labels. No model was trained on
    these comments, so this is a fair test.
    """
    both = our_labels.rename(columns={"label": "human"}).merge(
        main_labels.rename(columns={"label": "ref"}), on="id")

    labels_seen = set(both["human"]) | set(both["ref"])
    table_labels = [label for label in LABELS + ["skip"] if label in labels_seen]
    agreement = (both["human"] == both["ref"]).mean()
    kappa = cohen_kappa_score(both["human"], both["ref"])
    agreement_matrix = confusion_matrix(both["human"], both["ref"], labels=table_labels)

    lines = [
        "--- Human verification of the labels " + "-" * 35,
        f"{len(both)} comments labeled blind by group members, compared with the "
        f"{'AI-assisted' if labels_are_ai else 'main'} labels:",
        f"Agreement {agreement:.1%} | Cohen's kappa {kappa:.3f}"
        "  (0.41-0.60 moderate, 0.61-0.80 substantial, above 0.80 almost perfect)",
        "Rows = group member's label, columns = reference label:",
        pd.DataFrame(agreement_matrix, index=table_labels, columns=table_labels).to_string(),
        "",
    ]

    # Keep the comments we gave a real sentiment (not "skip") and add their cleaned text.
    checked = both[both["human"].isin(LABELS)].merge(cleaned[["id", "clean_text"]], on="id")
    classes = [label for label in LABELS if label in set(checked["human"])]

    scores = {}
    for name, model in trained_models.items():
        scores[name] = calculate_scores(checked["human"], model.predict(checked["clean_text"]), classes)
    if labels_are_ai:
        scores["AI labels (Claude)"] = calculate_scores(checked["human"], checked["ref"], classes)
    if LEXICON_CSV.exists():
        lexicon = checked[["id"]].merge(read_csv(LEXICON_CSV), on="id", how="left")
        for method, method_name in LEXICON_METHODS:
            for version, version_name in (("en", "English"), ("orig", "original")):
                column = f"{method}_label_{version}"
                if column in lexicon.columns:
                    scores[f"{method_name} ({version_name})"] = calculate_scores(
                        checked["human"], lexicon[column].fillna("neutral"), classes)

    score_table = pd.DataFrame(scores).T.astype(float).sort_values("f1", ascending=False)
    lines += [
        f"--- Every method graded on the {len(checked)} human-verified comments (sorted by macro F1) ---",
        score_table[SCORE_COLUMNS].round(3).to_string(),
        "",
        f"Best on human labels: {score_table.index[0]}. With only {len(checked)} comments, "
        "treat gaps under ~0.05 F1 as ties.",
    ]
    return lines


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    charts.setup()
    make_folders()
    if not CLEAN_CSV.exists():
        sys.exit("PH_garbage/cleaned_comments.csv not found. Run task2_preprocess.py first.")

    # ----- 1. Load the comments and their labels ---------------------------
    main_labels, problems = load_labels(LABEL_DIR)
    for problem in problems:
        print("  NOTE:", problem)

    cleaned = read_csv(CLEAN_CSV)[["id", "text", "clean_text"]]
    data = cleaned.merge(main_labels, on="id", how="inner")

    # Comments in the verification sheets are kept out of training,
    # so they can be used later to test every method on our own labels.
    verification_ids = get_ids_in_sheets(VERIFY_DIR)
    data = data[~data["id"].isin(verification_ids)]

    labels_are_ai = (LABEL_DIR / "ai_labels.csv").exists()
    if labels_are_ai:
        label_source = "AI-assisted labels (Claude, rubric in supporting_files/data/labeling/AI_LABELING_RUBRIC.md)"
    else:
        label_source = "human labels"

    # Remove comments marked "skip" and comments with no words left after cleaning.
    count_labeled = len(data)
    count_skipped = int((data["label"] == "skip").sum())
    data = data[data["label"] != "skip"]
    count_no_words = int((data["clean_text"].str.strip() == "").sum())
    data = data[data["clean_text"].str.strip() != ""].reset_index(drop=True)

    label_counts = data["label"].value_counts().reindex(LABELS).dropna().astype(int)
    classes = list(label_counts.index)       # the labels we actually have, in order
    if len(data) < 60 or len(classes) < 2 or label_counts.min() < 5:
        sys.exit(f"Not enough labels yet: {len(data)} usable ({label_counts.to_dict()}). "
                 "Need at least 60, with 5+ in each class. Keep labeling.")

    # ----- 2. Split into training and test sets -----------------------------
    # stratify keeps the same share of each label in both sets.
    train, test = train_test_split(data, test_size=0.2, stratify=data["label"], random_state=SEED)

    # Cross-validation repeats the test on 5 different splits, as a second check.
    fold_count = int(min(5, label_counts.min()))
    folds = StratifiedKFold(n_splits=fold_count, shuffle=True, random_state=SEED)

    label_summary = ", ".join(f"{label} {count} ({count / len(data):.0%})" for label, count in label_counts.items())
    report = [
        "ML-based sentiment analysis (TF-IDF + Logistic Regression / Naive Bayes)",
        "=" * 72,
        f"Labels: {label_source}",
        f"Labeled comments: {count_labeled}  (skipped as spam/off-topic: {count_skipped}; "
        f"no words left after cleaning: {count_no_words}; held out for human verification: {len(verification_ids)})",
        f"Usable: {len(data)}  ->  train {len(train)} / test {len(test)}  (80/20 stratified split, seed {SEED})",
        "Label distribution: " + label_summary,
        "TF-IDF: unigrams + bigrams, min_df=2, sublinear tf, on cleaned original text (Task 2)",
        "",
    ]

    # ----- 3 to 5. Train each model and measure it ---------------------------
    classifiers = {
        # class_weight="balanced" stops the model from favouring the biggest class.
        "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "Naive Bayes": MultinomialNB(),
    }

    all_scores = {}          # method name -> its scores
    all_predictions = {}     # method name -> its guesses on the test comments
    trained_models = {}
    matrices_to_plot = []

    for name, classifier in classifiers.items():
        model = build_model(classifier)
        model.fit(train["clean_text"], train["label"])
        predictions = model.predict(test["clean_text"])

        scores = calculate_scores(test["label"], predictions, classes)
        matrix = confusion_matrix(test["label"], predictions, labels=classes)
        cross_val_f1 = cross_val_score(build_model(classifier), data["clean_text"], data["label"],
                                       cv=folds, scoring="f1_macro")
        vocabulary_size = len(model.named_steps["tfidf"].vocabulary_)

        all_scores[name] = {**scores, "group": "ML (TF-IDF)"}
        all_predictions[name] = predictions
        trained_models[name] = model
        matrices_to_plot.append((name, matrix, scores))

        report += [
            f"--- {name} " + "-" * (66 - len(name)),
            f"Vocabulary size: {vocabulary_size:,} terms",
            f"Accuracy {scores['accuracy']:.3f} | macro precision {scores['precision']:.3f} | "
            f"macro recall {scores['recall']:.3f} | macro F1 {scores['f1']:.3f}",
            f"{fold_count}-fold cross-validated macro F1: {cross_val_f1.mean():.3f} +/- {cross_val_f1.std():.3f}",
            "",
            classification_report(test["label"], predictions, labels=classes, digits=3, zero_division=0),
            "Confusion matrix (rows = true label, columns = predicted):",
            pd.DataFrame(matrix, index=classes, columns=classes).to_string(),
            "",
        ]
    plot_confusion_matrices(matrices_to_plot, classes, CONFUSION_PNG)

    # ----- 6. Test the lexicons on the same test comments --------------------
    prediction_table = test[["id", "text", "label"]].rename(columns={"label": "true_label"}).copy()
    for name, predictions in all_predictions.items():
        prediction_table[name] = predictions

    if LEXICON_CSV.exists():
        lexicon = read_csv(LEXICON_CSV)
        versions = [version for version in ("en", "orig") if f"vader_label_{version}" in lexicon.columns]
        lexicon_on_test = test[["id"]].merge(lexicon, on="id", how="left")

        lexicon_matrices = []
        for version in versions:
            version_name = "English" if version == "en" else "original"
            for method, method_name in LEXICON_METHODS:
                predictions = lexicon_on_test[f"{method}_label_{version}"].fillna("neutral").values
                name = f"{method_name} ({version_name})"
                scores = calculate_scores(test["label"], predictions, classes)

                all_scores[name] = {**scores, "group": f"Lexicon · {version_name}"}
                prediction_table[name] = predictions

                # Draw confusion matrices for the three lexicons (first version only).
                if version == versions[0] and method != "majority":
                    matrix = confusion_matrix(test["label"], predictions, labels=classes)
                    lexicon_matrices.append((name, matrix, scores))
        plot_confusion_matrices(lexicon_matrices, classes, EXTRAS_DIR / "confusion_matrix_lexicons.png")
    else:
        report.append("(lexicon_results.csv not found: run task3_lexicon.py to compare lexicons on the same test set)")

    # ----- Comparison table: every method, best first -------------------------
    score_table = pd.DataFrame(all_scores).T
    score_table[SCORE_COLUMNS] = score_table[SCORE_COLUMNS].astype(float)
    score_table = score_table.sort_values("f1", ascending=False)

    plot_comparison(score_table)
    plot_label_counts(label_counts, "AI-assisted labels" if labels_are_ai else "Human-labeled sentiment")
    write_csv(prediction_table, EXTRAS_DIR / "ml_test_predictions.csv")

    best_method = score_table.index[0]
    report += [
        f"--- Comparison on the same {len(test)} test comments (sorted by macro F1) " + "-" * 10,
        score_table[SCORE_COLUMNS].round(3).to_string(),
        "",
        f"Best by macro F1: {best_method}",
        f"Note: with {len(test)} test comments, differences under ~0.03 F1 are within noise.",
        "Macro F1 averages the three classes equally, so a method cannot win just by",
        "predicting the majority class. Prefer it over accuracy when classes are unbalanced.",
        "",
        "--- Words that push Logistic Regression toward each label " + "-" * 14,
        *top_words_per_class(trained_models["Logistic Regression"]),
        "",
    ]

    # ----- Some comments the best ML model got wrong --------------------------
    best_ml_model = max(classifiers, key=lambda name: all_scores[name]["f1"])
    mistakes = prediction_table[prediction_table["true_label"] != prediction_table[best_ml_model]].head(12)
    report.append(f"--- Sample mistakes by {best_ml_model} (label -> predicted) " + "-" * 10)
    for _, row in mistakes.iterrows():
        report.append(f"  [{row['true_label']} -> {row[best_ml_model]}] {row['text']}")
    report.append("")

    # ----- 7. Human verification ----------------------------------------------
    our_labels, verification_problems = load_labels(VERIFY_DIR, required=False)
    for problem in verification_problems:
        print("  NOTE (verification):", problem)

    if verification_ids and our_labels.empty:
        report.append(f"--- Human verification: {len(verification_ids)} comments held out in "
                      "supporting_files/data/verification/, not labeled yet. Fill them in and re-run.")
    elif not our_labels.empty:
        report += human_verification_report(our_labels, main_labels, cleaned, trained_models, labels_are_ai)

    # ----- Save and print ------------------------------------------------------
    ML_RESULTS_TXT.write_text("\n".join(report), encoding="utf-8")
    print("\n".join(report[:7]))
    print(score_table[["accuracy", "f1"]].round(3).to_string())
    print(f"\nSaved -> {ML_RESULTS_TXT}")
    print(f"Saved -> {CONFUSION_PNG}")
    print(f"Saved -> {EXTRAS_DIR}: confusion_matrix_lexicons.png, chart_model_comparison.png, "
          "chart_human_labels.png, ml_test_predictions.csv")


if __name__ == "__main__":
    main()
