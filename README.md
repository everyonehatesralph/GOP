# Sentiment Analysis: Garbage in the Philippines

CS412 Affective Computing, Week 14 final project. This pipeline goes from public
social-media comments about garbage in the Philippines to every file the brief
asks for.

**Topic scope:** garbage only (littering, segregation, collection, landfills,
plastic and sachet waste). Flooding and flood control belong to another group, so
skip posts that are mainly about flood control.

**Data source:** comments copied by hand from public posts (mostly Facebook) into
the group's spreadsheet, then imported with `task1a_import_spreadsheet.py`.

## What's in each folder

The project has two folders:

| Folder | What it is |
|---|---|
| `PH_garbage/` | Only what the brief asks for: `raw_comments.csv`, `cleaned_comments.csv`, `lexicon_results.csv`, the lexicon summary charts, `ml_results.txt`, `confusion_matrix.png`, and the Python code that produces the outputs in `scripts/` |
| `supporting_files/` | The inputs and working material behind those files |
| `supporting_files/data/` | Collected comments, translations, labels (`labeling/`), blind verification sheets (`verification/`) |
| `supporting_files/optional_scripts/` | Scripts we did not need for the outputs: auto-translate, hand-labeling sheets, verification sheets |
| `supporting_files/extras/` | Extra charts, the lexicon summary and test predictions for the slides |
| `supporting_files/presentation/` | The slides (`slides/`), the defense guide and the project critique / to-do list |

## Which script makes which deliverable

| Task | Script | Deliverable (in `PH_garbage/`; extras in `supporting_files/extras/`) |
|---|---|---|
| 1 Data collection | `task1a_import_spreadsheet.py`, `task1b_build_raw_comments.py` | `raw_comments.csv` |
| 2 Preprocessing | `task2_preprocess.py` | `cleaned_comments.csv` |
| 3 Lexicon sentiment | `task3_lexicon.py` | `lexicon_results.csv`, `chart_lexicon_distribution.png`, `chart_vader_compound.png`, `lexicon_summary.txt` |
| 4 ML sentiment | `task4_ml.py` | `ml_results.txt`, `confusion_matrix.png`, plus comparison charts |
| 5 Comparative analysis | written up by the group, from `ml_results.txt` + `lexicon_summary.txt` | comparison table, distribution charts, discussion |

`common.py` (folders and shared helpers) and `charts.py` (chart colors) are used
by the task scripts. They are not run on their own.

Two inputs are made by people, not by a script:

- `supporting_files/data/translations.csv`: the English translation of every comment, done by the team.
- `supporting_files/data/labeling/ai_labels.csv`: the sentiment label of every comment (AI-assisted, reviewed by the group).

## One-time setup

The `.venv` folder already has every library installed on this laptop. On a
groupmate's laptop, run these first:

```powershell
cd D:\garbage
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
```

## Running it, step by step

Run every command from `D:\garbage`.

**1. Import the group spreadsheet.** The sheet has three columns: Article link,
Page Name, Comment text. Only the comment text and the post link are kept.
```powershell
.\.venv\Scripts\python PH_garbage\scripts\task1a_import_spreadsheet.py "path\to\Affective Computing.xlsx"
```
This writes `supporting_files\data\manual\spreadsheet_comments.csv`.

**(Optional) More comments copied by hand.** Put one CSV per
member in `supporting_files\data\manual\` (for example `supporting_files\data\manual\M3_facebook.csv`) with these
columns:
```
text,timestamp,reactions,source_url,platform,collected_by
"Grabe ang kalat sa amin, walang nangongolekta",2026-11-20,12,https://www.facebook.com/gmanews/posts/...,Facebook,M3
```
Only `text` is required. Copy from **public pages and posts only**. Do not copy
the commenter's name.

**2. Build `raw_comments.csv`.** This merges the sources, removes personal info,
drops duplicates and very long comments, and reports the count per member.
```powershell
.\.venv\Scripts\python PH_garbage\scripts\task1b_build_raw_comments.py
```
Add comments and repeat until it reports **1000+**.

**3. Preprocess.** This writes one column per stage, which is handy for slide 4
screenshots.
```powershell
.\.venv\Scripts\python PH_garbage\scripts\task2_preprocess.py
```

**4. Run the lexicons.** This scores with VADER, TextBlob and AFINN on both the
original text and the team's English translation (`supporting_files\data\translations.csv`).
```powershell
.\.venv\Scripts\python PH_garbage\scripts\task3_lexicon.py
```

**5. Train and compare.** This reads the labels in
`supporting_files\data\labeling\ai_labels.csv` (the `label` column), trains
Logistic Regression and Naive Bayes, and grades them and the lexicons on the same
test comments.
```powershell
.\.venv\Scripts\python PH_garbage\scripts\task4_ml.py
```

### About the labels

The comments were labeled with AI help following
`supporting_files/data/labeling/AI_LABELING_RUBRIC.md`, then reviewed by the group.
To change a label, edit the `label` column in `ai_labels.csv` (`pos`, `neg`, `neu`
or `skip`) and run step 5 again. Label what the comment **means**, not which
words it uses: sarcasm such as "Wow ang linis talaga 🙄" counts as `neg`.

### Optional scripts (`supporting_files/optional_scripts/`)

These are not needed for the outputs. They are kept in case the group wants them.

| Script | When to use it |
|---|---|
| `translate_missing.py` | New comments were added and nobody translated them yet (uses Google's free web endpoint) |
| `make_verify_sheets.py` | Each member labels 50 random comments blind, so step 5 can report human vs AI agreement (Cohen's kappa) |
| `make_label_sheets.py` | The group wants to label every comment by hand instead |

## Why the labels and the verification matter

The ML model needs correct answers to learn from and to be graded against. If
you trained it on VADER's labels, its "accuracy" would only measure how well it
copies VADER, and you couldn't answer *"Which method performed best?"*.
Step 8 grades the ML models **and** the lexicons against the same labels on the
same held-out 20%, so the comparison is fair.

Because the labels are AI-assisted, say so in the methods slide. For a stronger
check, run `make_verify_sheets.py` and fill the four `verify_M#.csv` sheets:
step 5 then reports human–AI agreement and Cohen's kappa (above about 0.6 is
usually called substantial agreement), and grades every method on the human
labels too.

## Ethics: what the code does for each rule (use this for slide 3)

| Brief's rule | How it's handled |
|---|---|
| Public comments only | Comments are copied by hand from public pages and posts only. |
| No names or identifiers | Only the comment text and the post link are imported; commenter names and page names are not. `@mentions` become `@user`. Links become `[link]`. Emails and PH phone numbers are deleted. |
| Store only text, timestamp, reaction | `raw_comments.csv` holds only id, platform, post link, timestamp and reactions (when recorded), the group member who collected it, and the text. |
| No engagement | Everything is read-only. Nothing posts, likes or replies. |
| Sensitive topics: avoid personal stories | Comments over 500 characters are dropped (`MAX_CHARS` in `task1b_build_raw_comments.py`), because long ones tend to be personal stories. During labeling, mark any personal story as `skip`. |
| Allowed methods, no bypassing | Manual copying, which the brief allows. No scraping, no automation. |

## Known limitations (put these under "Challenges")

- **The lexicons are English-only.** That's why every comment also has an English
  translation. Translation can lose sarcasm and slang, and `lexicon_summary.txt`
  shows how often a comment's label changes after translation.
- **Lemmatization (WordNet) only works on English words.** Filipino words pass
  through unchanged. A few Filipino words that WordNet would mangle, such as
  "mas" becoming "ma", are protected.
- **The Filipino and Bisaya stopword and slang lists are hand-made** and are in
  `PH_garbage/scripts/task2_preprocess.py`. Add words you see often.
- **The test set is small (about 200 comments).** F1 differences smaller than
  about 0.03 are noise. `ml_results.txt` also reports 5-fold cross-validation
  for this reason.
