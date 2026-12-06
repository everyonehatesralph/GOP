# Project Critique and What We Still Need to Do

*Written 2026-12-05 by Claude, at our group's request, after reviewing the code, data and results.
Read the whole thing before the defense. It's short.*

---

## Why this file exists

A lot of this project was AI-assisted: Claude drafted the code, gave the first-pass labels for all
1,394 comments, and drafted the analysis Doc, the slides and the defense guide. If we present it
"just like that", two things can go wrong:

1. **The panel will find out at the defense, not from the slides.** One question like *"Why
   `min_df=2`?"* or *"Why is 'filipino' a negative word in your model?"* shows whether we understand
   our own work.
2. **Hiding AI use can count as an academic integrity problem.** Using AI and saying so usually
   doesn't. Our slides already disclose the AI-assisted labels, so we can't hide it anyway.

The fix is not to hide anything. It's to **do enough of the real work ourselves that "we did this"
is true**, and to say clearly what the AI did.

---

## Overall rating: 6/10 right now

**What's already good**

- Ethics handling: names and handles removed, public comments only, read-only API.
- Clear documentation (`README.md`).
- We report macro F1, not just accuracy, so a model can't win by guessing the biggest class.
- Lexicons are tested on both the original Taglish text and the English translation.
- We admit the test set is small.

**What's wrong, worst first**

### 1. Our main result is inflated

Sentiment depends heavily on **which video** a comment came from:

| Video (YouTube id) | Negative | Neutral | Positive |
|---|---|---|---|
| `Do_muFf0gmA` | 3% | 0% | **97%** |
| `OdHY9s5Pi7g` | 10% | 12% | **78%** |
| `FnOC081b6zs` | **81%** | 12% | 7% |
| `_RcawiNYiR8` | **84%** | 11% | 5% |

Our 80/20 split puts comments from the **same video** in both training and testing. So the model
partly learns *which video a comment is from*, not how the person feels. That's why some of its
strongest words are video topics: **bayawan, gma, erap, singapore, sweden, japan**. It even gets
"Proud to be a Filipino!!!" wrong, most likely because "filipino" leans negative in our data.

When we test on videos the model has **never seen**, the score drops:

| Logistic Regression, macro F1 | Score |
|---|---|
| Random split (what we currently report) | **0.70** |
| Test videos never seen in training (5 groups) | **0.61** |
| Leave one video out | **0.50** |
| For comparison: AFINN on English translation | 0.51 |

So "ML clearly beats the lexicons" really means **"ML wins on topics it has already seen; on a
brand-new video it's about tied with a translated lexicon."** That's a more honest finding, and a
more interesting one to present.

### 2. Our answer key has not been checked by any human

Every accuracy number, for ML and the lexicons alike, is measured against **Claude's labels**. The
ML models were also **trained** on Claude's labels, so they learn the labeling rules (for example,
"calm blame counts as negative"), which a lexicon can't know.

Right now, "Logistic Regression is the best" means "Logistic Regression best copies Claude." Our 200
blind verification labels are the **only** thing that turns this into real evidence. All four sheets
are still empty.

### 3. The overall sentiment split mostly reflects which videos we picked

"53% negative" describes **these 16 videos**, not what Filipinos think. Pick different videos and you
get a different percentage. Some commenters are clearly not from the Philippines (a teacher in
Taiwan, Singapore and Sweden comparisons). **Don't present the distribution chart as "Filipino
public opinion."**

### 4. The affective-computing link is thin

Positive, negative and neutral are **sentiment**, not **emotion**. Our data has richer emotional
signals: *nakakahiya* (shame), mocking 😂, anger, blame. Mention emotion categories as future work
in the conclusion.

### 5. Process: the AI made almost every decision

Code, labels, analysis, slides and even the defense guide were AI-drafted. The steps below fix that.

---

## What each of us must do (ourselves, not the AI)

### Everyone

- [ ] **Fill your 50 verification labels blind.** Open only your own `supporting_files/data/verification/verify_M#.csv`.
      **Do not open `supporting_files/data/labeling/ai_labels.csv`.** Write `pos`, `neg`, `neu` or `skip` in the `label`
      column. Label what the comment **means** (sarcasm = `neg`). In Excel, save as **CSV UTF-8**.
      About 15–20 minutes.
- [ ] **Run the whole pipeline once on your own laptop** (see `README.md`, "One-time setup").
- [ ] **Be able to explain your stage with no notes** (see the owners below).
- [ ] **Rewrite your slides' speaker notes in your own words.** If nobody in the group can explain a
      line, delete it.

### Stage owners

| Member | Owns | Must be able to answer |
|---|---|---|
| **M1** | Data collection and ethics | How did we pick videos? How do we know there's no personal info? Why the 500-character limit? |
| **M2** | Preprocessing | What does each cleaning step do? Why do Filipino words skip lemmatization? **Add at least 10 of your own Bisaya/Tagalog stopwords** to `required_by_instructions/scripts/04_preprocess.py`. |
| **M3** | Translation and lexicons | Why translate first? What does the translation lose? What are VADER's cut-offs (±0.05) and why? |
| **M4** | ML and evaluation | What is TF-IDF? Why macro F1? **Do the video-split fix below.** |

### The two analysis tasks (these make the project ours)

- [ ] **Fix the split (M4, with help).** In `required_by_instructions/scripts/08_ml.py`, add an evaluation where test videos
      are never seen in training: use scikit-learn's `GroupKFold` with each comment's `source_url`
      as its group (`source_url` is in `required_by_instructions/raw_comments.csv`). It's about a five-line change.
      Report **both** numbers (random split and unseen videos) and explain the difference in our own
      words. If you get stuck, a ready-made check script exists; ask whoever shared this file.
- [ ] **Do our own error analysis (everyone, 30 comments total).** Open
      `supporting_files/extras/ml_test_predictions.csv` and read 30 comments the model got wrong. Sort them into
      groups yourselves (for example: sarcasm, Bisaya words, "depends on the video", label was
      wrong, mixed feelings). Put **our** groups and counts on a slide.

### After the verification sheets are filled

- [ ] Re-run `.\.venv\Scripts\python required_by_instructions\scripts\08_ml.py`.
- [ ] Copy the human–AI agreement and Cohen's kappa from `required_by_instructions/ml_results.txt` into
      `required_by_instructions/presentation_slides/project/slides/labels.html` and `conclusion.html` (the `[__%]` and `[__]` blanks),
      and into the analysis Doc. Kappa above about 0.6 is usually called substantial agreement. If
      it's lower, **say so**. That's a finding, not a failure.

### Slides to change

- [ ] **ML results / comparison:** show both F1 numbers (random split vs unseen videos).
- [ ] **Distribution:** say it reflects our video sample, not all Filipinos.
- [ ] **Conclusion:** add emotion categories (shame, anger, mockery) as future work.
- [ ] **Methods: add one "AI use" line**, for example:
      > *AI assistance (Claude) was used to draft the code, give first-pass sentiment labels, and
      > draft slides. The group chose the videos, blind-verified 200 labels, fixed the evaluation
      > split, did the error analysis, and wrote the interpretations.*
- [ ] **Check our course's AI policy** before the defense.

---

## Questions the panel will probably ask

Practice these out loud. If you can't answer one, learn it before the defense.

1. Who labeled the data, and how do you know the labels are right?
2. Why did you translate before running the lexicons? What gets lost?
3. Why does your model think "filipino" or "gma" is a negative word?
4. Why macro F1 instead of accuracy?
5. Your test set is only 222 comments. How confident are you in the ranking?
6. What's the difference between sentiment and emotion? Which did you measure?
7. What would you do differently with more time?
8. What did the AI do, and what did your group do?
