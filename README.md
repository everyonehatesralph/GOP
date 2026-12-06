# Sentiment Analysis: Garbage in the Philippines

CS412 Affective Computing, Week 14 final project. This pipeline goes from public
social-media comments about garbage in the Philippines to every file the brief
asks for.

**Topic scope:** garbage only (littering, segregation, collection, landfills,
plastic and sachet waste). Flooding and flood control belong to another group, so
the default YouTube searches exclude "flood" and "baha". When you pick videos,
skip any that are mainly about flood control.

## Which script makes which deliverable

| Task | Script | Deliverable (in `outputs/`) |
|---|---|---|
| 1 Data collection | `01_find_videos.py`, `02_collect_youtube.py`, `03_build_raw.py` | `raw_comments.csv` |
| 2 Preprocessing | `04_preprocess.py` | `cleaned_comments.csv` |
| 3 Lexicon sentiment | `05_translate.py`, `06_lexicon.py` | `lexicon_results.csv`, `chart_lexicon_distribution.png`, `chart_vader_compound.png`, `lexicon_summary.txt` |
| 4 ML sentiment | `labeling/ai_labels.csv` (AI-assisted labels), `07b_make_verify_sheets.py` + *(you verify)*, `08_ml.py` | `ml_results.txt`, `confusion_matrix.png`, plus comparison charts |
| 5 Comparative analysis | written up in the group's Claude Doc, from `ml_results.txt` + `lexicon_summary.txt` | comparison table, distribution charts, discussion |

## One-time setup

The `.venv` folder already has every library installed on this laptop. On a
groupmate's laptop, run these first:

```powershell
cd D:\garbage
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
```

**YouTube API key (free, about 5 minutes):**
1. Go to https://console.cloud.google.com/ and create a project.
2. Under *APIs & Services > Library*, search for **YouTube Data API v3** and click **Enable**.
3. Under *APIs & Services > Credentials*, choose **Create credentials > API key**.
4. Copy `.env.example` to `.env` and paste the key after `YOUTUBE_API_KEY=`.

Never share `.env` or paste the key into the group chat. If it leaks, delete the
key in the console and make a new one.

## Running it, step by step

Run every command from `D:\garbage`.

**1. Find videos.** This searches YouTube and lists videos with their comment counts.
```powershell
.\.venv\Scripts\python scripts\01_find_videos.py
```
Open `data\candidate_videos.csv` and pick on-topic videos that have plenty of
comments. Public news channels (GMA, ABS-CBN, Inquirer, Rappler and local CDO
outlets) are the safest choice for the ethics rules. Put each video in
`videos.csv` with the member who picked it:
```
url,member
https://www.youtube.com/watch?v=AAAAAAAAAAA,M1
https://www.youtube.com/watch?v=BBBBBBBBBBB,M2
```
Each member should pick enough videos for about 250+ comments, since the brief
requires everyone to contribute.

**2. Collect comments.**
```powershell
.\.venv\Scripts\python scripts\02_collect_youtube.py
```

**(Optional) Facebook, TikTok or X comments copied by hand.** Put one CSV per
member in `data\manual\` (for example `data\manual\M3_facebook.csv`) with these
columns:
```
text,timestamp,reactions,source_url,platform,collected_by
"Grabe ang kalat sa amin, walang nangongolekta",2026-11-20,12,https://www.facebook.com/gmanews/posts/...,Facebook,M3
```
Only `text` is required. Copy from **public pages and posts only**. Do not copy
the commenter's name.

**3. Build `raw_comments.csv`.** This merges the sources, removes personal info,
drops duplicates and very long comments, and reports the count per member.
```powershell
.\.venv\Scripts\python scripts\03_build_raw.py
```
Repeat steps 1 to 3 until it reports **1000+** comments.

**4. Preprocess.** This writes one column per stage, which is handy for slide 4
screenshots.
```powershell
.\.venv\Scripts\python scripts\04_preprocess.py
```

**5. Translate to English.** It sends 10 comments per request, so 1000 comments
take about 3–4 minutes. If it gets interrupted, re-run it and it resumes.
```powershell
.\.venv\Scripts\python scripts\05_translate.py
```

**6. Run the lexicons.** This scores with VADER, TextBlob and AFINN on both the
original and the English text.
```powershell
.\.venv\Scripts\python scripts\06_lexicon.py
```

**7. Labels: AI-assisted, then verified by the group.**
All 1,394 comments were labeled by Claude following `labeling/AI_LABELING_RUBRIC.md`
and saved in `labeling/ai_labels.csv`. To check those labels, each member labels 50
random comments **blind** (without opening `ai_labels.csv`). The sheets were made with:
```powershell
.\.venv\Scripts\python scripts\07b_make_verify_sheets.py
```
They are already in `verification\verify_M1.csv` to `verify_M4.csv`. Fill the
`label` column with `pos`, `neg`, `neu` or `skip` (spam or not about garbage).
Label what the comment **means**, not which words it uses: sarcasm such as
"Wow ang linis talaga 🙄" counts as `neg`. In Excel, save as **CSV UTF-8**.
These 200 comments are never used for training, so step 8 can grade every method
on them fairly.

(`07_make_label_sheets.py` is the fully manual alternative: it splits all comments
into `labeling\label_M#.csv` for hand labeling.)

**8. Train and compare.**
```powershell
.\.venv\Scripts\python scripts\08_ml.py
```

## Why the labels and the verification matter

The ML model needs correct answers to learn from and to be graded against. If
you trained it on VADER's labels, its "accuracy" would only measure how well it
copies VADER, and you couldn't answer *"Which method performed best?"*.
Step 8 grades the ML models **and** the lexicons against the same labels on the
same held-out 20%, so the comparison is fair.

Because the labels are AI-assisted, say so in the methods slide. The blind
verification is what makes them trustworthy: once the four `verify_M#.csv` sheets
are filled, step 8 reports human–AI agreement and Cohen's kappa (above about 0.6
is usually called substantial agreement), and grades every method on the human
labels too.

## Ethics: what the code does for each rule (use this for slide 3)

| Brief's rule | How it's handled |
|---|---|
| Public comments only | The official YouTube Data API can only read public videos. Manual copies come from public pages only. |
| No names or identifiers | The API returns the commenter's name, channel and photo, and the collector drops them before saving. `@mentions` become `@user`. Links become `[link]`. Emails and PH phone numbers are deleted. |
| Store only text, timestamp, reaction | `raw_comments.csv` holds only id, platform, video/post link, timestamp, likes, the group member who collected it, and the text. |
| No engagement | Everything is read-only. Nothing posts, likes or replies. |
| Sensitive topics: avoid personal stories | Comments over 500 characters are dropped (`--max-chars`), because long ones tend to be personal stories. During labeling, mark any personal story as `skip`. |
| Allowed methods, no bypassing | Uses the official API with its quota, and the brief allows manual copying. No scraping, no logins. |

## Known limitations (put these under "Challenges")

- **The lexicons are English-only.** That's why step 5 translates first. The
  translation itself can lose sarcasm and slang, and `lexicon_summary.txt` shows
  how often a comment's label changes after translation.
- **The translator is Google's free web endpoint, not the paid API.** It can
  slow down or refuse requests. If it does, wait and re-run step 5.
- **Lemmatization (WordNet) only works on English words.** Filipino words pass
  through unchanged. A few Filipino words that WordNet would mangle, such as
  "mas" becoming "ma", are protected.
- **The Filipino and Bisaya stopword and slang lists are hand-made** and are in
  `scripts/04_preprocess.py`. Add words you see often.
- **The test set is small (about 200 comments).** F1 differences smaller than
  about 0.03 are noise. `ml_results.txt` also reports 5-fold cross-validation
  for this reason.
