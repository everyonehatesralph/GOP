"""Step 4 - preprocessing: cleaning, tokenization, stopword removal, lemmatization.

Reads outputs/raw_comments.csv and writes outputs/cleaned_comments.csv with one
column per stage, so you can screenshot each stage for the presentation:

  text          original comment (after privacy scrub)
  normalized    lowercased; links/@user removed; emoji -> words; "n't" -> " not";
                "grabeeee" -> "grabee"; "hahaha" -> "haha"
  tokens        split into words; punctuation and numbers dropped;
                Taglish/Bisaya texting spellings standardized (nmn -> naman)
  no_stopwords  English + Filipino + Bisaya filler words removed
                (negations like not/hindi/wala/dili are KEPT: they flip sentiment)
  clean_text    WordNet lemmatization (English words only: "bottles" -> "bottle")
                -> this column feeds TF-IDF in step 8

Usage:
    python scripts/04_preprocess.py
"""
from __future__ import annotations

import re
import sys

import emoji
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import TweetTokenizer

from common import CLEAN_CSV, LINK_TOKEN, RAW_CSV, USER_TOKEN, ensure_dirs, read_csv, write_csv

# Sentiment-bearing function words: never removed as stopwords.
NEGATIONS = {
    "not", "no", "nor", "never", "cannot",
    "hindi", "di", "wala", "walang", "wag", "huwag", "ayaw", "ayoko",   # Tagalog
    "dili", "walay", "dle",                                            # Bisaya
}

FILIPINO_STOPWORDS = {
    # Tagalog
    "ang", "ng", "sa", "mga", "na", "at", "ay", "si", "ni", "kay", "nang", "pa", "po", "opo",
    "ko", "mo", "niya", "nila", "namin", "natin", "ninyo", "nyo", "ka", "ako", "ikaw", "siya",
    "kami", "tayo", "kayo", "sila", "ito", "iyan", "iyon", "yan", "yun", "yung", "ung", "un",
    "dito", "diyan", "doon", "rito", "para", "naman", "lang", "din", "rin", "daw", "raw", "ba",
    "nga", "kasi", "kung", "kapag", "pag", "pero", "dahil", "may", "mayroon", "meron", "man",
    "pala", "ating", "aming", "kanila", "kanya", "akin", "amin", "atin", "inyo", "ano", "sino",
    "saan", "bakit", "paano", "kailan", "eh", "ha", "oh", "ah", "lng", "nmn", "ni", "niyo",
    "sya", "siya", "yon", "ganun", "ganon", "ganyan", "dun", "jan", "dyan",
    # Bisaya / Cebuano
    "og", "ug", "nimo", "namo", "nato", "ato", "amo", "ani", "ana", "adto", "diri", "dira",
    "didto", "unsa", "ngano", "asa", "kinsa", "pud", "pod", "sad", "ra", "bitaw", "diay",
    "kon", "tungod", "ning", "nang", "kani", "kana", "kadto", "mao", "unya", "lagi",
}

ENGLISH_STOPWORDS: set[str] = set()  # filled in main() after the NLTK download

# Texting spellings -> standard spelling (token level). Extend this as you find more.
SLANG = {
    "nmn": "naman", "nman": "naman", "lng": "lang", "kc": "kasi", "kse": "kasi", "ksi": "kasi",
    "tlga": "talaga", "tlg": "talaga", "sna": "sana", "wla": "wala", "wlang": "walang",
    "d2": "dito", "dn": "din", "rn": "rin", "pra": "para", "prang": "parang", "bka": "baka",
    "cguro": "siguro", "sguro": "siguro", "xa": "siya", "cya": "siya", "aq": "ako",
    "bsta": "basta", "dpat": "dapat", "grbe": "grabe", "kht": "kahit", "khit": "kahit",
    "brgy": "barangay", "bgy": "barangay", "govt": "government", "gov": "government",
    "pls": "please", "plz": "please", "u": "you", "ur": "your", "r": "are", "bcoz": "because",
    "coz": "because", "bc": "because", "ppl": "people", "pinas": "pilipinas", "pinoy": "filipino",
    "pinoys": "filipino", "jud": "gyud", "jd": "gyud", "gyd": "gyud", "kaau": "kaayo",
    "kau": "kaayo", "wag": "huwag", "di": "hindi",
}

# Filipino words that WordNet would wrongly "lemmatize" because the stripped form
# happens to be an English word. Tested against WordNet: "mas" -> "ma", "batas" -> "bata".
# The rest are -s words kept here as a safety net; add any new ones you spot.
PROTECTED = {"mas", "batas", "pilipinas", "bigas", "lakas", "labas", "linis", "malinis",
             "bukas", "wakas", "ubos", "agos", "taas", "dios", "kalinis", "pinas",
             "tapos", "lubos"}

TOKENIZER = TweetTokenizer(preserve_case=False, strip_handles=True)
LEMMATIZER = WordNetLemmatizer()
WORD_RE = re.compile(r"^[^\W\d_][\w]*$")  # starts with a letter (emoji words contain "_")


def normalize(text: str) -> str:
    t = str(text).replace("’", "'").replace("‘", "'")
    t = t.replace(LINK_TOKEN, " ").replace(USER_TOKEN, " ")
    t = re.sub(r"(?:https?://|www\.)\S+", " ", t)
    t = t.lower()
    t = re.sub(r"#(\w+)", r"\1", t)                              # #BawalMagkalat -> bawalmagkalat
    t = re.sub(r"(?<=[^\W\d_])-(?=[^\W\d_])", "", t)             # mag-ingat -> magingat (one word)
    t = emoji.demojize(t, delimiters=(" ", " "))                 # 😡 -> enraged_face
    t = re.sub(r"\bwon't\b", "will not", t)
    t = re.sub(r"\bcan't\b", "can not", t)
    t = re.sub(r"n't\b", " not", t)
    t = re.sub(r"'(?:s|re|m|ll|ve|d)\b", "", t)                  # people's -> people, it's -> it
    t = t.replace("'", " ")                                      # 'di -> di, 'yan -> yan
    t = re.sub(r"\b(?:ha){2,}h?\b|\b(?:ah){2,}\b", "haha", t)    # hahahaha -> haha
    t = re.sub(r"\b(?:he){2,}\b", "hehe", t)
    t = re.sub(r"(\w)\1{2,}", r"\1\1", t)                        # grabeeee -> grabee
    return re.sub(r"\s+", " ", t).strip()


def tokenize(normalized: str) -> list[str]:
    toks = [tok.strip("_") for tok in TOKENIZER.tokenize(normalized)]
    toks = [tok for tok in toks if len(tok) >= 2 and WORD_RE.match(tok)]
    return [SLANG.get(tok, tok) for tok in toks]


def remove_stopwords(tokens: list[str]) -> list[str]:
    stop = (ENGLISH_STOPWORDS | FILIPINO_STOPWORDS) - NEGATIONS
    return [tok for tok in tokens if tok not in stop]


def lemmatize(tokens: list[str]) -> list[str]:
    out = []
    for tok in tokens:
        if tok in PROTECTED or not tok.isascii() or "_" in tok:
            out.append(tok)
        else:
            out.append(LEMMATIZER.lemmatize(LEMMATIZER.lemmatize(tok, "n"), "v"))
    return out


def main() -> None:
    for pkg in ("stopwords", "wordnet", "omw-1.4"):
        nltk.download(pkg, quiet=True)
    english = set(stopwords.words("english"))
    # NLTK's list contains negations and their contractions; keep those.
    english -= {w for w in english if w.endswith("n't") or w.endswith("n") and w + "'t" in english}
    english -= NEGATIONS
    ENGLISH_STOPWORDS.update(english)

    ensure_dirs()
    if not RAW_CSV.exists():
        sys.exit("outputs/raw_comments.csv not found. Run 03_build_raw.py first.")
    df = read_csv(RAW_CSV)[["id", "text"]]

    df["normalized"] = df["text"].map(normalize)
    tokens = df["normalized"].map(tokenize)
    no_stop = tokens.map(remove_stopwords)
    lemmas = no_stop.map(lemmatize)
    df["tokens"] = tokens.map(" ".join)
    df["no_stopwords"] = no_stop.map(" ".join)
    df["clean_text"] = lemmas.map(" ".join)
    df["n_tokens"] = lemmas.map(len)
    write_csv(df, CLEAN_CSV)

    n_tok = tokens.map(len).sum()
    n_kept = no_stop.map(len).sum()
    empty = int((df["n_tokens"] == 0).sum())
    print(f"{len(df)} comments | {n_tok:,} tokens -> {n_kept:,} after stopword removal "
          f"({100 * (1 - n_kept / max(n_tok, 1)):.0f}% removed)")
    if empty:
        print(f"{empty} comments have no words left (pure emoji/fillers); ML will skip them, lexicons still score them.")
    print("\nExample:")
    ex = df[df["n_tokens"] >= 4].head(1)
    if not ex.empty:
        for col in ("text", "normalized", "tokens", "no_stopwords", "clean_text"):
            print(f"  {col:<13} {ex.iloc[0][col]}")
    print(f"\nSaved -> {CLEAN_CSV}")


if __name__ == "__main__":
    main()
