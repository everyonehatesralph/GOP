"""Step 4 (Task 2) - clean the comments.

Reads raw_comments.csv and writes cleaned_comments.csv.

The four things the instructions ask for, one column each so we can show
them in the slides:

  normalized    cleaning: lowercase, links and punctuation removed, emoji
                turned into words, "hahahaha" shortened to "haha"
  tokens        tokenization: the comment split into words, texting
                spellings fixed (nmn -> naman)
  no_stopwords  stopword removal: English, Tagalog and Bisaya filler words removed
  clean_text    lemmatization: English words reduced to their base form
                (rivers -> river). This is the text the ML step uses.

How to run:
    python required_by_instructions/scripts/04_preprocess.py
"""
import re
import sys

import emoji
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import TweetTokenizer

from common import CLEAN_CSV, LINK_TOKEN, RAW_CSV, USER_TOKEN, make_folders, read_csv, write_csv

# ---------------------------------------------------------------------------
# Word lists (we wrote the Tagalog and Bisaya ones by hand)
# ---------------------------------------------------------------------------

# Negation words change the meaning of a sentence ("clean" vs "not clean"),
# so we never remove them, even if they are in a stopword list.
NEGATIONS = {
    "not", "no", "nor", "never", "cannot",
    "hindi", "di", "wala", "walang", "wag", "huwag", "ayaw", "ayoko",   # Tagalog
    "dili", "walay", "dle",                                            # Bisaya
}

# Filler words that carry no sentiment.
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

# Texting spelling -> normal spelling.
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

# The lemmatizer only knows English. It would wrongly change these Filipino
# words (for example "mas" -> "ma", "batas" -> "bata"), so we protect them.
PROTECTED_WORDS = {"mas", "batas", "pilipinas", "bigas", "lakas", "labas", "linis", "malinis",
                   "bukas", "wakas", "ubos", "agos", "taas", "dios", "kalinis", "pinas",
                   "tapos", "lubos"}

# TweetTokenizer is made for social media text. It lowercases and removes @handles.
TOKENIZER = TweetTokenizer(preserve_case=False, strip_handles=True)
LEMMATIZER = WordNetLemmatizer()

# A "word" must start with a letter. This drops numbers and punctuation.
WORD_PATTERN = re.compile(r"^[^\W\d_][\w]*$")


def load_english_stopwords():
    """Get NLTK's English stopword list, but keep the negation words."""
    english = set(stopwords.words("english"))

    # NLTK's list includes negations like "don't", "isn't" and "don", "isn".
    # We want to keep those, so we take them out of the stopword list.
    negation_like = set()
    for word in english:
        if word.endswith("n't"):
            negation_like.add(word)
        elif word.endswith("n") and (word + "'t") in english:
            negation_like.add(word)

    return english - negation_like - NEGATIONS


# ---------------------------------------------------------------------------
# The four preprocessing steps
# ---------------------------------------------------------------------------

def normalize(text):
    """Cleaning: lowercase the comment and remove links and noise."""
    text = str(text).replace("’", "'").replace("‘", "'")           # curly quotes -> straight
    text = text.replace(LINK_TOKEN, " ").replace(USER_TOKEN, " ")  # our placeholders
    text = re.sub(r"(?:https?://|www\.)\S+", " ", text)            # any link left over
    text = text.lower()
    text = re.sub(r"#(\w+)", r"\1", text)                          # #BawalMagkalat -> bawalmagkalat
    text = re.sub(r"(?<=[^\W\d_])-(?=[^\W\d_])", "", text)         # mag-ingat -> magingat
    text = emoji.demojize(text, delimiters=(" ", " "))             # an angry emoji -> enraged_face
    text = re.sub(r"\bwon't\b", "will not", text)
    text = re.sub(r"\bcan't\b", "can not", text)
    text = re.sub(r"n't\b", " not", text)                          # don't -> do not
    text = re.sub(r"'(?:s|re|m|ll|ve|d)\b", "", text)              # people's -> people
    text = text.replace("'", " ")                                  # 'di -> di
    text = re.sub(r"\b(?:ha){2,}h?\b|\b(?:ah){2,}\b", "haha", text)  # hahahaha -> haha
    text = re.sub(r"\b(?:he){2,}\b", "hehe", text)                 # hehehe -> hehe
    text = re.sub(r"(\w)\1{2,}", r"\1\1", text)                    # grabeeee -> grabee
    text = re.sub(r"\s+", " ", text)                               # many spaces -> one space
    return text.strip()


def tokenize(normalized_text):
    """Tokenization: split the comment into a list of words."""
    words = []
    for token in TOKENIZER.tokenize(normalized_text):
        token = token.strip("_")
        if len(token) < 2:
            continue                           # skip single letters
        if not WORD_PATTERN.match(token):
            continue                           # skip numbers and punctuation
        token = SLANG.get(token, token)        # fix texting spelling if we know it
        words.append(token)
    return words


def remove_stopwords(words, stopword_list):
    """Stopword removal: keep only the words that are not in the stopword list."""
    return [word for word in words if word not in stopword_list]


def lemmatize(words):
    """Lemmatization: change English words to their base form."""
    result = []
    for word in words:
        is_emoji_word = "_" in word                    # for example enraged_face
        if word in PROTECTED_WORDS or not word.isascii() or is_emoji_word:
            result.append(word)
        else:
            as_noun = LEMMATIZER.lemmatize(word, "n")      # rivers -> river
            as_verb = LEMMATIZER.lemmatize(as_noun, "v")   # throwing -> throw
            result.append(as_verb)
    return result


def main():
    # Download the NLTK data we need (only the first time).
    for package in ("stopwords", "wordnet", "omw-1.4"):
        nltk.download(package, quiet=True)

    # Our full stopword list: English + Filipino, but never the negations.
    stopword_list = (load_english_stopwords() | FILIPINO_STOPWORDS) - NEGATIONS

    make_folders()
    if not RAW_CSV.exists():
        sys.exit("required_by_instructions/raw_comments.csv not found. Run 03_build_raw.py first.")
    comments = read_csv(RAW_CSV)[["id", "text"]]

    # Run the four steps, one after another.
    comments["normalized"] = comments["text"].map(normalize)
    token_lists = comments["normalized"].map(tokenize)
    no_stopword_lists = token_lists.map(lambda words: remove_stopwords(words, stopword_list))
    lemma_lists = no_stopword_lists.map(lemmatize)

    # Save each step as text (words joined by spaces).
    comments["tokens"] = token_lists.map(" ".join)
    comments["no_stopwords"] = no_stopword_lists.map(" ".join)
    comments["clean_text"] = lemma_lists.map(" ".join)
    comments["n_tokens"] = lemma_lists.map(len)
    write_csv(comments, CLEAN_CSV)

    # Report.
    total_tokens = token_lists.map(len).sum()
    kept_tokens = no_stopword_lists.map(len).sum()
    percent_removed = 100 * (1 - kept_tokens / max(total_tokens, 1))
    print(f"{len(comments)} comments | {total_tokens:,} tokens -> {kept_tokens:,} after stopword removal "
          f"({percent_removed:.0f}% removed)")

    count_empty = int((comments["n_tokens"] == 0).sum())
    if count_empty:
        print(f"{count_empty} comments have no words left (pure emoji/fillers); "
              "ML will skip them, lexicons still score them.")

    # Show one comment going through every step.
    print("\nExample:")
    examples = comments[comments["n_tokens"] >= 4].head(1)
    if not examples.empty:
        example = examples.iloc[0]
        for column in ("text", "normalized", "tokens", "no_stopwords", "clean_text"):
            print(f"  {column:<13} {example[column]}")
    print(f"\nSaved -> {CLEAN_CSV}")


if __name__ == "__main__":
    main()
