import re
from typing import List
from datetime import datetime

import nltk
from num2words import num2words
from dateutil import parser as date_parser

# Ensure sentence tokenizer
try:
    nltk.data.find("tokenizers/punkt")
except LookupError:
    nltk.download("punkt")


MAX_CHARS_PER_CHUNK = 220  # XTTS-safe


# -----------------------------
# NORMALIZATION MAPS
# -----------------------------

SYMBOL_MAP = {
    "@": " at ",
    "%": " percent ",
    "&": " and ",
    "$": " dollar ",
    "₹": " rupee ",
    "€": " euro ",
    "£": " pound ",
    "+": " plus ",
}

ABBREVIATIONS = {
    "w/": "with",
    "w/o": "without",
    "asap": "as soon as possible",
    "btw": "by the way",
    "idk": "i do not know",
    "imo": "in my opinion",
}


# -----------------------------
# BASIC NORMALIZATION
# -----------------------------

def normalize_symbols(text: str) -> str:
    for k, v in SYMBOL_MAP.items():
        text = text.replace(k, v)
    return text


def normalize_abbreviations(text: str) -> str:
    for k, v in ABBREVIATIONS.items():
        text = re.sub(rf"\b{k}\b", v, text, flags=re.IGNORECASE)
    return text


# -----------------------------
# DATE NORMALIZATION
# -----------------------------

def normalize_dates(text: str) -> str:
    """
    Handles:
    - 12/08/2025
    - 2025-12-08
    - 08-12-25
    """

    def repl(match):
        raw = match.group()
        try:
            dt = date_parser.parse(raw, dayfirst=True, fuzzy=False)
            return dt.strftime("%B %d %Y").lower()
        except Exception:
            return raw

    pattern = r"\b\d{1,4}[-/]\d{1,2}[-/]\d{1,4}\b"
    return re.sub(pattern, repl, text)


# -----------------------------
# TIME NORMALIZATION
# -----------------------------

def normalize_time(text: str) -> str:
    # 14:30 → fourteen thirty
    def repl_colon(match):
        h, m = int(match.group(1)), int(match.group(2))
        return f"{num2words(h)} {num2words(m)}"

    text = re.sub(r"\b(\d{1,2}):(\d{2})\b", repl_colon, text)

    # 8pm / 8 PM
    text = re.sub(
        r"\b(\d{1,2})\s?(am|pm)\b",
        lambda m: f"{num2words(int(m.group(1)))} {m.group(2).lower()}",
        text,
        flags=re.IGNORECASE,
    )

    return text


# -----------------------------
# NUMBER NORMALIZATION
# -----------------------------

def normalize_numbers(text: str) -> str:
    def repl(match):
        num = match.group()
        try:
            if "." in num:
                left, right = num.split(".")
                return f"{num2words(int(left))} point {num2words(int(right))}"
            return num2words(int(num))
        except Exception:
            return num

    return re.sub(r"\b\d+(\.\d+)?\b", repl, text)


# -----------------------------
# CHUNKING
# -----------------------------

def chunk_text(text: str) -> List[str]:
    sentences = nltk.sent_tokenize(text)
    chunks = []
    current = ""

    for sent in sentences:
        if len(current) + len(sent) <= MAX_CHARS_PER_CHUNK:
            current += " " + sent if current else sent
        else:
            chunks.append(current.strip())
            current = sent

    if current:
        chunks.append(current.strip())

    return chunks


# -----------------------------
# MAIN PIPELINE
# -----------------------------

def preprocess_text(text: str) -> List[str]:
    """
    Main in-memory text preprocessing pipeline.
    Returns list of XTTS-ready text chunks.
    """

    text = text.lower()
    text = normalize_symbols(text)
    text = normalize_abbreviations(text)
    text = normalize_dates(text)
    text = normalize_time(text)
    text = normalize_numbers(text)

    # Cleanup spacing
    text = re.sub(r"\s+", " ", text).strip()

    chunks = chunk_text(text)

    return chunks


# -----------------------------
# CLI TEST (OPTIONAL)
# -----------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser("XTTS in-memory text preprocessing")
    parser.add_argument("--text", required=True, help="Raw input text")
    args = parser.parse_args()

    chunks = preprocess_text(args.text)

    for i, c in enumerate(chunks):
        print(f"[{i}] {c}")
