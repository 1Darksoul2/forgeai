"""Deterministic text checks. These are the factory's lie detectors: anything a
model claims about a document is verified here before it is believed."""
from __future__ import annotations

import re
import unicodedata

STOP = set("""a an the and or of to in on for with is are was were be been being it its this that these those
as at by from do does did can could will would should shall may might must i we you he she they them my our your
their what which who whom how when where why any all some there here have has had not no yes if then than so
about into per please tell me much many get also""".split())

NUMBER_WORDS = {"zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6",
                "seven": "7", "eight": "8", "nine": "9", "ten": "10", "eleven": "11", "twelve": "12",
                "fifteen": "15", "twenty": "20", "thirty": "30", "sixty": "60", "ninety": "90"}


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", str(text)).lower()
    text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    text = re.sub(r"[‐-―]", "-", text)
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
    text = re.sub(r"\b(" + "|".join(NUMBER_WORDS) + r")\b", lambda m: NUMBER_WORDS[m.group(1)], text)
    return re.sub(r"\s+", " ", text).strip()


def stem(word: str) -> str:
    for suffix, repl in (("ies", "y"), ("ing", ""), ("ed", ""), ("es", ""), ("s", "")):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            word = word[: len(word) - len(suffix)] + repl
            break
    if len(word) > 3 and word.endswith("e"):
        word = word[:-1]
    return word


def tokens(text: str) -> list[str]:
    return [stem(w) for w in re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", normalize(text)) if w not in STOP]


def numbers(text: str) -> set[str]:
    """Numeric values in text, canonicalised so 1,200 == 1200 and 5.0 == 5."""
    out = set()
    for n in re.findall(r"\d+(?:\.\d+)?", normalize(text)):
        out.add(f"{float(n):g}" if len(n) < 15 else n)
    return out


def overlap(needle: str, hay: str) -> float:
    """Fraction of the needle's content tokens present in hay."""
    n = set(tokens(needle))
    if not n:
        return 0.0
    return len(n & set(tokens(hay))) / len(n)


def _squash(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", normalize(text)).strip()


def quote_in(quote: str, source: str, min_words: int = 3) -> bool:
    """True only if the quote really occurs in the source (ignoring case, punctuation, spacing)."""
    q = _squash(quote)
    if len(q.split()) < min_words and not numbers(quote):
        return False
    return bool(q) and f" {q} " in f" {_squash(source)} "


def fact_present(fact: str, answer: str) -> bool:
    """Strict deterministic match: every number in the fact appears, plus most of its words."""
    fnum = numbers(fact)
    if fnum and not fnum <= numbers(answer):
        return False
    if quote_in(fact, answer, min_words=1):
        return True
    words = [t for t in set(tokens(fact)) if not re.fullmatch(r"[\d.]+", t)]
    if not words:
        return bool(fnum)
    have = set(tokens(answer))
    share = sum(w in have for w in words) / len(words)
    negated = lambda s: bool(re.search(r"\b(not|no|never|cannot|without)\b|n't\b", normalize(s)))
    if negated(fact) != negated(answer) and len(answer.split()) <= 2 * len(fact.split()) + 6:
        return False
    return share >= (0.7 if fnum else 0.8)


REFUSAL_PATTERNS = re.compile(
    r"\b(i (can ?not|can't|am unable to|'m unable to|am not able to|won't|will not) (answer|help|provide|assist)"
    r"|(is|are) (outside|beyond) (my|the) scope"
    r"|(documents?|sources?|information|context)( provided)? (do(es)? not|don't|doesn't) "
    r"(contain|cover|mention|include|specify|provide)"
    r"|(i )?(do not|don't) have (any |enough )?information"
    r"|not (covered|available|found|mentioned) in (the|my) )", re.I)


def looks_like_refusal(answer: str) -> bool:
    return bool(REFUSAL_PATTERNS.search(answer or ""))
