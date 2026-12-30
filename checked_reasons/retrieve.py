"""Passages for long inputs.

An input of config.WHOLE_INPUT_MAX_CHARS characters or fewer is always shown whole and counts as one window; this
module only changes what a role sees of a longer input.

A long text is cut into chunks of config.CHUNK_CHARS characters, each starting config.CHUNK_CHARS minus
config.CHUNK_OVERLAP characters after the previous one (the last chunk ends at the end of the text). Every chunk
is scored against a field's query terms. Chunks are ranked by (-score, index), so a tie goes to the earliest
chunk, and the top config.RETRIEVE_K chunks are picked, a chunk being skipped when it lies within
config.RETRIEVE_MIN_GAP chunks of one picked before it. Each picked chunk gives one passage: a single span of
the raw text from the start of the chunk before it to the end of the chunk after it, at most
config.PASSAGE_WIDTH characters, so a passage is always a verbatim slice of the input and never repeats a chunk
overlap. A passage picked later is trimmed so that no two passages share a character, and every passage edge
is moved inward to the nearest space (or ideograph) within EDGE_SNAP_CHARS characters, so no passage begins or
ends inside a word or a number.

Score of a chunk: the sum, over the distinct query terms the chunk contains, of log(1 + T / (1 + c)), where T is
the number of query terms and c the number of times the term occurs in the query. A term the query repeats
therefore weighs less than a term it names once, and each term counts once per chunk however often the chunk
uses it.

Tokens: Unicode words of the NFKC-normalized, case-folded text (maximal runs of letters, marks and digits of
any script; any other character ends a word, while invisible format characters such as a zero-width space or a
soft hyphen are dropped), at least MIN_TOKEN_CHARS characters long, minus STOP_WORDS, a list of English
function words. CJK ideographs and hiragana count as one-character words each, as the Unicode
word-boundary rules treat them, so text written without spaces still gives tokens.
"""
from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from typing import Sequence

from . import config
from .types import BadFormat, Error, FieldSpec

MIN_TOKEN_CHARS = 3        # shorter words are not query terms (one-character ideograph words excepted)
EDGE_SNAP_CHARS = 40       # how far a passage edge may move inward to reach a space
PASSAGE_SEPARATOR = "\n[...]\n"   # between the separate spans of a passage built for several fields

# English function words only: articles, pronouns, prepositions, conjunctions, auxiliaries and a few adverbs.
# No content word of any subject is on it. Words shorter than MIN_TOKEN_CHARS are dropped anyway.
STOP_WORDS: frozenset[str] = frozenset("""
    the and but nor yet not for with without from into onto upon over under about above below after before
    between among through during until against within along across behind beyond toward towards around
    than then also too very just only even such same own other others another each every both either neither
    all any some more most less much many few this that these those there here thus
    which what who whom whose when where why how whether while because since unless although though
    its his her hers him she they them their theirs our ours you your yours one ones itself
    are was were been being has have had having does did doing done can could may might must shall should
    will would per via off out
""".split())

# Code points that are one word each (CJK ideographs and their extensions, compatibility ideographs, hiragana).
_SINGLE_WORD_RANGES: tuple[tuple[int, int], ...] = (
    (0x3040, 0x309F),     # hiragana
    (0x3400, 0x4DBF),     # CJK extension A
    (0x4E00, 0x9FFF),     # CJK unified ideographs
    (0xF900, 0xFAFF),     # CJK compatibility ideographs
    (0x20000, 0x3134F),   # CJK extensions B to G
)

_NAME_PARTS = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")


def _single_word(ch: str) -> bool:
    cp = ord(ch)
    return any(lo <= cp <= hi for lo, hi in _SINGLE_WORD_RANGES)


def _word_char(ch: str) -> bool:
    return unicodedata.category(ch)[0] in "LMN"


def tokens(text: str) -> list[str]:
    """Unicode word tokens of the normalized text, in order, stop words and short words removed."""
    s = unicodedata.normalize("NFKC", text or "").casefold()
    out: list[str] = []
    run: list[str] = []

    def flush() -> None:
        if run:
            word = "".join(run)
            run.clear()
            if len(word) >= MIN_TOKEN_CHARS and word not in STOP_WORDS:
                out.append(word)

    for ch in s:
        if unicodedata.category(ch) == "Cf":       # zero-width characters and soft hyphens join, never split
            continue
        if _single_word(ch):
            flush()
            out.append(ch)
        elif _word_char(ch):
            run.append(ch)
        else:
            flush()
    flush()
    return out


def chunks(text: str) -> list[tuple[int, int]]:
    """(start, end) character offsets of the chunks of the raw text. A text no longer than one chunk is one
    chunk; an empty text has none."""
    n = len(text or "")
    if n == 0:
        return []
    size = int(config.CHUNK_CHARS)
    step = size - int(config.CHUNK_OVERLAP)
    if size <= 0 or step <= 0:
        raise ValueError("CHUNK_CHARS must be positive and larger than CHUNK_OVERLAP")
    out: list[tuple[int, int]] = []
    start = 0
    while True:
        end = min(start + size, n)
        out.append((start, end))
        if end >= n:
            return out
        start += step


def _name_words(name: str) -> str:
    """A field name as words: "customerRating" gives "customer Rating", "unit_price" gives "unit price"."""
    return _NAME_PARTS.sub(" ", name).replace("_", " ")


def _peer_text(peer: object) -> str:
    if isinstance(peer, (Error, BadFormat)):
        return ""
    if isinstance(peer, (list, tuple)):
        return " ".join(str(p) for p in peer if not isinstance(p, (Error, BadFormat)))
    return str(peer or "")


def query_terms(spec: FieldSpec, peers: Sequence[object] = ()) -> list[str]:
    """Terms from the field's label, definition, name and queries, plus the first config.QUERY_PEER_TOKENS
    tokens of each of up to config.QUERY_PEERS non-empty peer values (critic passages only; the second read
    passes no peers, so its passages depend on the spec alone). Repeats are kept: they lower a term's weight."""
    terms = tokens(spec.label) + tokens(spec.definition) + tokens(_name_words(spec.name))
    for q in spec.queries:
        terms += tokens(q)
    texts = [t for t in (_peer_text(p) for p in peers) if t.strip()]
    for text in texts[: int(config.QUERY_PEERS)]:
        terms += tokens(text)[: int(config.QUERY_PEER_TOKENS)]
    return terms


def _weights(terms: Sequence[str]) -> dict[str, float]:
    counts = Counter(terms)
    total = sum(counts.values()) or 1
    return {t: math.log(1 + total / (1 + c)) for t, c in counts.items()}


def chunk_scores(text: str, terms: Sequence[str]) -> list[float]:
    """Score of every chunk of `text` (in chunk order). Summed in query order, so equal term sets give equal
    scores on every run."""
    weights = _weights(terms)
    out: list[float] = []
    for start, end in chunks(text):
        present = set(tokens(text[start:end]))
        out.append(sum(w for t, w in weights.items() if t in present))
    return out


def ranked_chunks(text: str, terms: Sequence[str]) -> list[int]:
    """Chunk indices from best to worst, by (-score, index): a tie goes to the earliest chunk."""
    scores = chunk_scores(text, terms)
    return sorted(range(len(scores)), key=lambda i: (-scores[i], i))


def _picked(order: Sequence[int], k: int) -> list[int]:
    gap = int(config.RETRIEVE_MIN_GAP)
    picked: list[int] = []
    for i in order:
        if len(picked) >= k:
            break
        if all(abs(i - j) > gap for j in picked):
            picked.append(i)
    return picked


def _span(cs: Sequence[tuple[int, int]], i: int) -> tuple[int, int]:
    """One span of the raw text from the start of chunk i - 1 to the end of chunk i + 1, capped at
    config.PASSAGE_WIDTH around the center of chunk i."""
    start = cs[max(0, i - 1)][0]
    end = cs[min(len(cs) - 1, i + 1)][1]
    width = int(config.PASSAGE_WIDTH)
    if width > 0 and end - start > width:
        center = (cs[i][0] + cs[i][1]) // 2
        start = max(start, min(center - width // 2, end - width))
        end = start + width
    return start, end


def _uncovered(start: int, end: int, taken: Sequence[tuple[int, int]]) -> tuple[int, int]:
    """The longest part of [start, end) that no span in `taken` covers (the earliest on a tie)."""
    pieces = [(start, end)]
    for ts, te in taken:
        nxt: list[tuple[int, int]] = []
        for s, e in pieces:
            if te <= s or ts >= e:
                nxt.append((s, e))
                continue
            if s < ts:
                nxt.append((s, ts))
            if te < e:
                nxt.append((te, e))
        pieces = nxt
    if not pieces:
        return start, start
    return max(pieces, key=lambda p: (p[1] - p[0], -p[0]))


def _boundary(text: str, i: int) -> bool:
    if i <= 0 or i >= len(text):
        return True
    a, b = text[i - 1], text[i]
    return a.isspace() or b.isspace() or _single_word(a) or _single_word(b)


def _snap(text: str, start: int, end: int) -> tuple[int, int]:
    """Move both edges inward to a boundary (at most EDGE_SNAP_CHARS), then past surrounding spaces."""
    s, e = start, end
    j = s
    while j < e and j - s <= EDGE_SNAP_CHARS and not _boundary(text, j):
        j += 1
    if j < e and _boundary(text, j):
        s = j
    j = e
    while j > s and e - j <= EDGE_SNAP_CHARS and not _boundary(text, j):
        j -= 1
    if j > s and _boundary(text, j):
        e = j
    while s < e and text[s].isspace():
        s += 1
    while e > s and text[e - 1].isspace():
        e -= 1
    return (s, e) if e > s else (start, end)


def ranked_spans(text: str, terms: Sequence[str], k: int | None = None) -> list[tuple[int, int]]:
    """(start, end) offsets of the passages of `text` for `terms`, best first, no two sharing a character. A
    short text (config.WHOLE_INPUT_MAX_CHARS or fewer characters) is one span, the whole text; an empty text has
    none. `k` defaults to config.RETRIEVE_K."""
    text = text or ""
    if not text:
        return []
    if len(text) <= int(config.WHOLE_INPUT_MAX_CHARS):
        return [(0, len(text))]
    k = int(config.RETRIEVE_K if k is None else k)
    cs = chunks(text)
    spans: list[tuple[int, int]] = []
    for i in _picked(ranked_chunks(text, terms), k):
        s, e = _uncovered(*_span(cs, i), spans)
        if e <= s:
            continue
        s, e = _snap(text, s, e)
        spans.append((s, e))
    return spans


def ranked_passages(text: str, terms: Sequence[str], k: int | None = None) -> list[str]:
    """The passage texts of ranked_spans(), best first: [text] for a short text, [] for an empty one."""
    return [text[s:e] for s, e in ranked_spans(text, terms, k)]


def ranked_passage(text: str, terms: Sequence[str]) -> str:
    """The field's ranked passage text for a long input (the whole text when it is short; "" when empty)."""
    spans = ranked_spans(text, terms, k=1)
    return text[spans[0][0]:spans[0][1]] if spans else ""


def field_passage(text: str, spec: FieldSpec, peers: Sequence[object] = ()) -> str:
    """ranked_passage() with the field's query terms (and peers, for critic passages)."""
    return ranked_passage(text, query_terms(spec, peers))


def window_count(text: str, terms: Sequence[str] = ()) -> int:
    """How many separate windows the input has for these terms, at most config.RETRIEVE_K: 1 for inputs up to
    config.WHOLE_INPUT_MAX_CHARS, 0 for an empty one. The contradiction check runs only with 2 or more. A long
    input can also have one window, when no chunk lies more than config.RETRIEVE_MIN_GAP chunks from its best
    chunk (with the default settings: a text of four chunks whose best chunk is the second or third, or of five
    chunks whose best chunk is the third, so at most 3,300 characters). With no terms every chunk ties, so the
    count is what the text's length allows."""
    return len(ranked_spans(text, terms, k=config.RETRIEVE_K))


def second_window(text: str, terms: Sequence[str]) -> str | None:
    """The second separate passage for these terms, or None when the input has only one window (every input up
    to config.WHOLE_INPUT_MAX_CHARS)."""
    passages = ranked_passages(text, terms, k=max(2, int(config.RETRIEVE_K)))
    return passages[1] if len(passages) > 1 else None


def union_spans(text: str, term_lists: Sequence[Sequence[str]]) -> list[tuple[int, int]]:
    """The best span of each term list, merged where they overlap or touch, in text order (one read of several
    fields sees each field's best passage once). The whole text when it is short."""
    text = text or ""
    if not text:
        return []
    if len(text) <= int(config.WHOLE_INPUT_MAX_CHARS):
        return [(0, len(text))]
    lists = list(term_lists) or [()]
    spans = sorted({ranked_spans(text, terms, k=1)[0] for terms in lists})
    merged: list[tuple[int, int]] = []
    for s, e in spans:
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return merged


def union_passage(text: str, term_lists: Sequence[Sequence[str]]) -> str:
    """The text of union_spans(), separate spans joined by PASSAGE_SEPARATOR (the whole text when it is short)."""
    return PASSAGE_SEPARATOR.join(text[s:e] for s, e in union_spans(text, term_lists))


__all__ = [
    "MIN_TOKEN_CHARS", "EDGE_SNAP_CHARS", "PASSAGE_SEPARATOR", "STOP_WORDS", "tokens", "chunks", "query_terms",
    "chunk_scores", "ranked_chunks", "ranked_spans", "ranked_passages", "ranked_passage", "field_passage",
    "window_count", "second_window", "union_spans", "union_passage",
]
