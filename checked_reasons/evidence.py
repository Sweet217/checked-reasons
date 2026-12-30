"""Evidence primitives shared by every role.

One normalizer, one presence test, one snap, one number parser, one quote check and one typed comparison, so the
task parser, the critic, the second read, re-verification and the scorers can never disagree about what a value is
or whether the input holds it.

Conventions:

* Every comparison runs on `N(text)`: NFKC, case folded, typographic quotes, dashes and ellipsis folded to ASCII,
  zero-width characters and soft hyphens removed, whitespace collapsed.
* A "word character" is a regex `\\w` character: Unicode letters and digits, and the underscore. So
  "card_payment" is one word, and a label written with spaces instead of underscores is a different string.
* "Word bounded" means: when the needle starts (ends) with a word character, the character before (after) the
  match must not be one. A needle that starts or ends with punctuation ("reverted_card_payment?") needs no
  boundary on that side.
* Numbers follow the Task's parse profile (`spec.number_format`); aliases come from `spec.aliases` (canonical value
  to spelling variants) and from each Choice's aliases.
* Settings are read as `config.NAME` at call time, so conditions and tests can override them.
"""
from __future__ import annotations

import functools
import math
import re
import unicodedata
from decimal import Decimal
from typing import Sequence

from . import config
from .types import BadFormat, Choice, Error, FieldSpec, NumberFormat, Value

# --------------------------------------------------------------------------- normalization

# Characters folded to ASCII before and after NFKC (NFKC splits some of them, such as the double prime, into two
# characters, so the fold runs first; it runs again for characters NFKC produces, such as U+2010).
_FOLD = str.maketrans({
    # single quotes and apostrophes
    "\u2018": "'", "\u2019": "'", "\u201a": "'", "\u201b": "'", "\u2032": "'", "\u2035": "'",
    "\u02bc": "'", "\u2039": "'", "\u203a": "'",
    # double quotes
    "\u201c": '"', "\u201d": '"', "\u201e": '"', "\u201f": '"', "\u2033": '"', "\u2036": '"',
    "\u00ab": '"', "\u00bb": '"',
    # hyphens, dashes and the minus sign
    "\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-", "\u2014": "-", "\u2015": "-",
    "\u2043": "-", "\u2212": "-", "\u2e3a": "-", "\u2e3b": "-", "\ufe58": "-", "\ufe63": "-", "\uff0d": "-",
    # ellipsis
    "\u2026": "...", "\u22ef": "...",
    # invisible characters: zero-width space, joiners, word joiner, byte order mark, soft hyphen
    "\u200b": None, "\u200c": None, "\u200d": None, "\u2060": None, "\ufeff": None, "\u00ad": None,
})

_WORD_CHAR = re.compile(r"\w")
_WORDS = re.compile(r"\w+")
_NON_WORD_RUN = re.compile(r"[^\w]+")

# Function words left out of the token sets that same() compares (generic English function words only).
FUNCTION_WORDS: frozenset[str] = frozenset({
    "a", "an", "the", "and", "or", "but", "nor", "of", "to", "in", "on", "at", "by", "for", "with", "from",
    "into", "onto", "as", "that", "this", "these", "those", "it", "its", "is", "are", "was", "were", "be",
    "been", "being", "which", "who", "whom", "whose", "their", "there", "than", "then",
})

# The stem step of snap(): the answer and a choice share their first STEM_CHARS characters.
STEM_CHARS = 5


@functools.lru_cache(maxsize=4096)
def N(text: str) -> str:
    """Normalize: NFKC, casefold, typographic quotes, dashes and ellipsis folded to ASCII, whitespace collapsed.

    Zero-width characters and soft hyphens are removed (they would otherwise split a word in two)."""
    if not text:
        return ""
    s = str(text).translate(_FOLD)
    s = unicodedata.normalize("NFKC", s).translate(_FOLD)
    s = s.casefold()
    return " ".join(s.split())


def _is_word_char(ch: str) -> bool:
    return bool(_WORD_CHAR.match(ch))


def words(text: str) -> list[str]:
    """Unicode word tokens of N(text) (runs of word characters; the underscore counts as one)."""
    return _WORDS.findall(N(text))


@functools.lru_cache(maxsize=1024)
def _word_set(normalized: str) -> frozenset[str]:
    return frozenset(_WORDS.findall(normalized))


def word_count(text: str) -> int:
    """Number of words as the max_words limits count them: whitespace-separated pieces of N(text) that hold at
    least one word character ("U.S." and "well-known" are one word each; a lone "-" is none)."""
    return sum(1 for piece in N(text).split() if _WORD_CHAR.search(piece))


def _find_bounded(h: str, n: str) -> list[tuple[int, int]]:
    """Every word-bounded occurrence (start, end) of the normalized needle n in the normalized haystack h."""
    if not n:
        return []
    need_pre = _is_word_char(n[0])
    need_post = _is_word_char(n[-1])
    out: list[tuple[int, int]] = []
    i = h.find(n)
    while i >= 0:
        j = i + len(n)
        ok_pre = not need_pre or i == 0 or not _is_word_char(h[i - 1])
        ok_post = not need_post or j == len(h) or not _is_word_char(h[j])
        if ok_pre and ok_post:
            out.append((i, j))
        i = h.find(n, i + 1)
    return out


def contains(haystack: str, needle: str) -> bool:
    """Whole N(needle) found in N(haystack) with word boundaries at both ends ("ish" is not in "English", "usa"
    is not in "usage"). An empty needle is never contained."""
    n = N(needle)
    if not n:
        return False
    return bool(_find_bounded(N(haystack), n))


def _quote_core(quote: str) -> str:
    """N(quote) without the marks a judge may put around a quote: matching quote marks (or backticks) around the
    whole quote, nested pairs included, and an ellipsis at either end. Only the ends are stripped, so the core
    is always a piece of the quote as written; nothing inside the quote is dropped."""
    q = N(quote)
    while True:
        before = q
        q = q.strip()
        if q.startswith("..."):
            q = q[3:]
        if q.endswith("..."):
            q = q[:-3]
        q = q.strip()
        if len(q) >= 2 and q[0] == q[-1] and q[0] in "\"'`":
            q = q[1:-1]
        if q == before:
            return q


def quote_found(quote: str, shown: str) -> bool:
    """A critic quote counts as found only when non-empty and contained whole, word bounded, in the shown text.

    The quote is normalized like the text; quote marks around the whole quote and an ellipsis at either end
    are not part of it. A quote with no word character (empty, "...", '""') is never found. The
    word limit of a quote (config.QUOTE_MAX_WORDS) is the critic's check, not this one."""
    if not isinstance(quote, str) or isinstance(quote, Error):
        return False
    core = _quote_core(quote)
    if not core or not _WORD_CHAR.search(core):
        return False
    return bool(_find_bounded(N(shown), core))


# --------------------------------------------------------------------------- aliases

def _variants(variants) -> tuple[str, ...]:
    """Spelling variants as a tuple of strings. A bare string is one variant, never a sequence of characters
    (read as characters, "city center" would make "c" a variant of its canonical value)."""
    if isinstance(variants, str):
        return (variants,)
    return tuple(str(v) for v in variants or ())


def _alias_key(spec: FieldSpec) -> tuple:
    """A hashable summary of a field's alias tables: (field aliases, choice aliases)."""
    field_aliases = tuple(sorted((str(canon), _variants(variants))
                                 for canon, variants in (spec.aliases or {}).items()))
    choice_aliases = tuple((c.value, _variants(c.aliases)) for c in spec.choices if c.aliases)
    return field_aliases, choice_aliases


@functools.lru_cache(maxsize=256)
def _alias_table(key: tuple) -> tuple[re.Pattern | None, dict[str, tuple[str, bool]]]:
    """The substitution regex and the map normalized form -> (canonical value, is a variant) for one field.

    Field aliases come first, then choice aliases; a variant already defined keeps its first canonical value.
    Canonical values map to themselves, so a variant inside its own canonical value ("coffee" inside "coffee
    shop") is never replaced. Longer forms are tried first."""
    field_aliases, choice_aliases = key
    table: dict[str, tuple[str, bool]] = {}
    for canon, variants in tuple(field_aliases) + tuple(choice_aliases):
        nc = N(canon)
        for variant in variants:
            nv = N(variant)
            if nv and nv != nc and nv not in table:
                table[nv] = (canon, True)
    if not table:
        return None, {}
    for canon, _ in tuple(field_aliases) + tuple(choice_aliases):
        nc = N(canon)
        if nc and nc not in table:
            table[nc] = (canon, False)
    parts = []
    for form in sorted(table, key=len, reverse=True):
        pre = r"(?<!\w)" if _is_word_char(form[0]) else ""
        post = r"(?!\w)" if _is_word_char(form[-1]) else ""
        parts.append(pre + re.escape(form) + post)
    return re.compile("|".join(parts)), table


def apply_aliases(text: str, spec: FieldSpec) -> str:
    """Replace a spelling variant by its canonical value (field aliases, then choice aliases); else unchanged.

    When the whole text is a variant, the result is the canonical value as the spec writes it ("city center" ->
    "city centre"). When a variant occurs inside a longer text, the result is N(text) with every word-bounded
    variant replaced by its canonical value. A text that holds no variant is returned as it was."""
    if not text or isinstance(text, (Error, BadFormat)):
        return text
    pattern, table = _alias_table(_alias_key(spec))
    if pattern is None:
        return text
    nt = N(text)
    replaced = False

    def _sub(m: re.Match) -> str:
        nonlocal replaced
        canon, is_variant = table[m.group(0)]
        if is_variant:
            replaced = True
            return canon
        return m.group(0)

    out = pattern.sub(_sub, nt)
    return out if replaced else text


# --------------------------------------------------------------------------- snap

def _choices(spec: FieldSpec) -> tuple[Choice, ...]:
    """The field's declared choices; a boolean field that declares none has yes and no."""
    if spec.choices:
        return tuple(spec.choices)
    if spec.value_type == "boolean":
        return (Choice("yes"), Choice("no"))
    return ()


def _loose(normalized: str) -> str:
    """A normalized text with every run of non-word characters read as one space ("fast-food" -> "fast food",
    "reverted_card_payment?" -> "reverted_card_payment"). Underscores are word characters and stay."""
    return _NON_WORD_RUN.sub(" ", normalized).strip()


def _unique(matches: list[Choice]) -> Choice | None | bool:
    """The one distinct choice matched, None when none, False when two or more distinct choices matched."""
    distinct = {c.value: c for c in matches}
    if not distinct:
        return None
    if len(distinct) > 1:
        return False
    return next(iter(distinct.values()))


def snap(text: str, spec: FieldSpec) -> str | None:
    """Map a label answer onto a declared choice: aliases, then exact (normalized), then the longest contained
    choice, then a stem match only when exactly one choice matches. None when nothing or more than one matches
    (the caller records not_in_vocabulary).

    Steps, in order, each on the aliased answer (the first step that decides returns):

    1. exact: N(answer) equals N(choice);
    2. exact with punctuation read as spaces ("Fast-food" is "Fast food", "reverted_card_payment" is
       "reverted_card_payment?"; underscores are word characters, so "card payment" is not "card_payment");
    3. contained: choices found word bounded in the answer (punctuation read as spaces). The longest wins; it
       is ambiguous (None) when two distinct choices tie for longest, or when another choice is found outside
       the longest one ("low or high"). A choice found only inside the longest ("food" inside "fast food") does
       not count against it;
    4. stem: the answer's first STEM_CHARS characters equal a choice's first STEM_CHARS characters (both at
       least that long), for exactly one choice. This step does not care about underscores past those
       characters, so a label written in plain words snaps back when its first STEM_CHARS characters pick out
       one choice ("activate my card" is "activate_my_card"), and stays unsnapped when they do not ("card
       payment fee charged").

    Two choices that match at the same step make the answer ambiguous: None, never the first in list order.
    Returns the choice's own value, so a label keeps its declared spelling."""
    if not isinstance(text, str) or isinstance(text, (Error, BadFormat)):
        return None
    choices = _choices(spec)
    if not choices:
        return None
    nt = N(apply_aliases(text, spec))
    if not nt:
        return None

    # 1. exact
    hit = _unique([c for c in choices if N(c.value) == nt])
    if hit is not None:
        return hit.value if hit else None

    # 2. exact, punctuation read as spaces
    lt = _loose(nt)
    loose_of = {c.value: _loose(N(c.value)) for c in choices}
    hit = _unique([c for c in choices if loose_of[c.value] and loose_of[c.value] == lt])
    if hit is not None:
        return hit.value if hit else None

    # 3. longest contained choice, word bounded
    spans: dict[str, list[tuple[int, int]]] = {}
    for c in choices:
        lc = loose_of[c.value]
        if lc and len(lc) < len(lt):
            found = _find_bounded(lt, lc)
            if found:
                spans[c.value] = found
    if spans:
        longest = max(len(loose_of[v]) for v in spans)
        top = [v for v in spans if len(loose_of[v]) == longest]
        if len(top) > 1:
            return None
        best = top[0]
        cover = spans[best]
        for v, occ in spans.items():
            if v == best:
                continue
            for s, e in occ:
                if not any(cs <= s and e <= ce for cs, ce in cover):
                    return None
        return best

    # 4. stem, only when exactly one choice matches
    if len(lt) >= STEM_CHARS:
        stem = lt[:STEM_CHARS]
        hit = _unique([c for c in choices
                       if len(loose_of[c.value]) >= STEM_CHARS and loose_of[c.value][:STEM_CHARS] == stem])
        if hit:
            return hit.value
    return None


# --------------------------------------------------------------------------- numbers

@functools.lru_cache(maxsize=64)
def _grammar(decimal_mark: str, group_marks: tuple[str, ...], needs_3: bool) -> re.Pattern:
    """The full-match pattern of one number body (no sign, no currency): an integer part with optional group
    marks, then an optional decimal part; or a decimal part alone (".5").

    With the 3-digit rule every group mark before exactly 3 digits is a group mark, whichever of the declared
    marks it is ("1,250.000" is 1250000 when both "," and "." are group marks). Without it, one kind of mark per
    number, so the decimal mark can still be told apart ("1,23.5" is 123.5)."""
    d = re.escape(decimal_mark) if decimal_mark else r"(?!)"
    groups = [g for g in group_marks if g]
    if groups:
        g = "|".join(re.escape(m) for m in sorted(groups, key=len, reverse=True))
        if needs_3:
            int_part = rf"\d{{1,3}}(?:(?:{g})\d{{3}})+|\d+"
        else:
            int_part = rf"\d+(?P<g>{g})\d+(?:(?P=g)\d+)*|\d+"
    else:
        int_part = r"\d+"
    return re.compile(rf"(?P<int>{int_part})(?:{d}(?P<frac>\d*))?|{d}(?P<frac2>\d+)")


def _read_body(body: str, fmt: NumberFormat) -> float | None:
    """Read one number body written in `fmt`, or None. A trailing token of fmt.drop_trailing is tried off when
    the body does not read as it is. A run of digits too long for a float (it would read as infinity) is not a
    number: None, so the caller records bad_format instead of failing later on an infinite value."""
    pattern = _grammar(fmt.decimal_mark, tuple(fmt.group_marks), bool(fmt.group_needs_3_digits))
    candidates = [body]
    for tok in sorted({N(t) for t in fmt.drop_trailing if N(t)}, key=len, reverse=True):
        if body.endswith(tok) and len(body) > len(tok) and body[-len(tok) - 1].isdigit():
            candidates.append(body[: -len(tok)])
    for cand in candidates:
        m = pattern.fullmatch(cand)
        if not m:
            continue
        int_digits = re.sub(r"\D", "", m.group("int") or "")
        frac = m.group("frac") or m.group("frac2") or ""
        if not int_digits and not frac:
            continue
        x = float((int_digits or "0") + ("." + frac if frac else ""))
        if math.isinf(x):
            continue
        return x
    return None


def _strip_tokens(s: str, tokens: Sequence[str]) -> str:
    """Strip any of `tokens` (normalized) at the start or end of s, with or without a space, until none is left."""
    while True:
        before = s
        s = s.strip()
        for tok in tokens:
            if s.startswith(tok):
                s = s[len(tok):].strip()
            if s.endswith(tok):
                s = s[: -len(tok)].strip()
        if s == before:
            return s


def parse_number(text: str, fmt: NumberFormat, *, integer: bool = False) -> float | None:
    """Read one number written in `fmt` ("1,234" is 1234 and "3.125" is 3.125 by default; with a receipt profile
    "50.000", "50,000" and "Rp 50.000,-" are all 50000). None when the text is not exactly one number (or not an
    integer when `integer`).

    Reading order: N(text); strip the currency and unit tokens at the start or end (case folded, with or without
    a space); a leading "-" or "+" is the sign (the tokens may also follow it: "-Rp 5.000"); strip one trailing
    token of fmt.drop_trailing when what precedes it is a digit; then the body must be one number: an integer
    part whose group marks sit only before exactly 3 digits when fmt.group_needs_3_digits (any declared group
    mark there; without that rule, one kind of mark per number), then an optional decimal mark and digits ("5."
    reads 5, ".5" reads 0.5). A mark that is both a group and a decimal mark (a receipt profile) is a group mark
    before exactly 3 digits and the decimal mark otherwise, so "12.5" stays 12.5 there and "1,250.000" is
    1250000. A digit run too long for a float is None."""
    if not isinstance(text, str) or isinstance(text, (Error, BadFormat)):
        return None
    s = N(text)
    if not s:
        return None
    tokens = sorted({N(t) for t in tuple(fmt.currency_tokens) + tuple(fmt.unit_tokens) if N(t)},
                    key=len, reverse=True)
    s = _strip_tokens(s, tokens)
    sign = 1.0
    if s[:1] in ("-", "+"):
        sign = -1.0 if s[0] == "-" else 1.0
        s = _strip_tokens(s[1:], tokens)
    if not s:
        return None
    value = _read_body(s, fmt)
    if value is None:
        return None
    value = sign * value
    if value == 0:
        value = 0.0
    if integer and not value.is_integer():
        return None
    return value


def format_number(x: float) -> str:
    """Canonical text of a parsed number: no group marks, "." decimal, no trailing ".0" ("50000", "12.5").
    Never in exponent form ("0.00001")."""
    x = float(x)
    if x != x or x in (float("inf"), float("-inf")):
        raise ValueError(f"not a finite number: {x!r}")
    if x.is_integer():
        return str(int(x))
    return format(Decimal(repr(x)), "f")


@functools.lru_cache(maxsize=64)
def _candidates(decimal_mark: str, marks: tuple[str, ...]) -> tuple[re.Pattern, re.Pattern]:
    """The scan pattern of numbers in running text (digit runs joined by single marks, optionally led by the
    decimal mark when no word character precedes it) and the pattern that splits one candidate into its digit
    runs and marks."""
    alt = "|".join(re.escape(m) for m in sorted(set(marks), key=len, reverse=True))
    d = re.escape(decimal_mark) if decimal_mark else r"(?!)"
    scan = re.compile(rf"(?:(?<!\w){d})?\d+(?:(?:{alt})\d+)*" if alt else r"\d+")
    pieces = re.compile(rf"\d+|{alt}" if alt else r"\d+")
    return scan, pieces


def numbers_in(text: str, fmt: NumberFormat) -> list[float]:
    """Every number written in the text, read with `fmt` (presence of numbers is by value), in order.

    A run of digits and marks that does not read as one number is read as the longest leading part that does,
    then the rest ("1,23" by default is 1 and 23). A "-" or "+" right before a number is its sign only when no
    word character precedes the sign ("10-12" is 10 and 12; "costs -3.5" is -3.5). Currency tokens need no
    handling here: they are not digits."""
    if not isinstance(text, str) or isinstance(text, Error):
        return []
    s = N(text)
    marks = tuple(m for m in tuple(fmt.group_marks) + (fmt.decimal_mark,) if m)
    scan, splitter = _candidates(fmt.decimal_mark, marks)
    out: list[float] = []
    for m in scan.finditer(s):
        start = m.start()
        sign = 1.0
        if start > 0 and s[start - 1] in "+-" and (start == 1 or not _is_word_char(s[start - 2])):
            sign = -1.0 if s[start - 1] == "-" else 1.0
        parts = splitter.findall(m.group(0))     # digit runs and marks, alternating
        i, first = 0, True
        while i < len(parts):
            got, end = None, i
            for j in range(len(parts), i, -1):       # the longest part from i that reads as one number
                if parts[j - 1][0].isdigit():
                    got = _read_body("".join(parts[i:j]), fmt)
                    if got is not None:
                        end = j
                        break
            if got is None:                          # a leading mark, or a digit run too long for a float
                i += 1
                continue
            value = (sign if first else 1.0) * got
            out.append(0.0 if value == 0 else value)
            first = False
            i = end + 1                              # skip the mark after the part just read
    return out


# --------------------------------------------------------------------------- lists

def split_list(text: str, spec: FieldSpec) -> list[str]:
    """Split a list answer on the field's declared separator only (never on "and" or commas by default).

    The separator matches with any spacing around it ("a;b" and "a ; b" split like "a; b"); entries are stripped
    and empty entries dropped. A separator that is a word (" and ", " or ") matches only as a whole word, so
    "candy and cola" splits in two and "candy" stays whole. A value that is already a list is returned stripped,
    empty entries dropped. A separator that is empty declares no splitting (the whole answer is one entry)."""
    if isinstance(text, list):
        return [str(e).strip() for e in text if str(e).strip()]
    if not text or isinstance(text, Error):
        return []
    sep = spec.separator or ""
    core = sep.strip()
    if core:
        pre = r"(?<!\w)" if _is_word_char(core[0]) else ""
        post = r"(?!\w)" if _is_word_char(core[-1]) else ""
        parts = re.split(r"\s*" + pre + re.escape(core) + post + r"\s*", str(text))
    elif sep:
        parts = str(text).split(sep)
    else:
        parts = [str(text)]
    return [p.strip() for p in parts if p.strip()]


# --------------------------------------------------------------------------- presence

def _dedupe(seq: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    out = []
    for s in seq:
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


def _text_present(value: str, evidence: str, spec: FieldSpec) -> tuple[bool, list[str]]:
    """Presence of one text entry: containment, then the word share, then (a value that is one number) by value."""
    v = apply_aliases(value, spec)
    e = apply_aliases(evidence, spec)
    nv = N(v)
    if not nv:
        return True, []
    ne = N(e)
    if _find_bounded(ne, nv):
        return True, []
    tokens = [w for w in _WORDS.findall(nv) if len(w) >= config.PRESENCE_MIN_TOKEN_CHARS]
    have = _word_set(ne)
    missing = [w for w in tokens if w not in have]
    if tokens and (len(tokens) - len(missing)) / len(tokens) >= config.PRESENCE_SHARE:
        return True, []
    x = parse_number(value, spec.number_format)
    if x is not None and x in numbers_in(evidence, spec.number_format):
        return True, []
    return False, _dedupe(missing) or [nv]


def _number_present(value: str, evidence: str, spec: FieldSpec) -> tuple[bool, list[str]]:
    x = parse_number(value, spec.number_format)
    if x is None:
        return False, [N(value)]
    if x in numbers_in(evidence, spec.number_format):
        return True, []
    return False, [format_number(x)]


def presence(value: Value, evidence: str, spec: FieldSpec) -> tuple[bool, list[str]]:
    """Is the value in the input? Full word-bounded containment of N(value), or at least
    config.PRESENCE_SHARE of its word tokens of config.PRESENCE_MIN_TOKEN_CHARS or more characters present as
    words, after aliases; numbers by value; lists entry by entry. Returns (present, missing parts for the
    witness). Empty values are present; Error and BadFormat values are not.

    The missing parts are empty when the value is present. Otherwise: for text, the tokens not found as words
    (or the whole normalized value when it has no token long enough to count); for a number, its canonical
    text; for a list, the entries not present (a list is present only when every entry is). A value with no
    token of the minimum length ("UK", "17") is present only by containment or, when it is one number, by value.
    A span or text value that is one number also counts as present when the input states the same number in
    another form ("1234" and "1,234")."""
    if isinstance(value, Error):
        return False, []
    if isinstance(value, BadFormat):
        return False, [str(value)]
    evidence = evidence if isinstance(evidence, str) else ""
    if isinstance(value, list) or spec.value_type == "list":
        entries = split_list(value, spec) if isinstance(value, (str, list)) else []
        missing = []
        for entry in entries:
            ok, _ = (_number_present(entry, evidence, spec) if spec.value_type == "number"
                     else _text_present(entry, evidence, spec))
            if not ok:
                missing.append(entry)
        return (not missing), missing
    if not N(value):
        return True, []
    if spec.value_type == "number":
        return _number_present(value, evidence, spec)
    return _text_present(value, evidence, spec)


# --------------------------------------------------------------------------- comparison

def _blank(value: Value) -> bool:
    if isinstance(value, (Error, BadFormat)):
        return False
    if isinstance(value, list):
        return not any(str(e).strip() for e in value)
    return not N(value)


def _tokens(text: str) -> set[str]:
    return {w for w in _WORDS.findall(N(text)) if w not in FUNCTION_WORDS}


def _same_text(spec: FieldSpec, a: str, b: str, lenient: bool) -> bool:
    na, nb = N(apply_aliases(a, spec)), N(apply_aliases(b, spec))
    if na == nb:
        return True
    pa, pb = parse_number(a, spec.number_format), parse_number(b, spec.number_format)
    if pa is not None and pb is not None:
        return pa == pb
    if lenient and (_find_bounded(na, nb) or _find_bounded(nb, na)):
        return True
    ta, tb = _tokens(na), _tokens(nb)
    if not ta or not tb:
        return False
    if lenient and (ta <= tb or tb <= ta):
        return True
    return len(ta & tb) / len(ta | tb) >= config.SAME_JACCARD


def _same_label(spec: FieldSpec, a: str, b: str) -> bool:
    sa, sb = snap(a, spec), snap(b, spec)
    if sa is not None and sb is not None:
        return sa == sb
    if sa is None and sb is None:
        return N(a) == N(b)
    return False


def _same_number(spec: FieldSpec, a: str, b: str) -> bool:
    pa, pb = parse_number(a, spec.number_format), parse_number(b, spec.number_format)
    if pa is not None and pb is not None:
        return pa == pb
    if pa is None and pb is None:
        return N(a) == N(b)
    return False


def _entry_key(spec: FieldSpec, entry: str) -> str:
    if spec.item_type == "label" or (spec.item_type is None and spec.choices):
        snapped = snap(entry, spec)
        if snapped is not None:
            return "label:" + snapped
    x = parse_number(entry, spec.number_format)
    if x is not None:
        return "number:" + format_number(x)
    return "text:" + N(apply_aliases(entry, spec))


def _same_list(spec: FieldSpec, a: Value, b: Value, lenient: bool) -> bool:
    ea, eb = split_list(a, spec), split_list(b, spec)
    if not ea or not eb:
        return not ea and not eb
    ka = {_entry_key(spec, e) for e in ea}
    kb = {_entry_key(spec, e) for e in eb}
    if ka == kb:
        return True
    if not lenient:
        return False
    if ka & kb:
        return True
    texts_a = [N(apply_aliases(e, spec)) for e in ea]
    texts_b = [N(apply_aliases(e, spec)) for e in eb]
    return any(_find_bounded(x, y) or _find_bounded(y, x) for x in texts_a for y in texts_b)


def same(spec: FieldSpec, old: Value, new: Value, *, lenient: bool = False) -> bool:
    """Typed equality of two outputs of one field: labels after snap, numbers by value, lists entry by entry on
    the declared separator, text by N() or token Jaccard of at least config.SAME_JACCARD. Two Errors are never
    the same; empty equals empty.

    Details. An Error is never the same as anything. Two BadFormat values are the same when their texts are
    equal after N(); a BadFormat and a parsed value never are. Labels: both snap to the same choice, or neither
    snaps and the texts are equal after N(). Numbers: equal by value under the field's number format. Lists:
    the same set of entries, order free (labels snapped, numbers by value, text after aliases and N()). Text and
    spans: equal after aliases and N(), equal by value when both are one number, else the Jaccard of their word
    tokens without function words.

    `lenient=True` also counts a value and a shorter or fuller form of it as the same: one text found word
    bounded inside the other, one token set inside the other, or two lists sharing an entry. That is the reading
    for two reads of one output (agreement), where calling a shorter read a disagreement would remove a
    protection; the default is the reading for an output before and after a staged prompt, where a value cut
    down to its core or completed is a change to verify. Even the default counts a change that keeps a token
    Jaccard of config.SAME_JACCARD as the same ("Blue Kettle" and "The Blue Kettle Inn")."""
    if isinstance(old, Error) or isinstance(new, Error):
        return False
    old_bad, new_bad = isinstance(old, BadFormat), isinstance(new, BadFormat)
    if old_bad or new_bad:
        return old_bad and new_bad and N(old) == N(new)
    old_blank, new_blank = _blank(old), _blank(new)
    if old_blank or new_blank:
        return old_blank and new_blank
    if spec.value_type == "list" or isinstance(old, list) or isinstance(new, list):
        return _same_list(spec, old, new, lenient)
    if spec.value_type in ("label", "boolean"):
        return _same_label(spec, old, new)
    if spec.value_type == "number":
        return _same_number(spec, old, new)
    return _same_text(spec, old, new, lenient)


def as_text(value: Value, spec: FieldSpec) -> str:
    """A value as one string (lists joined with the field's separator), for prompts and records."""
    if isinstance(value, list):
        return (spec.separator or "; ").join(str(e) for e in value)
    return str(value) if value is not None else ""


__all__: Sequence[str] = (
    "N", "words", "word_count", "contains", "quote_found", "apply_aliases", "snap", "parse_number",
    "format_number", "numbers_in", "split_list", "presence", "same", "as_text", "FUNCTION_WORDS", "STEM_CHARS",
)
