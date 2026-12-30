"""Passages for long inputs: chunking, ranking, passage cutting, tokens (fixes G3, G4, G8, G9)."""
from __future__ import annotations

import math
import re

import pytest

from checked_reasons import config, retrieve
from checked_reasons.types import BadFormat, Error, FieldSpec

FILLER = ("lorem ipsum dolor sit amet consectetur adipiscing elit sed eiusmod tempor incididunt labore dolore "
          "magna aliqua enim minim veniam quis nostrud exercitation ullamco laboris nisi aliquip commodo ")


def _filler(n: int) -> str:
    """At least n characters of words that are never query terms here."""
    out = ""
    while len(out) < n:
        out += FILLER
    return out


def _place(text: str, at: int, words: str) -> str:
    """Insert `words` into the text after the first space at or after `at` (whole words; the text grows)."""
    i = text.index(" ", at) + 1
    return text[:i] + words + " " + text[i:]


def _spec(name: str = "price", label: str = "Price", definition: str = "The price of one unit, in dollars.",
          queries: tuple[str, ...] = ()) -> FieldSpec:
    return FieldSpec(name=name, label=label, definition=definition, value_type="number", grounding="quoted",
                     queries=queries)


# --------------------------------------------------------------------------- short inputs

@pytest.mark.parametrize("n", [1, 100, 2400])
def test_short_inputs_are_shown_whole(n: int):
    text = ("a" * (n - 1) + "z") if n > 1 else "z"
    terms = retrieve.query_terms(_spec())
    assert retrieve.ranked_passage(text, terms) == text
    assert retrieve.ranked_passages(text, terms) == [text]
    assert retrieve.window_count(text, terms) == 1
    assert retrieve.window_count(text) == 1
    assert retrieve.second_window(text, terms) is None
    assert retrieve.union_passage(text, [terms, []]) == text


def test_empty_input_has_no_window():
    assert retrieve.ranked_passage("", ["price"]) == ""
    assert retrieve.ranked_passages("", ["price"]) == []
    assert retrieve.window_count("") == 0
    assert retrieve.chunks("") == []


def test_input_just_over_the_limit_is_long():
    text = _filler(config.WHOLE_INPUT_MAX_CHARS + 1)[: config.WHOLE_INPUT_MAX_CHARS + 1]
    assert len(text) == 2401
    passages = retrieve.ranked_passages(text, [])
    assert len(passages) == 2 and retrieve.window_count(text) == 2
    assert all(len(p) <= config.PASSAGE_WIDTH and p in text for p in passages)


# --------------------------------------------------------------------------- chunks

def test_chunks_cover_the_text_with_the_declared_overlap():
    text = "x" * 3600
    cs = retrieve.chunks(text)
    assert cs[0] == (0, 900) and cs[-1][1] == len(text)
    step = config.CHUNK_CHARS - config.CHUNK_OVERLAP
    for (s0, e0), (s1, e1) in zip(cs, cs[1:]):
        assert s1 - s0 == step and e0 - s1 == config.CHUNK_OVERLAP and e1 - s1 <= config.CHUNK_CHARS
    assert all(e - s <= config.CHUNK_CHARS for s, e in cs)


def test_no_tail_chunk_inside_the_previous_one():
    # 1,300 characters: the second chunk already reaches the end, so there is no third chunk [1200, 1300).
    assert retrieve.chunks("y" * 1300) == [(0, 900), (600, 1300)]
    assert retrieve.chunks("y" * 900) == [(0, 900)]
    assert retrieve.chunks("y" * 901) == [(0, 900), (600, 901)]


def test_chunk_settings_are_read_at_call_time():
    text = _filler(300)[:300]
    with config.override({"WHOLE_INPUT_MAX_CHARS": 50, "CHUNK_CHARS": 40, "CHUNK_OVERLAP": 10,
                          "PASSAGE_WIDTH": 200}):
        cs = retrieve.chunks(text)
        assert cs[:2] == [(0, 40), (30, 70)]
        passages = retrieve.ranked_passages(text, [])
        assert len(passages) == 2 and all(len(p) <= 200 and p in text for p in passages)
    assert retrieve.ranked_passages(text, []) == [text]


# --------------------------------------------------------------------------- G3: one cut from the raw text

def _joined_window(text: str, i: int) -> str:
    """A window built by joining the chunk texts i - 1 to i + 1, which holds each chunk overlap twice."""
    cs = retrieve.chunks(text)
    lo, hi = max(0, i - 1), min(len(cs), i + 2)
    return " ".join(text[s:e] for s, e in cs[lo:hi])[: config.PASSAGE_WIDTH]


def test_g3_window_is_one_verbatim_span_without_repeated_overlaps():
    text = _place(_filler(6000), 3040, "refund requested")    # in chunk 4 [2400, 3300) and chunk 5 [3000, 3900)
    text = _place(text, 3150, "markerword")                     # inside the overlap [3000, 3300)
    best = retrieve.ranked_chunks(text, ["refund"])[0]
    assert best == 4
    assert _joined_window(text, best).count("markerword") == 2         # joining chunk texts repeats it
    passage = retrieve.ranked_passage(text, ["refund"])
    assert passage.count("markerword") == 1 and "refund requested" in passage
    assert passage in text and len(passage) <= config.PASSAGE_WIDTH
    s, e = retrieve.ranked_spans(text, ["refund"], k=1)[0]
    assert text[s:e] == passage and 1800 <= s < 1860 and 3840 < e <= 3900   # chunks 3 to 5, edges at spaces


def test_separate_passages_share_no_character():
    text = _filler(2401)[:2401]
    spans = retrieve.ranked_spans(text, [])
    assert len(spans) == 2
    (s0, e0), (s1, e1) = sorted(spans)
    assert e0 <= s1                       # chunks 0 to 1 and 2 to 3 overlap by 300 raw characters: trimmed
    long_text = _place(_place(_filler(9000), 1000, "refund"), 7000, "refund")
    spans = sorted(retrieve.ranked_spans(long_text, ["refund"]))
    assert len(spans) == 2 and spans[0][1] <= spans[1][0]


def test_passage_edges_never_cut_a_word_or_a_number():
    words = " ".join(f"{n:,}" for n in range(10000, 12000))       # "10,000 10,001 ..."
    for terms in ([], ["10,500"], ["11,999"]):
        for s, e in retrieve.ranked_spans(words, retrieve.tokens(" ".join(terms))):
            assert s == 0 or words[s - 1] == " "
            assert e == len(words) or words[e] == " "


def test_passage_is_capped_at_the_width_around_the_best_chunk():
    text = _place(_filler(8000), 4300, "refund")
    with config.override({"PASSAGE_WIDTH": 1000}):
        passage = retrieve.ranked_passage(text, ["refund"])
        assert len(passage) <= 1000 and "refund" in passage and passage in text


# --------------------------------------------------------------------------- G4: ties go to the earliest chunk

def test_g4_ties_go_to_the_earliest_chunk():
    text = _filler(6000)
    order = retrieve.ranked_chunks(text, ["refund"])               # no chunk holds the term: all tie at 0
    assert order[0] == 0
    reverse_order = [i for _, i in sorted(((0.0, i) for i in range(len(order))), reverse=True)]
    assert reverse_order[0] == len(order) - 1                      # a reverse sort on (score, index) would not
    assert text.startswith(retrieve.ranked_passage(text, ["refund"])[:200])


def test_g4_equal_scores_pick_the_earlier_chunk():
    text = _place(_place(_filler(9000), 1000, "refund"), 7000, "refund")
    scores = retrieve.chunk_scores(text, ["refund"])
    hits = [i for i, x in enumerate(scores) if x > 0]
    assert len(hits) >= 2 and scores[hits[0]] == scores[hits[-1]]
    assert retrieve.ranked_chunks(text, ["refund"])[0] == hits[0]


def test_scores_count_each_distinct_term_once_and_repeats_weigh_less():
    text = _place(_place(_filler(9000), 1000, "price price price price"), 7000, "cost")
    terms = ["price", "price", "price", "cost"]
    best = retrieve.ranked_chunks(text, terms)[0]
    s, e = retrieve.chunks(text)[best]
    assert "cost" in text[s:e]          # the term named once outweighs the term the query repeats
    # the documented weight, log(1 + T / (1 + c)) with T = 4 query terms: price (c = 3) and cost (c = 1), each
    # counted once per chunk however often the chunk uses it
    price, cost = math.log(1 + 4 / 4), math.log(1 + 4 / 2)
    cs = retrieve.chunks(text)
    for (cs_s, cs_e), score in zip(cs, retrieve.chunk_scores(text, terms)):
        piece = text[cs_s:cs_e]
        expected = (price if "price" in piece else 0.0) + (cost if "cost" in piece else 0.0)
        assert score == pytest.approx(expected)
    assert max(retrieve.chunk_scores(text, terms)) == pytest.approx(cost)


# --------------------------------------------------------------------------- G8: generic stop list

def test_g8_stop_list_holds_function_words_only():
    for word in ("price", "total", "customer", "order", "message", "receipt", "answer", "using", "based"):
        assert word not in retrieve.STOP_WORDS            # content words of any subject stay query terms
    assert retrieve.tokens("the price of this order") == ["price", "order"]
    assert retrieve.tokens("The and with from which were have been") == []
    assert all(w == w.casefold() and w.isalpha() for w in retrieve.STOP_WORDS)


# --------------------------------------------------------------------------- G9: Unicode tokens

LATIN1_ONLY_WORD = re.compile(r"[a-z\u00e0-\u00ff0-9][a-z\u00e0-\u00ff0-9\-]{2,}")
# Non-Latin test text, written as escapes so the source stays ASCII.
GREEK_SHIPPING_COST = (   # Greek: shipping cost
    "\u039a\u03cc\u03c3\u03c4\u03bf\u03c2 "
    "\u03b1\u03c0\u03bf\u03c3\u03c4\u03bf\u03bb\u03ae\u03c2"
)
CYRILLIC_SHIPPING_COST = (   # Russian: shipping cost
    "\u0421\u0442\u043e\u0438\u043c\u043e\u0441\u0442\u044c "
    "\u0434\u043e\u0441\u0442\u0430\u0432\u043a\u0438"
)
CYRILLIC_SHIPPING_DEFINITION = (   # Russian: what delivery costs
    "\u0421\u043a\u043e\u043b\u044c\u043a\u043e "
    "\u0441\u0442\u043e\u0438\u0442 "
    "\u0434\u043e\u0441\u0442\u0430\u0432\u043a\u0430."
)
CYRILLIC_SHIPPING_SENTENCE = (   # Russian: shipping costs twenty rubles
    "\u0421\u0442\u043e\u0438\u043c\u043e\u0441\u0442\u044c "
    "\u0434\u043e\u0441\u0442\u0430\u0432\u043a\u0438 "
    "\u0434\u0432\u0430\u0434\u0446\u0430\u0442\u044c "
    "\u0440\u0443\u0431\u043b\u0435\u0439. "
)
CYRILLIC_TEXT_WORD = (   # Russian: text
    "\u0442\u0435\u043a\u0441\u0442 "
)
DEVANAGARI_HINDI_TEXT = (   # Hindi: Hindi text
    "\u0939\u093f\u0928\u094d\u0926\u0940 "
    "\u092a\u093e\u0920"
)


def test_g9_tokens_of_other_scripts():
    greek = GREEK_SHIPPING_COST
    cyrillic = CYRILLIC_SHIPPING_COST
    devanagari = DEVANAGARI_HINDI_TEXT
    for text in (greek, cyrillic, devanagari):
        assert LATIN1_ONLY_WORD.findall(text.lower()) == []       # a Latin-1 tokenizer sees nothing here
        assert len(retrieve.tokens(text)) == 2
    tokyo = "\u6771\u4eac\u90fd"                                 # three ideographs
    assert retrieve.tokens(tokyo) == list(tokyo)                    # one word per ideograph
    katakana = "\u30ab\u30bf\u30ab\u30ca"
    assert retrieve.tokens(katakana) == [katakana]                  # a katakana run is one word


def test_g9_retrieval_works_on_non_latin_text():
    filler = CYRILLIC_TEXT_WORD * 1200
    text = filler[:5000] + CYRILLIC_SHIPPING_SENTENCE + filler[:3000]
    spec = _spec(name="shipping", label=CYRILLIC_SHIPPING_COST, definition=CYRILLIC_SHIPPING_DEFINITION)
    passage = retrieve.field_passage(text, spec)
    assert CYRILLIC_SHIPPING_COST in passage and passage in text
    start, _ = retrieve.ranked_spans(text, retrieve.query_terms(spec), k=1)[0]
    assert start > 3000                    # not the start of the text, where every chunk would tie


def test_tokens_are_normalized():
    assert retrieve.tokens("\uff34\uff2f\uff34\uff21\uff2c") == ["total"]   # full-width letters, NFKC
    assert retrieve.tokens("STRASSE") == retrieve.tokens("Stra\u00dfe")        # case folded
    assert retrieve.tokens("customer_rating, re-entry") == ["customer", "rating", "entry"]
    assert retrieve.tokens("12,500 dollars") == ["500", "dollars"]
    assert retrieve.tokens("kett\u200ble soft\u00adware") == ["kettle", "software"]   # invisible characters


# --------------------------------------------------------------------------- query terms

def test_query_terms_from_the_spec():
    spec = _spec(name="unitPrice", queries=("cost of each",))
    terms = retrieve.query_terms(spec)
    assert terms == ["price", "price", "unit", "dollars", "unit", "price", "cost"]
    assert retrieve.query_terms(spec, ()) == terms     # no peers unless given


def test_query_terms_take_at_most_12_peers_of_6_tokens():
    spec = _spec()
    base = len(retrieve.query_terms(spec))
    peers = [f"alpha{i} beta{i} gamma{i} delta{i} epsilon{i} zeta{i} eta{i} theta{i}" for i in range(20)]
    terms = retrieve.query_terms(spec, peers)
    assert len(terms) - base == config.QUERY_PEERS * config.QUERY_PEER_TOKENS == 72
    assert "alpha11" in terms and "alpha12" not in terms and "eta0" not in terms


def test_query_terms_skip_empty_and_failed_peers():
    spec = _spec()
    base = retrieve.query_terms(spec)
    peers = ["", Error("timeout after 300 s"), BadFormat("lots of words here", "not a number"), ["Copper", "Ladle"],
             "Blue Kettle"]
    terms = retrieve.query_terms(spec, peers)
    assert terms[len(base):] == ["copper", "ladle", "blue", "kettle"]
    assert "timeout" not in terms


# --------------------------------------------------------------------------- several fields, second window

def test_union_passage_holds_each_fields_best_span_once():
    text = _place(_place(_filler(12000), 1500, "subtotal"), 9500, "cash")
    a, b = retrieve.tokens("subtotal"), retrieve.tokens("cash")
    spans = retrieve.union_spans(text, [a, b])
    assert len(spans) == 2 and spans[0][1] < spans[1][0]
    passage = retrieve.union_passage(text, [a, b])
    left, right = passage.split(retrieve.PASSAGE_SEPARATOR)
    assert "subtotal" in left and "cash" in right and left in text and right in text
    assert retrieve.union_spans(text, [a, a]) == retrieve.ranked_spans(text, a, k=1)


def test_second_window_differs_from_the_first():
    text = _place(_place(_filler(9000), 1000, "refund"), 7000, "refund")
    first = retrieve.ranked_passage(text, ["refund"])
    second = retrieve.second_window(text, ["refund"])
    assert second is not None and second != first and "refund" in second and second in text
    (s0, e0), (s1, e1) = retrieve.ranked_spans(text, ["refund"])
    assert e0 <= s1 or e1 <= s0                                        # not one character in common


def test_a_long_input_can_have_one_window():
    # four chunks [0, 900) [600, 1500) [1200, 2100) [1800, 2600): the best chunk is the second, and no chunk is
    # more than RETRIEVE_MIN_GAP chunks from it, so the contradiction check has no second window to read
    text = _place(_filler(2600)[:2600], 1000, "refund")          # only in chunk 1
    assert len(retrieve.chunks(text)) == 4 and retrieve.ranked_chunks(text, ["refund"])[0] == 1
    assert retrieve.window_count(text, ["refund"]) == 1
    assert retrieve.second_window(text, ["refund"]) is None
    assert retrieve.window_count(text) == 2                            # with no terms chunk 0 wins, chunk 3 is far
