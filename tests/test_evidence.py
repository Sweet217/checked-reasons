"""Tests of the shared evidence primitives: N(), contains(), quote_found(), presence(), snap(), the number parser,
split_list() and same().

Each fix has a case that shows the earlier behavior a naive implementation would have and the behavior now.
Non-ASCII characters are written as escapes.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from checked_reasons import config, evidence as ev
from checked_reasons.types import (
    BadFormat,
    Choice,
    DEFAULT_NUMBER_FORMAT,
    Error,
    FieldSpec,
    NumberFormat,
    ParseProfile,
)

REPO = Path(__file__).resolve().parent.parent
POUND = "\u00a3"


def _profile(task_id: str) -> ParseProfile:
    return ParseProfile.from_dict(json.loads((REPO / "tasks" / f"{task_id}.parse.json").read_text("utf-8")))


DEFAULT = _profile("squad2").number
CORD = _profile("cord").number
E2E = _profile("e2e")


def span(**kw) -> FieldSpec:
    base = dict(name="answer", label="Answer", definition="A span copied from the input.", value_type="span",
                grounding="quoted")
    base.update(kw)
    return FieldSpec(**base)


def number(fmt: NumberFormat = DEFAULT_NUMBER_FORMAT, **kw) -> FieldSpec:
    base = dict(name="amount", label="Amount", definition="An amount.", value_type="number", grounding="quoted",
                number_format=fmt)
    base.update(kw)
    return FieldSpec(**base)


def label(values, *, name="kind", aliases=None, value_type="label", **kw) -> FieldSpec:
    choices = tuple(v if isinstance(v, Choice) else Choice(v) for v in values)
    return FieldSpec(name=name, label=name.title(), definition="One allowed value.", value_type=value_type,
                     grounding="assigned", choices=choices, aliases=aliases or {}, **kw)


def listing(item_type="span", separator="; ", choices=()) -> FieldSpec:
    return FieldSpec(name="entries", label="Entries", definition="Every entry.", value_type="list",
                     grounding="quoted", item_type=item_type, separator=separator,
                     choices=tuple(Choice(c) for c in choices))


def e2e_label(name: str, values) -> FieldSpec:
    return label(values, name=name, aliases=E2E.aliases.get(name, {}))


# --------------------------------------------------------------------------- N()

def test_n_folds_typographic_quotes_dashes_and_ellipsis():
    text = "\u201cIt\u2019s\u201d \u2018fine\u2019 \u2013 or \u2014 not\u2026 \u00abyes\u00bb \u22123"
    assert ev.N(text) == "\"it's\" 'fine' - or - not... \"yes\" -3"


def test_n_applies_nfkc_casefold_and_collapses_whitespace():
    assert ev.N("\uff15\uff10 \ufb01le") == "50 file"                  # fullwidth digits, ligature
    assert ev.N("Stra\u00dfe") == "strasse"                            # casefold, not lower()
    assert ev.N("  two\u00a0\u00a0words\n\tand\r\nlines  ") == "two words and lines"
    assert ev.N("co\u200bop\u00aderate") == "cooperate"                 # zero-width space, soft hyphen
    assert ev.N("\u2033quoted\u2033") == "\"quoted\""                 # folded before NFKC splits it
    assert ev.N("") == "" and ev.N("   ") == ""


def test_n_is_idempotent():
    text = "\u201cMixed\u201d  \u2014 TEXT\u2026 with \uff21\uff22"
    assert ev.N(ev.N(text)) == ev.N(text)


def test_words_and_word_count():
    assert ev.words("Card_payment, U.S. well-known 3.5!") == ["card_payment", "u", "s", "well", "known", "3", "5"]
    assert ev.word_count("Card_payment, U.S. well-known 3.5!") == 4
    assert ev.word_count(" - two  words - ") == 2
    assert ev.word_count("") == 0


# --------------------------------------------------------------------------- contains() and quote_found()

def test_contains_is_word_bounded():
    assert not ev.contains("usage of the system", "usa")                # F22: substring is not presence
    assert not ev.contains("English breakfast", "ish")
    assert ev.contains("Usa today", "USA")
    assert ev.contains("Riverside", "riverside")                        # a match at offset 0 counts
    assert ev.contains("ends with riverside", "riverside")
    assert not ev.contains("anything", "")


def test_contains_needle_with_edge_punctuation_needs_no_boundary_there():
    assert ev.contains("label: reverted_card_payment? yes", "reverted_card_payment?")
    assert not ev.contains("label: reverted_card_payment_x?", "reverted_card_payment?")
    assert ev.contains("price (approx.) 5", "(approx.)")


def test_contains_normalizes_both_sides():
    assert ev.contains("It\u2019s  the \u201cBlue\u00a0Kettle\u201d", "it's the \"blue kettle\"")


SHOWN = ("The Linen Apron costs 18 dollars plus 5 dollars shipping and is in stock. It is woven from flax "
         "grown in the north and dyed by hand in small batches.")


def test_quote_found_whole_quote_only():
    assert ev.quote_found("plus 5 dollars shipping", SHOWN)
    assert ev.quote_found("The Linen Apron", SHOWN)                      # G11: a quote at offset 0 is found
    assert not ev.quote_found("ish", "English breakfast")
    long_quote = SHOWN[:70] + " and is out of stock everywhere"
    assert ev.N(long_quote)[:60] in ev.N(SHOWN)                        # a 60-character prefix check would pass
    assert not ev.quote_found(long_quote, SHOWN)                         # F10: the whole quote is checked


def test_quote_found_empty_or_markless_quote_is_never_found():
    for q in ("", "   ", "...", "\"\"", "\u2026"):                      # F09: empty is not found
        assert not ev.quote_found(q, SHOWN)


def test_quote_found_ignores_wrapping_marks_but_not_elisions():
    assert ev.quote_found("\"plus 5 dollars shipping\"", SHOWN)
    assert ev.quote_found("\u201cplus 5 dollars shipping\u201d", SHOWN)
    assert ev.quote_found("...plus 5 dollars shipping...", SHOWN)
    assert ev.quote_found("\u2026 dyed by hand", SHOWN)
    assert not ev.quote_found("costs 18 dollars ... in stock", SHOWN)   # an elision is not verbatim
    assert not ev.quote_found("lus 5 dollars shippin", SHOWN)           # word bounded at both ends


def test_quote_found_across_typography():
    assert ev.quote_found("it's 5 - 6 dollars", "Today it\u2019s 5 \u2013 6 dollars.")


# --------------------------------------------------------------------------- presence()

def test_presence_word_bounded_f22():
    ok, missing = ev.presence("USA", "usage of the system", span())
    assert not ok and missing == ["usa"]
    assert ev.presence("USA", "made in the USA.", span()) == (True, [])


def test_presence_g1_prefix_with_invented_tail_is_not_present():
    real = SHOWN[:90]
    value = real + " and ships free with a matching cotton towel set in every order"
    assert ev.N(value)[:80] in ev.N(SHOWN)                             # an 80-character prefix test would pass
    ok, missing = ev.presence(value, SHOWN, span())
    assert not ok
    assert {"ships", "free", "matching", "cotton", "towel", "every", "order"} <= set(missing)


def test_presence_g10_values_without_long_tokens_need_containment():
    # tokens of 3+ characters: none, so only containment (or a number by value) can make them present
    assert ev.presence("UK", "a shop in London", span()) == (False, ["uk"])
    assert ev.presence("17", "it costs 18 dollars", span()) == (False, ["17"])
    assert ev.presence("UK", "made in the UK.", span()) == (True, [])
    assert ev.presence("17", "it costs 17 dollars", span()) == (True, [])


def test_presence_share_is_0_8_of_long_tokens():
    evidence = "the blue kettle holds two liters of water"
    ok, missing = ev.presence("blue kettle holds three", evidence, span())    # 3 of 4 = 0.75
    assert not ok and missing == ["three"]
    assert ev.presence("blue kettle holds two liters water", evidence, span())[0]   # not contiguous, 6 of 6
    ok, _ = ev.presence("blue kettle holds liters steam", evidence, span())         # 4 of 5 = 0.8
    assert ok


def test_presence_reads_settings_at_call_time():
    evidence = "the blue kettle holds two liters of water"
    assert not ev.presence("blue kettle steam smoke", evidence, span())[0]          # 2 of 4
    with config.override({"PRESENCE_SHARE": 0.5}):
        assert ev.presence("blue kettle steam smoke", evidence, span())[0]
    assert ev.presence("blue kettle holds go", "the blue kettle holds", span())[0]     # "go" is too short
    with config.override({"PRESENCE_MIN_TOKEN_CHARS": 2}):
        assert not ev.presence("blue kettle holds go", "the blue kettle holds", span())[0]   # 3 of 4


def test_presence_numbers_by_value_default_profile():
    spec = number(DEFAULT)
    assert ev.presence("1234", "a total of 1,234 units", spec) == (True, [])
    assert ev.presence("3.125", "the ratio was 3.125", spec) == (True, [])
    assert ev.presence("3", "the ratio was 3.125", spec) == (False, ["3"])      # not a substring hit
    assert ev.presence("-3.5", "it fell to -3.5 today", spec) == (True, [])
    assert ev.presence("3.5", "it fell to -3.5 today", spec) == (False, ["3.5"])


def test_presence_numbers_by_value_receipt_profile():
    spec = number(CORD)
    receipt = "SUBTOTAL Rp 50.000,- TAX 5.000 TOTAL 55,000 CASH 100.000,00"
    for value in ("50000", "50.000", "5000", "55000", "100000"):
        assert ev.presence(value, receipt, spec)[0], value
    assert ev.presence("50", receipt, spec) == (False, ["50"])


def test_presence_span_that_is_one_number_counts_by_value():
    assert ev.presence("1234", "a crowd of 1,234 people", span()) == (True, [])
    assert not ev.presence("1235", "a crowd of 1,234 people", span())[0]


def test_presence_lists_entry_by_entry():
    spec = listing()
    evidence = "We stock kettles, lamps and stools."
    assert ev.presence("kettles; lamps", evidence, spec) == (True, [])
    assert ev.presence(["kettles", "mugs", "stools", "plates"], evidence, spec) == (False, ["mugs", "plates"])
    assert ev.presence("kettles; mugs", evidence, spec) == (False, ["mugs"])


def test_presence_with_aliases_n2():
    spec = e2e_label("eatType", ["restaurant", "pub", "coffee shop"])
    assert ev.presence("coffee shop", "A coffeeshop by the river.", spec) == (True, [])
    assert ev.presence("coffeeshop", "A coffee shop by the river.", spec) == (True, [])
    area = e2e_label("area", ["city centre", "riverside"])
    assert ev.presence("city centre", "It is in the city center.", area) == (True, [])


def test_presence_of_empty_error_and_bad_format():
    assert ev.presence("", SHOWN, span()) == (True, [])
    assert ev.presence([], SHOWN, listing()) == (True, [])
    assert ev.presence(Error("timeout"), SHOWN, span()) == (False, [])
    assert ev.presence(BadFormat("eighteen", "not a number"), SHOWN, number()) == (False, ["eighteen"])


# --------------------------------------------------------------------------- aliases

def test_apply_aliases_whole_inside_and_unchanged():
    area = e2e_label("area", ["city centre", "riverside"])
    assert ev.apply_aliases("City Center", area) == "city centre"
    assert ev.apply_aliases("in the city center now", area) == "in the city centre now"
    text = "By the River"
    assert ev.apply_aliases(text, area) is text                            # no variant: the text as it was


def test_apply_aliases_never_replaces_inside_its_canonical_value():
    spec = span(aliases={"coffee shop": ("coffee",)})
    text = "a Coffee Shop"
    assert ev.apply_aliases(text, spec) is text
    assert ev.apply_aliases("a coffee", spec) == "a coffee shop"
    assert ev.apply_aliases("coffeemaker", spec) == "coffeemaker"          # word bounded


def test_a_bare_string_alias_is_one_variant_not_its_characters():
    spec = span(aliases={"city centre": "city center"})
    assert ev.apply_aliases("c", spec) == "c"                              # read as characters it would be
    assert ev.apply_aliases("city center", spec) == "city centre"          # "city centre"
    choice = label([Choice("yes", aliases="yep"), Choice("no")])
    assert ev.snap("yep", choice) == "yes"
    assert ev.snap("y", choice) is None


def test_field_aliases_come_before_choice_aliases():
    spec = label([Choice("yes", aliases=("y",)), Choice("no", aliases=("n", "nope"))],
                 aliases={"no": ("y",)})
    assert ev.snap("y", spec) == "no"
    assert ev.snap("nope", spec) == "no"


# --------------------------------------------------------------------------- snap()

B77_SOME = ("card_not_working", "exchange_rate", "card_payment_wrong_exchange_rate", "Refund_not_showing_up",
            "reverted_card_payment?", "virtual_card_not_working", "wrong_exchange_rate_for_cash_withdrawal",
            "card_payment_fee_charged", "top_up_reverted")


def test_snap_n1_exact_first_not_first_substring():
    spec = label(B77_SOME, name="intent")
    answer = "wrong_exchange_rate_for_cash_withdrawal"
    first_hit = next(c for c in B77_SOME if c.replace("_", " ").lower() in answer.replace("_", " "))
    assert first_hit == "exchange_rate"                                   # what a first-substring snap returns
    assert ev.snap(answer, spec) == answer
    assert ev.snap("virtual_card_not_working", spec) == "virtual_card_not_working"
    assert ev.snap("card_not_working", spec) == "card_not_working"
    generic = label(["average", "above average"])
    assert ev.snap("Above average", generic) == "above average"


def test_snap_keeps_the_declared_spelling():
    spec = label(B77_SOME, name="intent")
    assert ev.snap("refund_not_showing_up", spec) == "Refund_not_showing_up"
    assert ev.snap("reverted_card_payment", spec) == "reverted_card_payment?"
    assert ev.snap("The intent is card_not_working.", spec) == "card_not_working"


def test_snap_underscores_are_not_spaces():
    spec = label(B77_SOME, name="intent")
    assert ev.snap("card payment fee charged", spec) is None             # stays not_in_vocabulary
    assert ev.snap("Card_Payment_Fee_Charged", spec) == "card_payment_fee_charged"


def test_snap_reads_punctuation_as_spaces():
    food = label(["Chinese", "English", "Fast food", "French"], name="food")
    assert ev.snap("fast-food", food) == "Fast food"
    price = label(["cheap", "moderate", "high", f"less than {POUND}20", f"{POUND}20-25", f"more than {POUND}30"],
                  name="price")
    assert ev.snap("more than 30", price) == f"more than {POUND}30"
    assert ev.snap(f"{POUND}20 - 25", price) == f"{POUND}20-25"
    assert ev.snap("less than 20 pounds", price) == f"less than {POUND}20"


def test_snap_longest_contained_choice():
    spec = label(["food", "Fast food", "drinks"])
    assert ev.snap("they serve fast food", spec) == "Fast food"           # "food" lies inside "fast food"
    rating = label(["low", "average", "high", "1 out of 5", "3 out of 5", "5 out of 5"], name="rating")
    assert ev.snap("rated 5 out of 5 stars", rating) == "5 out of 5"
    assert ev.snap("an average rating", rating) == "average"


def test_snap_ambiguous_is_none():
    rating = label(["low", "average", "high", "1 out of 5", "3 out of 5", "5 out of 5"], name="rating")
    assert ev.snap("between low and high", rating) is None
    assert ev.snap("low or average", rating) is None
    assert ev.snap("3 out of 5 or 5 out of 5", rating) is None
    yes_no = label(["yes", "no"], value_type="boolean")
    assert ev.snap("yes and no", yes_no) is None
    assert ev.snap("Pub", label(["pub", "Pub"])) is None                  # two choices with one normal form


def test_snap_stem_only_when_unique():
    spec = label(["cheap", "moderate", "high"])
    assert ev.snap("moderately priced", spec) == "moderate"
    both = label(["moderate", "modern"])
    assert ev.snap("moderately", both) is None
    assert ev.snap("mod", spec) is None                                  # shorter than the stem


def test_snap_answer_inside_a_choice_is_not_enough():
    spec = label(["restaurant", "pub", "coffee shop"])
    assert ev.snap("shop", spec) is None
    assert ev.snap("coffee", spec) == "coffee shop"                       # the unique stem, not containment


def test_snap_n2_e2e_profile_aliases():
    area = e2e_label("area", ["city centre", "riverside"])
    eat = e2e_label("eatType", ["restaurant", "pub", "coffee shop"])
    assert ev.snap("city center", area) == "city centre"
    assert ev.snap("City Center", area) == "city centre"
    assert ev.snap("in the city center", area) == "city centre"
    assert ev.snap("city centre", area) == "city centre"                  # the dataset's own spelling stays
    assert ev.snap("coffeeshop", eat) == "coffee shop"
    assert ev.snap("Coffee Shop", eat) == "coffee shop"


def test_snap_choice_aliases_and_boolean_default():
    spec = label([Choice("yes", aliases=("true",)), Choice("no", aliases=("false",))], value_type="boolean")
    assert ev.snap("True", spec) == "yes"
    bare = FieldSpec(name="flag", label="Flag", definition="Yes or no.", value_type="boolean",
                     grounding="assigned")
    assert ev.snap("No.", bare) == "no"
    assert ev.snap("not family friendly", bare) is None


def test_snap_non_answers():
    spec = label(["pub"])
    assert ev.snap("", spec) is None
    assert ev.snap(Error("timeout"), spec) is None
    assert ev.snap("pub", span()) is None                                  # a field with no choices


def _spec_choices(task_id: str) -> dict[str, list[str]]:
    """The declared choices of every label or boolean field of a frozen task spec (data only, no loader)."""
    data = json.loads((REPO / "tasks" / f"{task_id}.json").read_text("utf-8"))
    out = {}
    for f in data["fields"]:
        if f.get("choices"):
            out[f["name"]] = [c if isinstance(c, str) else c["value"] for c in f["choices"]]
    return out


def test_snap_every_real_choice_snaps_to_itself():
    # on the real label lists: each declared value, as written and in other case or wrapped in punctuation,
    # snaps to itself and never to a neighbor (77 banking labels, the e2e label fields)
    lists = [("intent", _spec_choices("banking77")["intent"], {})]
    lists += [(name, values, E2E.aliases.get(name, {})) for name, values in _spec_choices("e2e").items()]
    assert len(lists[0][1]) == 77
    for name, values, aliases in lists:
        spec = label(values, name=name, aliases=aliases)
        for v in values:
            for written in (v, v.upper(), f"\"{v}\"", f"{v}.", f"Label: {v}"):
                assert ev.snap(written, spec) == v, (name, written)


def test_snap_plain_word_labels_restored_only_by_the_unique_stem():
    # the plain-words rendering of the banking labels (underscores as spaces): steps 1 to 3 never undo it,
    # and the stem step restores some labels, always the right one, never a neighbor
    labels = _spec_choices("banking77")["intent"]
    spec = label(labels, name="intent")
    restored = {}
    for v in labels:
        plain = v.replace("_", " ")
        got = ev.snap(plain, spec)
        assert got in (None, v), (plain, got)
        if got is not None:
            restored[v] = plain
            assert ev.N(plain)[:ev.STEM_CHARS] == ev.N(v)[:ev.STEM_CHARS]
            others = [c for c in labels if c != v and ev.N(c)[:ev.STEM_CHARS] == ev.N(v)[:ev.STEM_CHARS]]
            assert not others                                               # the stem picks out one label
    assert 0 < len(restored) < len(labels)
    assert ev.snap("activate my card", spec) == "activate_my_card"           # unique stem "activ"
    assert ev.snap("card payment fee charged", spec) is None               # stem "card " is shared


# --------------------------------------------------------------------------- numbers (N3, M14)

@pytest.mark.parametrize("text,value", [
    ("1,234", 1234.0), ("3.125", 3.125), ("-3.5", -3.5), ("+7", 7.0), (" 42 ", 42.0), ("1,234,567.89", 1234567.89),
    ("0.5", 0.5), (".5", 0.5), ("5.", 5.0), ("12.50", 12.5), ("\u22123.5", -3.5), ("\uff11\uff12", 12.0),
    ("1,250.000", 1250.0),
])
def test_parse_number_default_profile(text, value):
    assert ev.parse_number(text, DEFAULT) == value


@pytest.mark.parametrize("text", ["1,23", "1,2345", "12 dollars", "$12", "five", "5 or 6", "", "-", "1.2.3",
                                  "1,234,56", "12e3"])
def test_parse_number_default_profile_refuses(text):
    assert ev.parse_number(text, DEFAULT) is None


@pytest.mark.parametrize("text,value", [
    ("50.000", 50000.0), ("50,000", 50000.0), ("Rp 50.000,-", 50000.0), ("Rp50.000,00", 50000.0),
    ("IDR 1.250.000", 1250000.0), ("50.000 IDR", 50000.0), ("rp 75.500", 75500.0), ("12.5", 12.5),
    ("50,00", 50.0), ("12.00", 12.0), ("-Rp 5.000", -5000.0), ("3.125", 3125.0),
    ("1,250.000", 1250000.0), ("1.234,567", 1234567.0), ("12,500.50", 12500.5),
    ("Rp. 50.000", 50000.0), ("Rp.50.000", 50000.0), ("RP. 1.250.000,-", 1250000.0),
])
def test_parse_number_receipt_profile(text, value):
    assert ev.parse_number(text, CORD) == value


def test_receipt_profile_mixed_group_marks_follow_the_number_note():
    # the cord profile: "," and "." are both group marks before exactly 3 digits. A one-mark-per-number grammar
    # read "1,250.000" as 1,250 with ".000" as decimals, 1250: a factor of 1000 off, silently
    assert ev.parse_number("1,250.000", CORD) == 1250000.0
    assert ev.numbers_in("TOTAL 1,250.000 CASH 2.000.000", CORD) == [1250000.0, 2000000.0]
    assert ev.presence("1250000", "TOTAL 1,250.000", number(CORD)) == (True, [])
    loose = NumberFormat(group_marks=(",", "."), group_needs_3_digits=False)
    assert ev.parse_number("1,23.5", loose) == 123.5                        # without the rule: one kind


def test_parse_number_too_long_for_a_float_is_not_a_number():
    # a degenerate reply (a run of hundreds of digits) used to read as infinity, and writing it back raised
    nines = "9" * 400
    assert float(nines) == float("inf")
    assert ev.parse_number(nines, DEFAULT) is None
    assert ev.parse_number(nines, DEFAULT, integer=True) is None
    assert ev.parse_number("-" + nines, CORD) is None
    assert ev.numbers_in(f"{nines} and 5", DEFAULT) == [5.0]
    assert ev.presence(nines, f"{nines} units", number(DEFAULT)) == (False, [nines])


def test_number_format_comes_from_the_profile_m14():
    # the same text reads differently under two profiles; nothing in the parser is locale-specific
    assert ev.parse_number("3.125", DEFAULT) == 3.125
    assert ev.parse_number("3.125", CORD) == 3125.0
    european = NumberFormat(decimal_mark=",", group_marks=(".",), currency_tokens=("EUR",))
    assert ev.parse_number("1.234,5 EUR", european) == 1234.5
    assert ev.parse_number("1,234", european) == 1.234
    loose = NumberFormat(group_needs_3_digits=False)
    assert ev.parse_number("1,23", loose) == 123.0
    assert ev.parse_number("1,23", DEFAULT) is None


def test_parse_number_integer():
    assert ev.parse_number("12", DEFAULT, integer=True) == 12.0
    assert ev.parse_number("12.0", DEFAULT, integer=True) == 12.0
    assert ev.parse_number("12.5", DEFAULT, integer=True) is None
    assert ev.parse_number("-0", DEFAULT) == 0.0


def test_parse_number_non_text():
    assert ev.parse_number(Error("timeout"), DEFAULT) is None
    assert ev.parse_number(BadFormat("12", "x"), DEFAULT) is None


def test_format_number_canonical_text():
    assert ev.format_number(50000.0) == "50000"
    assert ev.format_number(12.5) == "12.5"
    assert ev.format_number(-3.5) == "-3.5"
    assert ev.format_number(0.00001) == "0.00001"
    assert ev.format_number(-0.0) == "0"
    for text in ("1,234.56", "3.125", "-7", "0.1"):
        x = ev.parse_number(text, DEFAULT)
        assert ev.parse_number(ev.format_number(x), DEFAULT) == x
    with pytest.raises(ValueError):
        ev.format_number(float("nan"))


def test_numbers_in_default_profile():
    text = "It costs 1,234.50 at -3.5 degrees, pages 10-12, a pair 1,23 and gate B-19."
    assert ev.numbers_in(text, DEFAULT) == [1234.5, -3.5, 10.0, 12.0, 1.0, 23.0, 19.0]
    assert ev.numbers_in("no digits here", DEFAULT) == []
    assert ev.numbers_in("ratio 3.125", DEFAULT) == [3.125]
    assert ev.numbers_in("costs .5 more, model v.5", DEFAULT) == [0.5, 5.0]
    assert ev.numbers_in("+4 and -0", DEFAULT) == [4.0, 0.0]


def test_numbers_in_receipt_profile():
    text = "TOTAL Rp 50.000,00 CASH 100.000 CHANGE 50.000,- TAX 12.5 x2"
    assert ev.numbers_in(text, CORD) == [50000.0, 100000.0, 50000.0, 12.5, 2.0]


# --------------------------------------------------------------------------- split_list() (G7)

def test_split_list_on_the_declared_separator_only():
    spec = listing()
    assert ev.split_list("Fast food and drinks; Italian", spec) == ["Fast food and drinks", "Italian"]
    assert ev.split_list("Smith, Jones and Sons", spec) == ["Smith, Jones and Sons"]
    assert ev.split_list("a;b ; c;; ", spec) == ["a", "b", "c"]
    assert ev.split_list(" x ", spec) == ["x"]
    assert ev.split_list("", spec) == []
    assert ev.split_list([" a ", "", "b"], spec) == ["a", "b"]


def test_split_list_other_separators():
    assert ev.split_list("red / green/blue", listing(separator=" / ")) == ["red", "green", "blue"]
    assert ev.split_list("one\ntwo\n", listing(separator="\n")) == ["one", "two"]
    assert ev.split_list("a; b", listing(separator="")) == ["a; b"]


def test_split_list_word_separator_matches_whole_words_only():
    # a separator that is a word: stripped of its spaces and matched anywhere, " and " cut "candy" into "c", "y"
    assert ev.split_list("candy and cola", listing(separator=" and ")) == ["candy", "cola"]
    assert ev.split_list("Anderson and Sandra", listing(separator=" and ")) == ["Anderson", "Sandra"]
    assert ev.split_list("orange or lemon", listing(separator=" or ")) == ["orange", "lemon"]
    assert ev.split_list("salt and/or pepper", listing(separator="/")) == ["salt and", "or pepper"]
    spec = listing(separator=" and ")
    assert ev.presence("candy and cola", "We sell candy, cola and tea.", spec) == (True, [])


# --------------------------------------------------------------------------- same()

def test_same_labels_after_snap():
    eat = e2e_label("eatType", ["restaurant", "pub", "coffee shop"])
    assert ev.same(eat, "Coffee Shop", "coffee shop")
    assert ev.same(eat, "coffeeshop", "coffee shop")
    assert not ev.same(eat, "pub", "restaurant")
    assert ev.same(eat, "a diner", "A Diner")                               # neither snaps: text equality
    assert not ev.same(eat, "a diner", "pub")


def test_same_numbers_by_value():
    assert ev.same(number(CORD), "50.000", "50000")
    assert ev.same(number(CORD), "Rp 50.000,-", "50,000")
    assert ev.same(number(DEFAULT), "12.50", "12.5")
    assert not ev.same(number(DEFAULT), "12", "21")
    assert not ev.same(number(DEFAULT), "3.125", "3125")


def test_same_text_by_n_or_jaccard():
    spec = span()
    assert ev.same(spec, "The \u201cBlue Kettle\u201d", "the \"blue kettle\"")
    assert ev.same(spec, "The Blue Kettle", "Blue Kettle")                 # function words do not count
    assert not ev.same(spec, "18 May", "19 May")                           # short tokens count
    assert not ev.same(spec, "red green blue cyan", "red green blue magenta yellow")   # 3 / 6 = 0.5
    assert ev.same(spec, "1,234", "1234")                                  # one number each: by value


def test_same_jaccard_threshold_from_config():
    spec = span()
    three_of_five = ("alpha beta gamma delta", "alpha beta gamma epsilon")      # 3 / 5 = 0.6
    two_of_four = ("alpha beta gamma", "alpha beta delta")                      # 2 / 4 = 0.5
    assert ev.same(spec, *three_of_five)
    assert not ev.same(spec, *two_of_four)
    with config.override({"SAME_JACCARD": 0.5}):
        assert ev.same(spec, *two_of_four)
    with config.override({"SAME_JACCARD": 0.7}):
        assert not ev.same(spec, *three_of_five)


def test_same_default_sees_a_narrowed_value_as_changed_lenient_does_not():
    spec = span()
    sentence, core = "The tower was finished in 1889 after two years", "1889"
    assert not ev.same(spec, sentence, core)
    assert ev.same(spec, sentence, core, lenient=True)                    # containment
    assert not ev.same(spec, "Blue Kettle", "Kettle")
    assert ev.same(spec, "Blue Kettle", "Kettle", lenient=True)            # token subset
    assert not ev.same(spec, "Blue Kettle", "Red Lamp", lenient=True)


def test_same_default_still_reads_a_small_completion_as_unchanged():
    # the 0.6 Jaccard of 1.9 applies to the default too: adding or dropping one token of three is "the same"
    spec = span()
    assert ev.same(spec, "Blue Kettle", "The Blue Kettle Inn")               # 2 / 3
    assert ev.same(spec, "Norman conquest of England", "Norman conquest")    # 2 / 3
    assert not ev.same(spec, "Kettle", "Blue Kettle")                        # 1 / 2


def test_same_errors_bad_format_and_empty():
    spec = span()
    assert not ev.same(spec, Error("timeout"), Error("timeout"))
    assert not ev.same(spec, Error("timeout"), "x")
    assert not ev.same(spec, "", Error("timeout"))
    assert ev.same(spec, BadFormat("twelve", "not a number"), BadFormat("Twelve", "not a number"))
    assert not ev.same(spec, BadFormat("twelve", "not a number"), "twelve")
    assert ev.same(spec, "", "")
    assert ev.same(listing(), "", [])
    assert not ev.same(spec, "", "x")
    assert not ev.same(spec, "x", "  ")


def test_same_lists_entry_by_entry():
    spec = listing()
    assert ev.same(spec, "lamps; kettles", ["kettles", "lamps"])           # order free
    assert ev.same(spec, "lamps;kettles", "lamps; kettles")
    assert not ev.same(spec, "lamps; kettles", "lamps; stools")
    assert not ev.same(spec, "lamps; kettles", "lamps")
    assert ev.same(spec, "lamps; kettles", "lamps", lenient=True)          # a shared entry
    assert not ev.same(spec, "lamps", "stools", lenient=True)
    labels = listing(item_type="label", choices=("in stock", "sold out"))
    assert ev.same(labels, "In Stock; sold out", ["sold out", "in stock"])
    assert ev.same(listing(), "Fast food and drinks", "fast food and drinks")   # G7: one entry, not three


def test_as_text():
    assert ev.as_text(["a", "b"], listing()) == "a; b"
    assert ev.as_text(["a", "b"], listing(separator=" / ")) == "a / b"
    assert ev.as_text("x", span()) == "x"
    assert ev.as_text(Error("timeout"), span()) == "timeout"


# --------------------------------------------------------------------------- the module

def test_module_is_complete_and_ascii():
    source = (REPO / "checked_reasons" / "evidence.py").read_text("utf-8")
    assert "NotImplementedError" not in source
    assert all(ord(ch) < 128 for ch in source)
    for name in ev.__all__:
        assert hasattr(ev, name), name
