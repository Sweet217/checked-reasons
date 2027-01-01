"""scripts/posthoc_new_places_v3.py: the swap changes the restaurant and the food and nothing else."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import posthoc_new_places_v3 as np3  # noqa: E402


def test_swap_changes_names_and_foods_in_the_letter_case_of_the_text():
    assert np3.swap("The Cricketers is an Italian pub.") == "The Sailors is a Spanish pub."
    assert np3.swap("the cricketers serves fast food and FRENCH wine") == "the sailors serves street food and Vietnamese wine"
    assert np3.swap("Fast Food at Blue Spice's place") == "Street Food at Silver Fern's place"


def test_swap_changes_the_food_word_of_a_landmark_and_leaves_other_words_alone():
    assert np3.swap("Aromi, near Raja Indian Cuisine, is an average place by the riverside.") == \
        "Bellweather, near Raja Korean Cuisine, is an average place by the riverside."
    assert np3.swap("A million cottages near Burger King") == "A million cottages near Burger King"


def test_the_new_words_are_not_old_ones_and_each_is_used_once():
    for table in (np3.NAMES, np3.FOODS):
        assert len(set(table.values())) == len(table) and not set(table.values()) & set(table)
