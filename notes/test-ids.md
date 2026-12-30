# Design ids named by the tests

The tests in `tests/` name some design choices by a short id, in a test's name, its docstring or the section
comment above it. The paper's appendix table "Design choices and the tests that show them" lists, for each id, how
many tests name it and the first two (paper/build.py reads the ids from the test files). Each line below says what
the code does now. Setting names are those of `checked_reasons/config.py`.

## The shown input and the critic's reply

- F05: On an input longer than WHOLE_INPUT_MAX_CHARS characters, the critic judges an empty value on the passage retrieval ranks first for the field; a shorter input is shown whole.
- F06: A filled value that cannot be located in a long input is also judged on the ranked passage.
- F07: A located value is judged on a window of the raw input around it, WINDOW_BEFORE characters before and WINDOW_AFTER after, with the edges moved to word boundaries. Locating folds case, spacing and typography, and reads numbers by value.
- F08: A critic reply with no JSON object, or with a verdict that is unknown or not on the field's menu, is unparsed, and so is a failed call. An unparsed critique is never ok and is left out of every accepted set and every denominator.
- F09: A critic fault is checked only with a non-empty quote found in the input or with a code witness; a fault without a quote stays unchecked.
- F10: The whole quote is checked, normalized and word bounded, in the window the critic was shown and in the input. A part of a word is no quote, and a quote over QUOTE_MAX_WORDS words is not found.
- G11: A value at offset 0 of the input is located.

## Induction and staging

- F11: The shape test of a pattern needs at least MIN_SUPPORT distinct accepted values; copies count once.
- F12: A pattern's hit rate is measured on the rejected values that did not seed it.
- F13: The hit rate and the false-fire limit of the shape test are settings (HIT_RATE, MAX_FALSE_FIRE).
- F14: An inducer reply that cannot be read is recorded, and the rule goes on without a shape, under the revolt guard.
- F19: A text refused in a field is not staged again in that field while the field's block is unchanged; a refusal for failed calls is not final.
- G5: The revolt guard measures a recovery verdict over the outputs it applies to (the empty ones), not over the filled ones.
- M5: Support-kind rules are candidates like type-kind rules; the keep rule's kind check (K6) decides what they may do.
- M9: A wrong_field cluster splits by the other field it names. A contradicted cluster on a label field does not split by pair; its rule lists every checked pair, with the choices' descriptions where the spec gives them.
- M10: An unreadable task reply is bad_format on every field and counts as one incident per item; reply keys match a field by name or label, with case and spacing folded.

## Calls, caches and peers

- F23: The second read is cached by its full request, the model included; with SECOND_ANSWER off no second read is made.
- F24: A critic request the same as an earlier one, in every part, is answered from the cache.
- F25: The confirmation call drops the peers line and keeps the input text the first critique was shown.
- M4: One second read per fold, of every field at once, serves every condition of that fold.
- M6: The critic's peers come from the run's own v0 outputs; at most PEERS are shown, each cut to PEER_CHARS characters.

## Presence, lists and numbers

- F22: Presence is word bounded: "USA" is not present in "usage".
- G1: A value with a true head and an invented tail is not present: presence reads the whole value.
- G7: A list splits on the field's declared separator only, and a word separator matches whole words only.
- G10: A value with no token of PRESENCE_MIN_TOKEN_CHARS or more characters is present only by word-bounded containment, or as a number read by value.
- M14: The number format (decimal mark, group marks, currency tokens) comes from the task's parse profile; nothing in the parser is set for one locale.
- N1: Snapping an answer to an allowed value tries an exact match before any contained one, and among contained choices the longest wins, never the first in list order.
- N2: The parse profile's aliases apply before snapping and before presence, so "city center" snaps to "city centre".
- N3: One number parser, set by the task's parse profile, reads numbers for every role.

## Retrieval

- G3: Each retrieval passage is one verbatim span of the raw input, at most PASSAGE_WIDTH characters around the best chunk, with edges that never cut a word or a number. Separate passages share no character.
- G4: A retrieval score counts each distinct query term once, repeats weigh less, and a tie goes to the earliest chunk.
- G8: The retrieval stop list holds function words only.
- G9: Retrieval tokens are normalized Unicode words of any script, so retrieval works on text in other scripts.
