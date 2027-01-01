# Data attribution

The code in this repository is MIT licensed ([LICENSE](LICENSE)). The four datasets below are not covered by that
license; each keeps its own. By default the repository holds no data file of theirs: only item ids, the build
scripts, the pinned source URLs, the sha256 of every downloaded file and the 77 label strings of Banking77's
`categories.json` (verbatim in `tasks/banking77.json` and `tasks/prompts/banking77.base_prompt.txt`, with spaces
for underscores in `tasks/prompts/banking77.planted_prompt.txt`), which stay under CC BY 4.0. The data is rebuilt
exactly from the sources below, under their licenses. If derived subsets are ever committed, each stays under its
dataset's license (the SQuAD 2.0 and E2E subsets under CC BY-SA 4.0) and is listed here.

The run records do quote the datasets. The records under `results/` and the gateway call logs
(`results/calls/night1.jsonl.gz`, `results/v2/calls/v2.jsonl.gz` and `results/v3/calls/v3.jsonl.gz`, every prompt and
answer) contain the items' text and the label lists, in the
prompts the models were sent and in the judges' quotes. ORACLE's feedback requests in v1's call log (20 calls in
the `<task>.fold1.<variant>.ORACLE` runs, made after the dev opening) also show dev-fold gold values, and ORACLE's
answers, in the call log and in its `reflect_rounds.jsonl`, can repeat some of them. No held-out gold is in any
record.

The MIT license does not cover the dataset text in these records. A record that quotes SQuAD 2.0 or E2E text is
shared under CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/). A record that quotes only Banking77 or
CORD text is shared under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). The call logs of v1 and v2 quote all four
and v3's quotes E2E, Banking77 and CORD; each is shared as a whole under CC BY-SA 4.0. The credits below apply to every such record.

The creators of each dataset are credited at the source pages linked below, which name them; the dataset's
publication is given for citation. Every source URL is pinned to a commit or revision. No warranty is given for
the data, as the licenses state.

## SQuAD 2.0 (task `squad2`)

- What is used: the official development set, `dev-v2.0.json`.
- Source (pinned): https://raw.githubusercontent.com/rajpurkar/SQuAD-explorer/240e165ab706d95bd4323653bb92421f446208cf/dataset/dev-v2.0.json
- Dataset page: https://rajpurkar.github.io/SQuAD-explorer/
- License: CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/), as stated on the dataset page. The
  source repository's own LICENSE file (MIT) covers its website code, not the dataset.
- Publication: "Know What You Don't Know: Unanswerable Questions for SQuAD", ACL 2018,
  https://arxiv.org/abs/1806.03822
- The paragraphs are excerpts of English Wikipedia articles (the article titles are in the source file), written by
  Wikipedia's contributors under CC BY-SA, which the dataset's license carries on.
- Modifications: one question per paragraph is chosen with a fixed seed; the paragraph and the question are used
  verbatim as the input; the answers and the unanswerable flag are kept apart as the reference, read only for
  scoring.

## E2E NLG, cleaned version (task `e2e`)

- What is used: `cleaned-data/devel-fixed.no-ol.csv` and `cleaned-data/test-fixed.csv`.
- Source (pinned): https://raw.githubusercontent.com/tuetschek/e2e-cleaning/164acdf986146d76f18893b3de9488725deda4c2/cleaned-data/devel-fixed.no-ol.csv
  and https://raw.githubusercontent.com/tuetschek/e2e-cleaning/164acdf986146d76f18893b3de9488725deda4c2/cleaned-data/test-fixed.csv
- Project pages: https://github.com/tuetschek/e2e-cleaning (the cleaned version) and
  https://github.com/tuetschek/e2e-dataset (the original E2E dataset).
- License: CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/), the license of the E2E data; the
  cleaning repository has no license file of its own.
- Publications: "The E2E Dataset: New Challenges For End-to-End Generation", SIGDIAL 2017,
  https://arxiv.org/abs/1706.09254; "Semantic Noise Matters for Neural Natural Language Generation", INLG 2019 (the
  cleaned version), https://aclanthology.org/W19-8652/
- Modifications: the human-written text (`ref`) is the input; the meaning representation (`mr`) is parsed into
  eight fields and kept apart as the reference.
- Changed texts: `results/v3/posthoc/new_places/` holds 399 test texts in which the restaurant names and the kinds of
  food were replaced by others (decision D34). They are shared under the same license.

## Banking77 (task `banking77`)

- What is used: `banking_data/train.csv`, `banking_data/test.csv` and `banking_data/categories.json`.
- Source (pinned): https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/57ec275d8078af65b7731c2a98be812d844a6d6b/banking_data/
- Repository: https://github.com/PolyAI-LDN/task-specific-datasets
- License: CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/).
- Publication: "Efficient Intent Detection with Dual Sentence Encoders", NLP4ConvAI workshop, 2020.
- Modifications: the message text is the input; the label is kept apart as the reference; label strings are kept
  exactly as shipped.

## CORD v2 (task `cord`)

- What is used: the `ground_truth` column of the six parquet files under `data/` (train, validation, test), read
  with HTTP range requests; the receipt images are never fetched.
- Source (pinned): https://huggingface.co/datasets/naver-clova-ix/cord-v2 at revision
  7f0115a4b758a71d6473b8d085751692da2fef98
- Repository: https://github.com/clovaai/cord
- License: CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/).
- Publication: "CORD: A Consolidated Receipt Dataset for Post-OCR Parsing", Document Intelligence Workshop at
  NeurIPS 2019.
- Modifications: the receipt text is rebuilt from each receipt's word annotations (the words of `valid_line`
  grouped by row, rows in row order, words left to right by their left edge, one space between words, one line per
  row); the summary amounts of `gt_parse` (subtotal, service charge, tax, total, cash, change, item count) are kept
  apart as the reference.
