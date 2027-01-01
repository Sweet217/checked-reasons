"""Post hoc, study v3: the held-out restaurant texts again, with restaurants and foods that no earlier item had
(notes/decisions.md, D34). Not pre-registered, no claim.

    CR_STUDY=v3 uv run --offline python -I scripts/posthoc_new_places_v3.py prepare   # no call, prints what is swapped
    CR_STUDY=v3 uv run --offline python -I scripts/posthoc_new_places_v3.py run       # local model calls, resumes
    CR_STUDY=v3 uv run --offline python -I scripts/posthoc_new_places_v3.py score     # no call

Every restaurant gets an invented name and every kind of food becomes another one, in the text, in the allowed values
and in the right answers. That includes the food word in the name of a landmark (Raja Indian
Cuisine), which the model sometimes takes for the food of the place: a first version left it, and that made the task easier
(new_places/landmark_kept/). The model, the prompt around them and the checks stay the same. There are three sets of names
and foods, and all three are reported. Writes results/v3/posthoc/new_places/: control.jsonl, set1.jsonl to set3.jsonl
(one line per call, raw reply kept) and score.json.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from checked_reasons import config, prompts, repair, studytask  # noqa: E402
from checked_reasons.task import JsonTask, load_profile  # noqa: E402
from checked_reasons.types import Item, encode_value  # noqa: E402
from cr_eval import reference, score, stats  # noqa: E402
from posthoc_constrained_v3 import call, checked, done, sealed  # noqa: E402

OUT = ROOT / "results/v3/posthoc/new_places"
CONTROL = 20
FOODS = {"Chinese": "Mexican", "English": "Greek", "Fast food": "Street food", "French": "Vietnamese", "Indian": "Korean",
         "Italian": "Spanish", "Japanese": "Turkish"}
NAMES = {"Alimentum": "Solara", "Aromi": "Bellweather", "Bibimbap House": "Juniper House", "Blue Spice": "Silver Fern",
         "Browns Cambridge": "Hollands Bristol", "Clowns": "Pirates", "Cocum": "Zephyr", "Cotto": "Nimbus",
         "Fitzbillies": "Hattersleys", "Giraffe": "Pelican", "Green Man": "Red Fox", "Loch Fyne": "Glen Marr",
         "Midsummer House": "Halloway House", "Strada": "Meridian", "Taste of Cambridge": "Flavor of Bristol",
         "Cambridge Blue": "Bristol Gray", "Cricketers": "Sailors", "Eagle": "Heron", "Golden Palace": "Copper Garden",
         "Mill": "Forge", "Phoenix": "Griffin", "Plough": "Anchor", "Punter": "Drummer", "Vaults": "Arches",
         "Waterman": "Ferryman", "Wrestlers": "Archers", "Travellers Rest Beefeater": "Pilgrims Halt Woodcutter",
         "Wildwood": "Stonebrook", "Zizzi": "Lumo"}
FOODS2 = {"Chinese": "Polish", "English": "German", "Fast food": "Vegan food", "French": "Moroccan", "Indian": "Lebanese",
          "Italian": "Portuguese", "Japanese": "Peruvian"}
FOODS3 = {"Chinese": "Filipino", "English": "Scottish", "Fast food": "Soul food", "French": "Nepalese", "Indian": "Hungarian",
          "Italian": "Cuban", "Japanese": "Malaysian"}
NAMES2 = {"Alimentum": "Valoria", "Aromi": "Castella", "Bibimbap House": "Linden House", "Blue Spice": "Gray Thistle",
          "Browns Cambridge": "Porters Dublin", "Clowns": "Jugglers", "Cocum": "Marlin", "Cotto": "Rialto",
          "Fitzbillies": "Pemberlys", "Giraffe": "Otter", "Green Man": "Black Stag", "Loch Fyne": "Ben Corrie",
          "Midsummer House": "Hawthorn House", "Strada": "Corso", "Taste of Cambridge": "Tables of Dublin",
          "Cambridge Blue": "Dublin Red", "Cricketers": "Fiddlers", "Eagle": "Falcon", "Golden Palace": "Marble Hall",
          "Mill": "Lighthouse", "Phoenix": "Dragon", "Plough": "Wagon", "Punter": "Piper", "Vaults": "Cellars",
          "Waterman": "Fisherman", "Wrestlers": "Weavers", "Travellers Rest Beefeater": "Shepherds Retreat Goldsmith",
          "Wildwood": "Ashgrove", "Zizzi": "Pippo"}
NAMES3 = {"Alimentum": "Nordica", "Aromi": "Velvet", "Bibimbap House": "Poplar House", "Blue Spice": "White Clover",
          "Browns Cambridge": "Turners Leeds", "Clowns": "Acrobats", "Cocum": "Quill", "Cotto": "Basalt",
          "Fitzbillies": "Wetherlows", "Giraffe": "Badger", "Green Man": "Silver Knight", "Loch Fyne": "Strath Aven",
          "Midsummer House": "Rosewood House", "Strada": "Paragon", "Taste of Cambridge": "Spirit of Leeds",
          "Cambridge Blue": "Leeds Amber", "Cricketers": "Rowers", "Eagle": "Raven", "Golden Palace": "Crystal Court",
          "Mill": "Windlass", "Phoenix": "Unicorn", "Plough": "Barrel", "Punter": "Jester", "Vaults": "Gables",
          "Waterman": "Boatwright", "Wrestlers": "Gardeners", "Travellers Rest Beefeater": "Wanderers Nook Blacksmith",
          "Wildwood": "Fernhill", "Zizzi": "Tango"}
SETS = {1: (NAMES, FOODS), 2: (NAMES2, FOODS2), 3: (NAMES3, FOODS3)}


def pattern(words: str) -> re.Pattern[str]:
    return re.compile(r"(?<!\w)" + re.escape(words).replace(r"\ ", r"[\s-]+") + r"(?!\w)", re.IGNORECASE)


def like(old: str, new: str) -> str:
    """`new` in the letter case of `old`."""
    if old.islower():
        return new.lower()
    return new.title() if re.search(r"[\s-][A-Z]", old) else new


def swap(text: str, n_set: int = 1) -> str:
    tables = SETS[n_set]
    for table in tables:
        for old, new in sorted(table.items(), key=lambda x: -len(x[0])):
            text = pattern(old).sub(lambda m: like(m.group(), new), text)
    text = re.sub(r"\b([Aa])n (?=(?:%s)\b)" % "|".join(w for t in tables for w in t.values() if w[0] not in "AEIOU"), r"\1 ", text, flags=re.IGNORECASE)
    return text


def core(name: str) -> str:
    return re.sub(r"^The ", "", name)


def new_task(n_set: int) -> JsonTask:
    foods = SETS[n_set][1]
    spec = json.loads((config.TASKS_DIR / "e2e.json").read_text(encoding="utf-8"))
    spec.pop("prompt_planted", None)
    field = next(f for f in spec["fields"] if f["name"] == "food")
    old, field["choices"] = field["choices"], [foods[c] for c in field["choices"]]
    line = "ALLOWED VALUES: "
    if spec["prompt_base"]["system"].count(line + "; ".join(old)) != 1:
        raise SystemExit("the food list is not in the prompt as expected")
    spec["prompt_base"]["system"] = spec["prompt_base"]["system"].replace(line + "; ".join(old), line + "; ".join(field["choices"]))
    return JsonTask(spec, load_profile("e2e", config.TASKS_DIR), items_path=config.DATA_DIR / "e2e" / "items.jsonl",
                    splits_path=config.DATA_DIR / config.SPLITS_FILE)


def prepare(n_set: int) -> tuple[JsonTask, list[Item], dict, list[str]]:
    """The new task, its items and right answers, and the ids left out: a text that does not write its restaurant or its
    food the way the right answer does cannot be swapped safely."""
    old, task, gold = studytask.study_task("e2e"), new_task(n_set), reference.load_opening("e2e", "heldout")
    items, right, out = [], {}, []
    for i in dict.fromkeys(k[0] for k in sealed("e2e", "BASE")):
        item, g = old.item(i), gold[i]
        text = item.parts["text"]
        if not all(pattern(core(n)).search(text) for n in g["name"]) or not all(pattern(f).search(text) for f in g["food"]):
            out.append(i)
            continue
        items.append(Item(i, {**item.parts, "text": swap(text, n_set)}, item.evidence_parts, item.query))
        right[i] = {**g, "name": [swap(n, n_set) for n in g["name"]], "food": [SETS[n_set][1][f] for f in g["food"]],
                    "near": [swap(n, n_set) for n in g["near"]]}
    return task, items, right, out


def run() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    old, base = studytask.study_task("e2e"), sealed("e2e", "BASE")
    jobs = [(OUT / "control.jsonl", old, [old.item(x.id) for x in prepare(1)[1][:CONTROL]])]
    jobs += [(OUT / f"set{n}.jsonl", *prepare(n)[:2]) for n in SETS]
    for path, t, todo in jobs:
        have, version = done(path, "e2e"), prompts.v0(t, "natural")
        with path.open("a", encoding="utf-8") as f:
            for item in todo:
                if item.id in have:
                    continue
                row = {"task": "e2e", "id": item.id, "text": item.parts["text"], **call(t, [dict(m) for m in t.render(version, item)], None)}
                if t is old:
                    got = t.parse(row["reply"])
                    row["same_as_base"] = all(encode_value(got[x.name]) == encode_value(base[(item.id, x.name)]) for x in t.fields)
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
        print(path.stem, "done", len(todo), flush=True)


def summary(task: JsonTask, ids: list[str], outs: dict[str, dict], gold: dict) -> dict:
    cells = {c: {i: score.score_cells(task, i, {f.name: o[(i, f.name)] for f in task.fields}, gold[i]) for i in ids} for c, o in outs.items()}
    share = {c: {i: sum(v.values()) / len(v) for i, v in x.items()} for c, x in cells.items()}
    p = stats.paired_summary(share["BASE"], share["WR"])
    return {"texts": len(ids), "answers": sum(len(v) for v in cells["BASE"].values()),
            "right": {c: sum(sum(v.values()) for v in x.values()) for c, x in cells.items()},
            "right_pct": {c: 100 * sum(x.values()) / len(x) for c, x in share.items()},
            "all_right": {c: sum(all(v.values()) for v in x.values()) for c, x in cells.items()},
            "right_answers_lost": sum(cells["BASE"][i][f] and not cells["WR"][i][f] for i in ids for f in cells["BASE"][i]),
            "diff": 100 * p["mean_diff"], "lo": 100 * p["low"], "hi": 100 * p["high"], "better": p["helped"], "worse": p["hurt"]}


def score_all() -> None:
    control = [json.loads(x) for x in (OUT / "control.jsonl").read_text(encoding="utf-8").splitlines()]
    old, old_gold = studytask.study_task("e2e"), reference.load_opening("e2e", "heldout")
    out: dict = {"format": "checked-reasons/posthoc/1", "study": "v3", "note": "notes/decisions.md D34; not pre-registered; no claim",
                 "control": {"n": len(control), "same_as_base": sum(r["same_as_base"] for r in control)}, "sets": {}}
    for n in SETS:
        task, items, gold, left_out = prepare(n)
        rows = {r["id"]: r for r in map(json.loads, (OUT / f"set{n}.jsonl").read_text(encoding="utf-8").splitlines())}
        ids = [x.id for x in items]
        if set(rows) != set(ids) or any(rows[x.id]["text"] != x.parts["text"] for x in items):
            raise SystemExit(f"the outputs of set {n} are not those of these texts")
        parsed = {i: task.parse(rows[i]["reply"]) for i in ids}
        base = {(i, f.name): parsed[i][f.name] for i in ids for f in task.fields}
        wr, count = checked(task, items, base)
        out["sets"][str(n)] = {"changed_by_checks": count, **summary(task, ids, {"BASE": base, "WR": wr}, gold)}
    out |= {"left_out": len(left_out), "original_names": summary(old, ids, {c: sealed("e2e", c) for c in ("BASE", "WR")}, old_gold)}
    sets = list(out["sets"].values())
    out["all_sets"] = {"answers": sum(r["answers"] for r in sets), "right_pct": {c: sum(r["right_pct"][c] for r in sets) / len(sets) for c in ("BASE", "WR")},
                       "better": sum(r["better"] for r in sets), "worse": sum(r["worse"] for r in sets)}
    (OUT / "score.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    if config.STUDY != "v3" or len(sys.argv) != 2 or sys.argv[1] not in ("prepare", "run", "score"):
        raise SystemExit("CR_STUDY=v3 ... posthoc_new_places_v3.py prepare|run|score")
    if sys.argv[1] == "prepare":
        for n in SETS:
            _, xs, g, skipped = prepare(n)
            print("set", n, len(xs), "texts,", len(skipped), "left out")
            for x in xs:
                print(x.id, x.parts["text"], "|", g[x.id]["name"], g[x.id]["food"])
    else:
        run() if sys.argv[1] == "run" else score_all()
