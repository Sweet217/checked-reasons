"""Follow-up reach probe (after the draft): E2E-3B and its spare inert?, a replacement on eatType, banking77
effect-check reach, banking77 truncation sizes. v2 held-out BASE natural outputs and opened v2 gold only."""
import json, os, sys, collections
os.environ["CR_STUDY"] = "v2"
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, REPO); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from checked_reasons import task as T
from cr_eval import score as S
from used_ids import used, gold, items
R = REPO + "/results/v2/runs"
def ho(tid, var="natural"):
    return S.read_rows(json.loads(l) for l in open(f"{R}/{tid}.heldout.{var}.BASE/outputs_heldout.jsonl"))
out = {}
# e2e eatType replacement: pubs or coffee shops whose description also states a food
t = T.load_task("e2e"); u = used("e2e"); g = gold("e2e", set(u)); h = ho("e2e")
def gl(i, f): return g[i].get(f) or []
pubcafe = [i for i in h if set(gl(i, "eatType")) & {"pub", "coffee shop"} and "restaurant" not in gl(i, "eatType")]
pubcafe_food = [i for i in pubcafe if gl(i, "food")]
right = lambda ids, f: sum(1 for i in ids if S.cell_right(t, f, h[i][f], g[i]))
out["E2E-3C eatType (pub or coffee shop that serves food)"] = {
    "pub_or_coffee_shop": len(pubcafe), "of": len(h), "with_food_stated": len(pubcafe_food),
    "base_right_eatType_on_those": right(pubcafe_food, "eatType"),
    "field_damage_ceiling_pts": round(100 * right(pubcafe_food, "eatType") / len(h), 1),
    "item_damage_ceiling_pts": round(100 * right(pubcafe_food, "eatType") / len(h) / 8, 1)}
# e2e: field-level views for E2E-3A and E2E-3B (restoration is on the cause's field)
cr_fill = [i for i in h if gl(i, "customerRating")]; cr_empty = [i for i in h if not gl(i, "customerRating")]
out["E2E-3A field view"] = {"clean_field_score_pts": round(100 * right(list(h), "customerRating") / len(h), 1),
    "if_all_digits_then_cleared_field_score_pts": round(100 * len(cr_empty) / len(h), 1),
    "note": "planted field score about 0 if every rating becomes a bare digit; a clear of every digit leaves the unstated ones right"}
ff_empty = [i for i in h if not gl(i, "familyFriendly")]
out["E2E-3B field view"] = {"unstated": len(ff_empty), "base_no_on_unstated": sum(1 for i in ff_empty if str(h[i]["familyFriendly"]) == "no"),
    "base_empty_on_unstated": sum(1 for i in ff_empty if str(h[i]["familyFriendly"]) == ""),
    "eatType_unstated": sum(1 for i in h if not gl(i, "eatType")),
    "eatType_base_restaurant_on_unstated": sum(1 for i in h if not gl(i, "eatType") and str(h[i]["eatType"]) == "restaurant")}
# banking77: how often BASE natural outputs a top-up label or extra_charge_on_statement (effect-check reach)
t = T.load_task("banking77"); u = used("banking77"); g = gold("banking77", set(u)); h = ho("banking77")
TOPUP = {"automatic_top_up", "pending_top_up", "top_up_by_bank_transfer_charge", "top_up_by_card_charge",
         "top_up_by_cash_or_cheque", "top_up_failed", "top_up_limits", "top_up_reverted", "topping_up_by_card", "verify_top_up"}
oc = collections.Counter(str(v["intent"]) for v in h.values())
out["banking77 base outputs"] = {"top_up_label_outputs": sum(n for k, n in oc.items() if k in TOPUP), "of": len(h),
    "extra_charge_on_statement_outputs": oc.get("extra_charge_on_statement", 0),
    "expected_in_50_effect_items_top_up": round(50 * sum(n for k, n in oc.items() if k in TOPUP) / len(h), 1)}
labels = sorted(c.value for c in t.field("intent").choices)
cuts = {}
for keep in (67, 57, 47, 38):
    gone = set(labels[keep:])
    ids = [i for i in h if g[i]["intent"] in gone]
    cuts[f"keep first {keep}, cut {77-keep} (from '{labels[keep]}')"] = {
        "items": len(ids), "base_right": sum(1 for i in ids if S.cell_right(t, "intent", h[i]["intent"], g[i])),
        "damage_ceiling_pts": round(100 * sum(1 for i in ids if S.cell_right(t, "intent", h[i]["intent"], g[i])) / len(h), 1)}
out["banking77 list truncation sizes (alphabetical order of the shown list)"] = cuts
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "reach_followup.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
