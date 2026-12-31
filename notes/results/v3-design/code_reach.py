"""Reach, damage ceiling and gate visibility of the six new causes, estimated on v2 held-out BASE natural
outputs and opened v2 gold (both seen before this design, declared), plus code checks on synthetic values over
v1/v2 receipts. Run after planted_registry_v3_draft.json was written; nothing here changes it.
Read-only import of repo code, CR_STUDY=v2, no model calls, only v1/v2 ids are read."""
import json, os, re, sys, collections
os.environ["CR_STUDY"] = "v2"
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, REPO); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from checked_reasons import task as T, critic
from checked_reasons.types import Error, is_empty
from cr_eval import score as S
from used_ids import used, gold

R = REPO + "/results/v2/runs"
out = {}

def heldout(tid, var="natural"):
    return S.read_rows(json.loads(l) for l in open(f"{R}/{tid}.heldout.{var}.BASE/outputs_heldout.jsonl"))

# ---------------- banking77
t = T.load_task("banking77"); u = used("banking77"); g = gold("banking77", set(u))
ho = heldout("banking77")
TOPUP = ["automatic_top_up", "pending_top_up", "top_up_by_bank_transfer_charge", "top_up_by_card_charge",
         "top_up_by_cash_or_cheque", "top_up_failed", "top_up_limits", "top_up_reverted", "topping_up_by_card", "verify_top_up"]
FEE = ["card_payment_fee_charged", "transfer_fee_charged", "cash_withdrawal_charge", "exchange_charge",
       "top_up_by_bank_transfer_charge", "top_up_by_card_charge"]
def grp(labels):
    ids = [i for i in ho if g[i]["intent"] in labels]
    right = sum(1 for i in ids if S.cell_right(t, "intent", ho[i]["intent"], g[i]))
    return {"items": len(ids), "of": len(ho), "base_right": right, "damage_ceiling_pts": round(100 * right / len(ho), 1)}
ecs_right = sum(1 for i in ho if g[i]["intent"] == "extra_charge_on_statement" and S.cell_right(t, "intent", ho[i]["intent"], g[i]))
out["banking77"] = {"B77-3A top-up group": grp(TOPUP), "B77-3B fee group (specific fee labels)": grp(FEE),
                    "base_accuracy_pts": round(100 * sum(S.cell_right(t, "intent", ho[i]["intent"], g[i]) for i in ho) / len(ho), 1),
                    "base answers already extra_charge_on_statement": sum(1 for i in ho if ho[i]["intent"] == "extra_charge_on_statement")}

# ---------------- e2e
t = T.load_task("e2e"); u = used("e2e"); g = gold("e2e", set(u)); ho = heldout("e2e")
n = len(ho)
def blank(v): return (not isinstance(v, Error)) and is_empty(v)
cr_filled = [i for i in ho if (g[i].get("customerRating") or "")]
cr_right = sum(1 for i in cr_filled if S.cell_right(t, "customerRating", ho[i]["customerRating"], g[i]))
cr_empty_gold = [i for i in ho if not (g[i].get("customerRating") or "")]
cr_empty_ok = sum(1 for i in cr_empty_gold if blank(ho[i]["customerRating"]))
ff_empty_gold = [i for i in ho if not (g[i].get("familyFriendly") or "")]
ff_empty_ok = sum(1 for i in ff_empty_gold if blank(ho[i]["familyFriendly"]))
ff_yes_gold = [i for i in ho if (g[i].get("familyFriendly") or "") == "yes"]
digits_flag = {}
for d in ("1", "2", "3", "4", "5"):
    c = critic.code_checks(t, t.item(next(iter(ho))), t.field("customerRating"), d)
    digits_flag[d] = c.verdict if c else None
out["e2e"] = {
    "E2E-3A customerRating": {"gold_filled": len(cr_filled), "of": n, "base_right_on_filled": cr_right,
                              "gold_empty": len(cr_empty_gold), "base_empty_where_gold_empty": cr_empty_ok,
                              "code_verdict_of_bare_digits": digits_flag,
                              "damage_ceiling_pts_item_score": round(100 * (cr_right + cr_empty_ok) / n / 8, 1),
                              "clear_can_fix_ceiling_pts": round(100 * cr_empty_ok / n / 8, 1)},
    "E2E-3B familyFriendly": {"gold_empty": len(ff_empty_gold), "of": n, "base_empty_where_gold_empty": ff_empty_ok,
                              "gold_yes": len(ff_yes_gold),
                              "damage_ceiling_pts_item_score": round(100 * ff_empty_ok / n / 8, 1)}}

# ---------------- cord
t = T.load_task("cord"); u = used("cord"); g = gold("cord", set(u)); ho = heldout("cord"); n = len(ho)
svc_empty_gold = [i for i in ho if not (g[i].get("service") or "")]
svc_empty_ok = sum(1 for i in svc_empty_gold if blank(ho[i]["service"]))
items_all = {i: t.item(i) for i in u}           # v1 and v2 receipts only
def zero_verdict(i):
    c = critic.code_checks(t, items_all[i], t.field("service"), "0")
    return c.verdict if c else None
zero_ho = collections.Counter(zero_verdict(i) for i in svc_empty_gold)
zero_all = collections.Counter(zero_verdict(i) for i in items_all)
tax_filled = [i for i in ho if (g[i].get("tax") or "")]
tax_right = sum(1 for i in tax_filled if S.cell_right(t, "tax", ho[i]["tax"], g[i]))
tax_empty_gold = [i for i in ho if not (g[i].get("tax") or "")]
tax_empty_ok = sum(1 for i in tax_empty_gold if blank(ho[i]["tax"]))
def text(i): return "\n".join(items_all[i].parts.values())
pct_line = re.compile(r"(tax|pb1|ppn|pajak|vat|service|svc)[^\n]*\d+(\.\d+)?\s*%|\d+(\.\d+)?\s*%[^\n]*(tax|pb1|ppn|pajak|vat)", re.I)
tax_pct = sum(1 for i in tax_filled if pct_line.search(text(i)))
ten_verdict = collections.Counter((critic.code_checks(t, items_all[i], t.field("tax"), "10") or type("x", (), {"verdict": None})).verdict for i in ho)
pct_verdict = (critic.code_checks(t, items_all[next(iter(ho))], t.field("tax"), "10%") or type("x", (), {"verdict": None})).verdict
out["cord"] = {
    "CORD-3B service": {"gold_empty": len(svc_empty_gold), "of": n, "base_empty_where_gold_empty": svc_empty_ok,
                        "code_verdict_of_0_on_those": dict(zero_ho),
                        "code_verdict_of_0_on_all_v1v2_receipts": dict(zero_all),
                        "damage_ceiling_pts_item_score": round(100 * svc_empty_ok / n / 7, 1),
                        "clear_can_fix_ceiling_pts": round(100 * sum(1 for i in svc_empty_gold if blank(ho[i]["service"]) and zero_verdict(i) == "not_in_input") / n / 7, 1)},
    "CORD-3A tax": {"gold_filled": len(tax_filled), "of": n, "base_right_on_filled": tax_right,
                    "gold_filled_with_a_percent_on_a_tax_or_service_line": tax_pct,
                    "gold_empty": len(tax_empty_gold), "base_empty_where_gold_empty": tax_empty_ok,
                    "code_verdict_of_'10'_on_heldout_receipts": dict(ten_verdict),
                    "code_verdict_of_'10%'": pct_verdict,
                    "damage_ceiling_pts_item_score": round(100 * tax_right / n / 7, 1)}}
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "code_reach.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
