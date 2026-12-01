"""Challenge 3: hand-labelled accuracy report and the SKU reality check."""
import csv
import json
import re
import sys
from pathlib import Path

from .extract import EMAILS, ROOT

LABELS = ROOT / "labels" / "labels.json"
# Spread across the mix: clear orders, word-described products, status, complaints, returns,
# multi-intent, policy, cancellation, messy.
LABEL_SET = [1, 3, 5, 6, 8, 11, 13, 15, 17, 19, 21, 22, 25, 27, 29]
INSTRUCTIONS = (
    "Fill each email by READING IT (do not copy the model's output). customer = company, not person. "
    "intent = primary (priority complaint > return > order > status > other; cancellations and policy "
    "questions are 'other'). secondary_intents = other intents present. order_id = ID quoted or null. "
    "line_items: one per product line, sku = SKU written in the email (form MS-VLV0200) or null if only "
    "described in words; quantity = number as written; 'description' is a note for you and is not scored. "
    "requested_date = YYYY-MM-DD or null (relative dates resolved from the email's Date header). "
    "urgency = low / normal / high. Leave a value null/empty if the email does not say."
)
SCALARS = ["customer", "intent", "secondary_intents", "order_id", "requested_date", "urgency"]


# ------------------------------------------------------------------ label template
def write_label_template(force: bool = False) -> int:
    if LABELS.exists() and not force:
        print(f"desk: error: {LABELS} already exists. Refusing to overwrite your hand labels "
              "(use --force to start over).", file=sys.stderr)
        return 1
    LABELS.parent.mkdir(exist_ok=True)
    data = {"_instructions": INSTRUCTIONS}
    for n in LABEL_SET:
        name = f"email_{n:02d}.txt"
        subject = ""
        f = EMAILS / name
        if f.exists():
            for line in f.read_text(encoding="utf-8").splitlines():
                if line.lower().startswith("subject:"):
                    subject = line.split(":", 1)[1].strip()
                    break
        data[name] = {"_subject": subject, "customer": None, "intent": None, "secondary_intents": [],
                      "order_id": None, "line_items": [{"sku": None, "quantity": None, "description": ""}],
                      "requested_date": None, "urgency": None}
    LABELS.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {LABELS} with {len(LABEL_SET)} emails to label. Open each email and fill in its entry.")
    return 0


# ------------------------------------------------------------------ scoring
def _norm(s):
    return re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()


def _customer_match(a, b) -> bool:
    a, b = _norm(a), _norm(b)
    if not a and not b:
        return True
    return bool(a and b and (a == b or a in b or b in a))


def _item_keys(items) -> list:
    """(sku, quantity) per item, sorted. sku/quantity may be None, so sort on strings (None is not orderable)."""
    keys = [((i.get("sku") or None), i.get("quantity")) for i in (items or [])]
    return sorted(keys, key=lambda k: (str(k[0]), str(k[1])))


def _prf(expected: list, got: list):
    """Multiset precision/recall counts between two key lists."""
    remaining = list(got)
    tp = 0
    for k in expected:
        if k in remaining:
            remaining.remove(k)
            tp += 1
    return tp, len(got) - tp, len(expected) - tp   # tp, fp, fn


def compare(label: dict, data: dict | None) -> dict:
    """Return {field: bool} for one email. data=None (needs_review) counts everything as wrong."""
    fields = SCALARS + ["line_items"]
    if data is None:
        return {f: False for f in fields}
    res = {
        "customer": _customer_match(label.get("customer"), data.get("customer")),
        "intent": label.get("intent") == data.get("intent"),
        "secondary_intents": set(label.get("secondary_intents") or []) == set(data.get("secondary_intents") or []),
        "order_id": (label.get("order_id") or None) == (data.get("order_id") or None),
        "requested_date": (label.get("requested_date") or None) == (data.get("requested_date") or None),
        "urgency": label.get("urgency") == data.get("urgency"),
        "line_items": _item_keys(label.get("line_items")) == _item_keys(data.get("line_items")),
    }
    return res


def _is_labelled(label: dict) -> bool:
    return bool(label.get("intent")) and bool(label.get("urgency"))


def load_results(path: Path) -> dict:
    out = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                out[r["file"]] = r
    return out


def run_eval(results_file: str = "results.jsonl") -> int:
    if not LABELS.exists():
        print("desk: error: labels/labels.json not found. Run: python -m desk label-template", file=sys.stderr)
        return 1
    rpath = ROOT / results_file
    if not rpath.exists():
        print(f"desk: error: {results_file} not found. Run: python -m desk extract", file=sys.stderr)
        return 1
    labels = {k: v for k, v in json.loads(LABELS.read_text(encoding="utf-8")).items() if not k.startswith("_")}
    results = load_results(rpath)

    done = {k: v for k, v in labels.items() if _is_labelled(v)}
    skipped = [k for k in labels if k not in done]
    if skipped:
        print(f"note: {len(skipped)} email(s) not labelled yet and skipped: {', '.join(skipped)}")
    if not done:
        print("desk: error: no labelled emails yet.", file=sys.stderr)
        return 1

    fields = SCALARS + ["line_items"]
    correct = {f: 0 for f in fields}
    tp = fp = fn = 0
    n_review = 0
    mismatches = []
    all_ok_conf, other_conf = [], []
    for name, label in sorted(done.items()):
        r = results.get(name)
        if r is None:
            print(f"warning: {name} is labelled but has no result row; counted as wrong")
        data = r["data"] if r and r["status"] == "ok" else None
        if data is None:
            n_review += 1
        res = compare(label, data)
        for f in fields:
            correct[f] += res[f]
            if not res[f]:
                got = None if data is None else data.get(f)
                want = label.get(f)
                if f == "line_items":
                    want, got = _item_keys(want), (None if data is None else _item_keys(got))
                mismatches.append(f"  {name} {f}: expected {want!r}, got {got!r}")
        if data is not None:
            a, b, c = _prf(_item_keys(label.get("line_items")), _item_keys(data.get("line_items")))
            tp, fp, fn = tp + a, fp + b, fn + c
            (all_ok_conf if all(res.values()) else other_conf).append(data.get("confidence", 0))
        else:
            fn += len(_item_keys(label.get("line_items")))

    n = len(done)
    print(f"\nField-level accuracy on {n} hand-labelled emails ({results_file})"
          f"{f'  [{n_review} needs_review counted as all wrong]' if n_review else ''}\n")
    print(f"{'field':<20}{'correct':>9}{'accuracy':>10}")
    for f in fields:
        label_f = "line_items (exact)" if f == "line_items" else f
        print(f"{label_f:<20}{correct[f]:>6}/{n:<3}{correct[f] / n:>9.0%}")
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    print(f"{'line items P / R / F1':<20}{prec:>9.0%}{rec:>6.0%}{f1:>6.0%}")
    overall = sum(correct.values()) / (n * len(fields))
    print(f"{'ALL fields':<20}{sum(correct.values()):>6}/{n * len(fields):<3}{overall:>8.0%}")

    def avg(xs):
        return f"{sum(xs) / len(xs):.2f} (n={len(xs)})" if xs else "n/a"
    print(f"\nmean model confidence: emails fully correct {avg(all_ok_conf)} | emails with any error {avg(other_conf)}")
    if mismatches:
        print("\nMismatches:")
        print("\n".join(mismatches))
    return 0


# ------------------------------------------------------------------ SKU reality check
def check_skus(results_file: str = "results.jsonl") -> int:
    rpath = ROOT / results_file
    if not rpath.exists():
        print(f"desk: error: {results_file} not found. Run: python -m desk extract", file=sys.stderr)
        return 1
    with open(ROOT / "catalog.csv", encoding="utf-8") as fh:
        catalog = {r["sku"] for r in csv.DictReader(fh)}
    total = unknown = invented = no_sku = 0
    offenders = []
    for name, r in sorted(load_results(rpath).items()):
        if r["status"] != "ok":
            continue
        text = (EMAILS / name).read_text(encoding="utf-8") if (EMAILS / name).exists() else ""
        compact = re.sub(r"[\s-]", "", text).upper()
        for item in r["data"]["line_items"]:
            sku = item.get("sku")
            if not sku:
                no_sku += 1
                continue
            total += 1
            in_cat = sku in catalog
            in_email = sku.replace("-", "").upper() in compact
            unknown += not in_cat
            invented += not in_email
            if not in_cat or not in_email:
                why = []
                if not in_cat:
                    why.append("not in catalog.csv")
                if not in_email:
                    why.append("not written in the email")
                offenders.append(f"  {name}: {sku} ({item.get('description')!r}) - {', '.join(why)}")
    print(f"Line items that carry a SKU:            {total}")
    print(f"  SKU not in catalog.csv:               {unknown}")
    print(f"  SKU not written anywhere in the email: {invented}   <- produced by the model, not the customer")
    print(f"Line items with NO SKU (words only):    {no_sku}   <- cannot become an order without a catalog lookup")
    if offenders:
        print("\nOffenders:")
        print("\n".join(offenders))
    return 0
