#!/usr/bin/env python3
"""Generate policies/ (13 markdown docs) and emails/ (30 customer emails) with Claude.

Run AFTER gen_data.py (emails are grounded in real orders and products):
    python scripts/gen_docs.py            # skips files that already exist
    python scripts/gen_docs.py --force    # regenerate everything

Needs ANTHROPIC_API_KEY (and optionally DESK_MODEL) in .env or the environment.
"""
import csv
import json
import os
import re
import sqlite3
import sys
from pathlib import Path
import anthropic
from anthropic import AnthropicBedrock
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")
PROVIDER = os.environ.get("DESK_PROVIDER", "azure")   # azure | bedrock | anthropic
MODEL = os.environ["DESK_MODEL"]
FORCE = "--force" in sys.argv


def _make_client():
    if PROVIDER == "azure":
        from openai import OpenAI
        return OpenAI(base_url=os.environ["AZURE_OPENAI_BASE_URL"],
                      api_key=os.environ["AZURE_OPENAI_API_KEY"])
    if PROVIDER == "bedrock":
        return anthropic.AnthropicBedrock(aws_region=os.environ["AWS_REGION"])
    return anthropic.Anthropic()


client = _make_client()


def ask(system: str, user: str, max_tokens: int = 4000) -> str:
    if PROVIDER == "azure":
        # Responses API. Reasoning models count thinking tokens against the cap,
        # so keep the limit generous or the visible text can come back empty.
        r = client.responses.create(model=MODEL, instructions=system, input=user,
                                    max_output_tokens=max(max_tokens, 16000))
        return r.output_text.strip()
    r = client.messages.create(model=MODEL, max_tokens=max_tokens, system=system,
                               messages=[{"role": "user", "content": user}])
    return "".join(b.text for b in r.content if b.type == "text").strip()

# ---------------------------------------------------------------- policies
POLICY_SYSTEM = (
    "You write internal policy documents for Meridian Supply Co., a fictional B2B distributor of industrial "
    "supplies in India. All amounts are in INR (use the rupee symbol). Output ONLY the markdown document, no "
    "preamble. Structure: '# <Title>', then lines '**Effective date:** <date>' and '**Owner:** <department>', "
    "then numbered sections '## 1. <Heading>' containing numbered clauses like '1.1', '1.2' (so people can cite "
    "'clause 3.2'). 400-700 words. Be specific with numbers, durations and conditions. Follow the MUST-INCLUDE "
    "list exactly."
)

POLICIES = [
    dict(file="returns-policy.md", title="Returns Policy", date="2025-01-01", owner="Customer Operations",
         must="""- Returns accepted within 30 days of delivery for UNOPENED items in original packaging.
- OPENED items are NOT returnable under any circumstances, except items that are defective on arrival.
- Restocking fee of 10% on all accepted returns of non-defective items.
- Include a markdown TABLE of return windows and restocking fees by category (Valves, Pipes & Fittings, Fasteners, Bearings, Safety Gear, Hand Tools, Electrical, Chemicals).
- Hazardous goods (chemicals) are non-returnable once shipped."""),
    dict(file="returns-policy-2026.md", title="Returns and Restocking Policy", date="2026-07-01",
         owner="Customer Operations",
         must="""- Returns accepted within 30 days of delivery for UNOPENED items; restocking fee 5%.
- OPENED items MAY be returned within 14 days of delivery, subject to inspection, with a 15% restocking fee.
- Defective-on-arrival items: full refund, no fee, report within 48 hours.
- Include a markdown TABLE showing window and restocking fee for unopened vs opened vs defective.
- Hazardous goods (chemicals) remain non-returnable once shipped.
- Do NOT mention any older policy, and do NOT say this replaces or supersedes anything."""),
    dict(file="warranty-policy.md", title="Warranty Policy", date="2025-03-01", owner="Quality",
         must="""- Include a markdown TABLE of warranty periods by category (e.g. Valves 24 months, Bearings 12 months, Electrical 18 months, Hand Tools 12 months, Safety Gear 6 months, Fasteners none, Chemicals shelf-life only).
- Claim procedure, exclusions (misuse, wrong installation), remedy (repair, replace or credit note)."""),
    dict(file="shipping-and-delivery.md", title="Shipping and Delivery Policy", date="2025-06-01",
         owner="Logistics",
         must="""- Include a markdown TABLE of freight charges by weight band and zone (Zone A metro, Zone B regional, Zone C remote).
- Standard dispatch within 2 business days of order confirmation; promised-date rules; carriers used (BlueDart, Delhivery, DTDC, VRL Logistics, Gati).
- Free freight above INR 50,000 order value in Zones A and B."""),
    dict(file="shipping-delays-and-compensation.md", title="Delivery Delays and Compensation", date="2025-06-01",
         owner="Logistics",
         must="""- Delay of MORE than 5 business days past the promised date: the customer must receive a written apology and a 3% credit note on the affected order (clause 2.1).
- Delay of MORE than 10 business days: 5% credit note plus the option to cancel without penalty (clause 2.2).
- Backorders: customer must be told the revised date within 1 business day (clause 3.1).
- Apology emails must state the new expected date and cite the applicable clause number."""),
    dict(file="hazardous-goods.md", title="Hazardous Goods Handling and Shipping", date="2025-02-01", owner="Compliance",
         must="""- Which categories are hazardous (flammable liquids Class 3, corrosives Class 8, flammable aerosols Class 2.1).
- Only surface transport, never air; special labelling; maximum 100 L per consignment.
- Hazardous goods are non-returnable once shipped; damaged-in-transit claims within 48 hours."""),
    dict(file="bulk-pricing.md", title="Bulk Pricing and Discounts", date="2025-04-01", owner="Sales",
         must="""- Include a markdown TABLE of discount tiers by total units per line item: 50-199 units 3%, 200-499 units 7%, 500+ units 12%.
- Discounts apply to the line item's list price, not to freight or taxes; cannot be combined with promotional pricing.
- Orders above INR 5,00,000 need Sales Manager sign-off."""),
    dict(file="credit-terms.md", title="Credit Terms", date="2025-05-01", owner="Finance",
         must="""- Include a markdown TABLE of credit tiers: Tier 1 limit INR 5 lakh net 30; Tier 2 INR 20 lakh net 45; Tier 3 INR 50 lakh net 60.
- Late payment fee 1.5% per month; orders held when over limit; how to apply for a tier upgrade."""),
    dict(file="refunds-and-approvals.md", title="Refunds and Approval Limits", date="2025-09-01", owner="Finance",
         must="""- Refunds up to INR 5,000: Customer Operations can approve.
- Refunds above INR 5,000 up to INR 50,000: require Manager approval.
- Refunds above INR 50,000: require Finance Director approval.
- Refunds are paid to the original payment method within 7 business days of approval.
- Refund requests must reference the order ID and the policy clause relied on."""),
    dict(file="order-cancellation.md", title="Order Cancellation Policy", date="2025-04-15", owner="Customer Operations",
         must="""- Cancellation free of charge before dispatch; after dispatch the order must be refused at delivery or returned under the returns policy.
- Made-to-order items cannot be cancelled after production starts.
- How to request cancellation (order ID required; the account owner or an authorised buyer only)."""),
    dict(file="damaged-goods-claims.md", title="Damaged and Wrong-Item Claims", date="2025-07-01", owner="Quality",
         must="""- Report within 48 hours of delivery with photos and the order ID.
- Resolution options: replacement, credit note, or refund; Meridian arranges reverse pickup at its cost.
- Wrong item shipped: Meridian bears all costs."""),
    dict(file="pricing-disputes.md", title="Invoicing and Pricing Disputes", date="2025-08-01", owner="Finance",
         must="""- Invoice unit price must equal the catalog price in force on the order date (clause 1.1).
- Customers may dispute an invoice within 30 days; Finance investigates within 5 business days.
- Overcharges are corrected by credit note; undercharges are written off up to INR 1,000 per invoice and otherwise re-invoiced.
- Internal audits compare invoice lines with the catalog and report mismatches by customer."""),
    dict(file="customer-communication-standards.md", title="Customer Communication Standards", date="2025-03-15",
         owner="Customer Operations",
         must="""- First response to any customer email within 1 business day; tone: courteous, concise, no jargon.
- Always quote the order ID; never promise a date that has not been confirmed by Logistics.
- Apologies for delays must cite the delay-compensation clause; never offer compensation not in policy.
- Never share one customer's information with another."""),
]


def gen_policies():
    out = ROOT / "policies"
    out.mkdir(exist_ok=True)
    for p in POLICIES:
        path = out / p["file"]
        if path.exists() and not FORCE:
            print(f"skip   {path.name}")
            continue
        user = (f"Title: {p['title']}\nEffective date: {p['date']}\nOwner: {p['owner']}\n\n"
                f"MUST-INCLUDE:\n{p['must']}")
        path.write_text(ask(POLICY_SYSTEM, user) + "\n", encoding="utf-8")
        print(f"wrote  {path.name}")


# ------------------------------------------------------------------ emails
EMAIL_SYSTEM = (
    "You write realistic synthetic customer emails to Meridian Supply Co., an Indian B2B industrial-supplies "
    "distributor. Use real-feeling business language, varied length and style, occasional typos. Use ONLY the "
    "customers, order IDs and products given in the context. Return ONLY a JSON array (no markdown fences, no "
    "commentary, no labels or analysis of the emails) of objects with keys: from_name, from_email (fictional "
    "@<company>.example), customer, subject, date (YYYY-MM-DD, between 2026-10-01 and 2026-11-28), body."
)

BATCHES = [
    """10 emails:
1-4: clear new-order requests that quote exact SKUs, quantities and a requested delivery date.
5-7: new-order requests that describe products ONLY in words (e.g. 'the 2 inch brass valve', 'those zinc M10 bolts'), no SKUs, with quantities sometimes as words ('two dozen').
8-10: order status questions quoting a real order ID.""",
    """10 emails:
1-2: status questions with NO order ID (customer name and rough order date only).
3-6: complaints (late delivery, wrong item shipped, damaged on arrival, invoice price higher than catalog). Quote real order IDs.
7-10: return requests; make two involve OPENED items and one involve a chemical (hazardous) product.""",
    """10 emails:
1-4: messy MULTI-INTENT emails (e.g. a status question AND a new order AND a complaint in one message), with products in words.
5-6: policy questions (warranty period, credit terms / bulk discount) with no order.
7-8: cancellation requests quoting a real order ID.
9-10: very short or messy emails (one-liners, Hinglish phrases, forwarded chains, urgent tone).""",
]


def real_context(n_orders=14, n_products=30) -> str:
    con = sqlite3.connect(ROOT / "orders.db")
    con.row_factory = sqlite3.Row
    rows = con.execute(
        "SELECT o.id, c.name AS customer, o.status, o.order_date, o.promised_date FROM orders o "
        "JOIN customers c ON c.id=o.customer_id ORDER BY random() LIMIT ?", (n_orders,)).fetchall()
    lines = ["REAL ORDERS:"]
    for r in rows:
        its = con.execute("SELECT sku, description, quantity FROM order_items WHERE order_id=?", (r["id"],)).fetchall()
        lines.append(f"- {r['id']} | {r['customer']} | {r['status']} | ordered {r['order_date']} | promised "
                     f"{r['promised_date']} | " + "; ".join(f"{i['quantity']} x {i['sku']} {i['description']}" for i in its))
    lines.append("\nPRODUCTS (sku | name | unit price INR):")
    with open(ROOT / "catalog.csv", encoding="utf-8") as f:
        prods = list(csv.DictReader(f))
    import random
    random.seed(7)
    for p in random.sample(prods, n_products):
        lines.append(f"- {p['sku']} | {p['name']} | {p['unit_price']}")
    lines.append("\nCUSTOMERS: " + ", ".join(r[0] for r in con.execute("SELECT name FROM customers").fetchall()))
    return "\n".join(lines)


def parse_json_array(text: str):
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    return json.loads(text)


def gen_emails():
    out = ROOT / "emails"
    out.mkdir(exist_ok=True)
    if len(list(out.glob("email_*.txt"))) == 30 and not FORCE:
        print("skip   emails (30 already exist)")
        return
    ctx = real_context()
    n = 0
    for b in BATCHES:
        for attempt in range(3):
            try:
                emails = parse_json_array(ask(EMAIL_SYSTEM, f"{ctx}\n\nWrite {b}", max_tokens=9000))
                assert len(emails) == 10, f"got {len(emails)}"
                break
            except Exception as e:  # noqa: BLE001
                print(f"retry batch ({e})")
        else:
            sys.exit("email batch failed 3 times")
        for e in emails:
            n += 1
            (out / f"email_{n:02d}.txt").write_text(
                f"From: {e['from_name']} <{e['from_email']}>\nCustomer: {e['customer']}\n"
                f"Date: {e['date']}\nSubject: {e['subject']}\n\n{e['body']}\n", encoding="utf-8")
    print(f"wrote  {n} emails")


if __name__ == "__main__":
    gen_policies()
    gen_emails()
    print("\nNEXT: open returns-policy.md and returns-policy-2026.md, confirm they contradict (opened items), "
          "and record both effective dates in NOTES.md.")
