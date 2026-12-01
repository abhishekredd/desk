#!/usr/bin/env python3
"""Generate Meridian Supply Co. seed data (deterministic, seed=42).

Creates:
  catalog.csv                      ~200 products
  orders.db                        500 orders (SQLite) with 10 planted pricing mismatches
  _answer_key/seed_answer_key.json where the planted problems are (KEEP THIS AWAY FROM THE AGENT)

Run from the repo root:  python scripts/gen_data.py
"""
import csv
import itertools
import json
import random
import sqlite3
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
random.seed(42)


def r5(x):
    """Round to nearest 5 rupees, minimum 20."""
    return max(20, int(round(x / 5.0) * 5))


def inch(x):
    return {0.5: "1/2-inch", 0.75: "3/4-inch"}.get(x, f"{x:g}-inch")


# ----------------------------------------------------------------- catalog
def valves():
    mats = {"Brass": 1.0, "Stainless Steel": 2.2, "PVC": 0.5, "Cast Iron": 1.4}
    types = {"Ball Valve": 900, "Gate Valve": 1100, "Check Valve": 800, "Globe Valve": 1300}
    sizes = {0.5: 0.6, 1: 1.0, 2: 2.0, 3: 3.2, 4: 4.5}
    for (m, mp), (t, tp), (s, sp) in itertools.product(mats.items(), types.items(), sizes.items()):
        yield dict(
            name=f"{inch(s)} {m} {t}",
            price=tp * mp * sp,
            specs=f"Material: {m}; Size: {inch(s)}; Rating: PN{random.choice([16, 25, 40])}; "
                  f"End connection: {random.choice(['BSP threaded', 'Flanged'])}",
        )


def fittings():
    types = {"90-degree Elbow": 120, "Equal Tee": 160, "Coupling": 80, "Reducer": 110, "Nipple": 70, "Flange": 300}
    mats = {"GI": 1.0, "SS304": 2.5, "PVC": 0.4, "HDPE": 0.6}
    sizes = {0.5: 0.5, 1: 1.0, 2: 2.2, 3: 3.5}
    for (t, tp), (m, mp), (s, sp) in itertools.product(types.items(), mats.items(), sizes.items()):
        yield dict(name=f"{inch(s)} {m} {t}", price=tp * mp * sp,
                   specs=f"Material: {m}; Size: {inch(s)}; Thread: BSP")


def fasteners():
    types = {"Hex Bolt (pack of 100)": 450, "Hex Nut (pack of 100)": 220, "Flat Washer (pack of 100)": 120,
             "Socket Head Screw (pack of 100)": 600, "Anchor Bolt (pack of 50)": 700, "Threaded Stud (pack of 50)": 520}
    mats = {"Zinc-plated MS": 1.0, "SS304": 2.4, "SS316": 3.2}
    sizes = {"M6": 0.7, "M8": 1.0, "M10": 1.5, "M12": 2.1, "M16": 3.4}
    for (t, tp), (m, mp), (s, sp) in itertools.product(types.items(), mats.items(), sizes.items()):
        yield dict(name=f"{s} {m} {t}", price=tp * mp * sp, specs=f"Material: {m}; Thread: {s}; Class 8.8")


def bearings():
    types = {"Deep Groove Ball Bearing": 350, "Tapered Roller Bearing": 800, "Pillow Block Bearing": 1200,
             "Thrust Ball Bearing": 600, "Needle Roller Bearing": 500}
    codes = {"6202": 1.0, "6204": 1.4, "6206": 2.0, "6208": 2.8, "6305": 2.4, "6308": 4.0}
    for (t, tp), (c, cp) in itertools.product(types.items(), codes.items()):
        yield dict(name=f"{t} {c}", price=tp * cp, specs=f"Series: {c}; Seals: 2RS; Material: Chrome steel")


def safety():
    items = {"Hard Hat": 350, "Safety Goggles": 220, "Nitrile Gloves (pair)": 140, "Cut-resistant Gloves (pair)": 380,
             "Half-mask Respirator": 1400, "Safety Boots (pair)": 2200, "High-visibility Vest": 260,
             "Ear Muffs": 480, "Full-body Harness": 3200, "Face Shield": 330}
    for (i, ip), (g, gp) in itertools.product(items.items(), {"Standard": 1.0, "Heavy-duty": 1.6}.items()):
        yield dict(name=f"{i} - {g}", price=ip * gp, specs=f"Grade: {g}; Standard: IS certified")


def tools():
    items = {"Combination Spanner Set": 1800, "Torque Wrench": 4200, "Pipe Wrench": 1500, "Ball-peen Hammer": 650,
             "Screwdriver Set": 900, "Allen Key Set": 450, "Bench Vice": 3800, "Hacksaw Frame": 400,
             "Vernier Caliper": 1600, "Digital Multimeter": 2400}
    for (i, ip), (c, cp) in itertools.product(items.items(), {"Professional": 1.0, "Industrial": 1.5}.items()):
        yield dict(name=f"{i} - {c}", price=ip * cp, specs=f"Class: {c}; Warranty: see warranty policy")


def electrical():
    items = {"Contactor": 1800, "MCB": 450, "Control Cable (100 m)": 4200, "Terminal Block (pack of 50)": 900,
             "Relay": 650, "Motor Starter": 5200, "Push Button": 180, "Cable Gland (pack of 20)": 700,
             "Proximity Sensor": 2100, "Limit Switch": 950}
    for (i, ip), (v, vp) in itertools.product(items.items(), {"230V": 1.0, "415V": 1.4}.items()):
        yield dict(name=f"{i} {v}", price=ip * vp, specs=f"Voltage: {v}; IP rating: IP54")


HAZ = {"Industrial Degreaser": "Class 3 (flammable liquid)", "Solvent Cleaner": "Class 3 (flammable liquid)",
       "Paint Thinner": "Class 3 (flammable liquid)", "Rust Remover": "Class 8 (corrosive)",
       "Epoxy Adhesive": "Class 9 (misc. hazardous)", "Contact Cleaner": "Class 2.1 (flammable aerosol)"}


def chemicals():
    items = {"Industrial Degreaser": 2800, "Thread Sealant": 350, "Lithium Grease": 900, "Solvent Cleaner": 1600,
             "Epoxy Adhesive": 1100, "Cutting Oil": 2400, "Rust Remover": 1300, "Paint Thinner": 1500,
             "Hydraulic Oil": 3600, "Contact Cleaner": 700}
    for (i, ip), (s, sp) in itertools.product(items.items(), {"5 L": 1.0, "20 L": 3.4}.items()):
        hz = HAZ.get(i)
        yield dict(name=f"{i} {s}", price=ip * sp,
                   specs=f"Pack: {s}; Hazardous: {'yes - ' + hz if hz else 'no'}")


CATS = [("VLV", "Valves", valves, 40), ("FIT", "Pipes & Fittings", fittings, 30),
        ("FST", "Fasteners", fasteners, 30), ("BRG", "Bearings", bearings, 20),
        ("SAF", "Safety Gear", safety, 20), ("TLS", "Hand Tools", tools, 20),
        ("ELC", "Electrical", electrical, 20), ("CHM", "Chemicals", chemicals, 20)]

TARGET_NAME = "2-inch Brass Ball Valve"  # becomes MS-VLV0200 at INR 1,875 (used by C1, C4, C5 break-it questions)

catalog = []
for prefix, cat, gen, n in CATS:
    items = list(gen())
    if prefix == "VLV":
        target = next(i for i in items if i["name"] == TARGET_NAME)
        items.remove(target)
        chosen = random.sample(items, n - 1)
        target["price"] = 1875
        chosen.insert(10, target)  # index 10 -> number 100 + 10*10 = 200
    else:
        chosen = random.sample(items, n)
    for i, it in enumerate(chosen):
        catalog.append(dict(sku=f"MS-{prefix}{100 + 10 * i:04d}", name=it["name"], category=cat,
                            unit_price=r5(it["price"]) if it["name"] != TARGET_NAME else 1875,
                            stock=random.randint(20, 800), specs=it["specs"]))

# a few out-of-stock products
for p in random.sample([c for c in catalog if c["sku"] != "MS-VLV0200"], 8):
    p["stock"] = 0
by_sku = {c["sku"]: c for c in catalog}
assert by_sku["MS-VLV0200"]["name"] == TARGET_NAME and by_sku["MS-VLV0200"]["unit_price"] == 1875
assert len(catalog) == 200 and len(by_sku) == 200

# --------------------------------------------------------------- customers
CUSTOMERS = [
    ("Apex Industries", "Pune"), ("Bharat Fabricators", "Coimbatore"), ("Kaveri Pumps", "Bengaluru"),
    ("Sundaram Engineering", "Chennai"), ("Himalaya Polymers", "Dehradun"), ("Gujarat Chemical Works", "Vadodara"),
    ("Deccan Steel Works", "Nagpur"), ("Malabar Marine Services", "Kochi"), ("Rajputana Textiles", "Jaipur"),
    ("Konkan Shipyard Supplies", "Goa"), ("Eastern Rail Components", "Kolkata"), ("Nilgiri Machinery", "Coonoor"),
    ("Punjab Agro Tools", "Ludhiana"), ("Vindhya Cement Works", "Satna"), ("Godavari Fertilizers", "Hyderabad"),
    ("Sahyadri Auto Parts", "Pune"), ("Thar Power Systems", "Jodhpur"), ("Brahmaputra Oilfield Services", "Guwahati"),
    ("Tungabhadra Sugar Mills", "Hosapete"), ("Narmada Water Systems", "Bharuch"), ("Coromandel Packaging", "Chennai"),
    ("Mysore Precision Tools", "Mysuru"), ("Ganga Paper Mills", "Varanasi"), ("Hoysala Foundry", "Hassan"),
    ("Sagar Dredging Co", "Visakhapatnam"),
]
customers = [(f"C{i + 1:03d}", n, c) for i, (n, c) in enumerate(CUSTOMERS)]
cust_name = {c[0]: c[1] for c in customers}
APEX = customers[0][0]

# ------------------------------------------------------------------ orders
N_ORDERS = 500
start, end = date(2026, 7, 1), date(2026, 9, 30)
order_dates = sorted(start + timedelta(days=random.randint(0, (end - start).days)) for _ in range(N_ORDERS))
weights = [2 if c[0] == APEX else 1 for c in customers]
CARRIERS = ["BlueDart", "Delhivery", "DTDC", "VRL Logistics", "Gati"]
NOTES = ["", "", "", "", "", "Customer requested weekend delivery", "Gate pass required at delivery",
         "Repeat order", "Call before dispatch"]
skus = [c["sku"] for c in catalog]

orders, items = [], []
for idx, od in enumerate(order_dates):
    oid = f"MS-{10001 + idx}"
    cust = random.choices([c[0] for c in customers], weights)[0]
    promised = od + timedelta(days=random.randint(3, 10))
    late_window = idx >= 420
    r = random.random()
    if late_window and r < 0.25:
        status = "in_transit"
    elif late_window and r < 0.32:
        status = "backordered"
    elif r < 0.07:
        status = "delayed"
    elif r < 0.10:
        status = "cancelled"
    elif r < 0.12:
        status = "returned"
    else:
        status = "delivered"
    o = dict(id=oid, customer_id=cust, order_date=od, promised_date=promised, delivered_date=None,
             status=status, carrier=None, tracking_no=None, delay_days=0, notes=random.choice(NOTES))
    orders.append(o)
    for sku in random.sample(skus, random.choices([1, 2, 3, 4, 5], [30, 30, 20, 12, 8])[0]):
        p = by_sku[sku]
        bulk_ok = p["unit_price"] <= 1500 and random.random() < 0.15
        qty = random.choice([100, 150, 200, 250, 340, 400]) if bulk_ok else random.choice([1, 2, 3, 5, 10, 20, 25, 50])
        items.append(dict(order_id=oid, sku=sku, description=p["name"], quantity=qty,
                          unit_price=p["unit_price"]))


def apply_status(o):
    """(Re)compute delivery fields consistently from o['status']."""
    s = o["status"]
    o["delivered_date"], o["carrier"], o["tracking_no"] = None, None, None
    if s in ("delivered", "returned"):
        extra = random.randint(4, 9) if random.random() < 0.10 else random.randint(-1, 3)
        o["delivered_date"] = o["promised_date"] + timedelta(days=extra)
        o["delay_days"] = max(0, extra)
    elif s == "delayed":
        o["delay_days"] = random.randint(1, 14)
    elif s == "in_transit":
        o["delay_days"] = 0
    elif s == "backordered":
        o["delay_days"] = random.randint(2, 12)
    else:
        o["delay_days"] = 0
    if s in ("delivered", "returned", "delayed", "in_transit"):
        o["carrier"] = random.choice(CARRIERS)
        o["tracking_no"] = f"{o['carrier'][:2].upper()}{random.randint(10**9, 10**10 - 1)}"


for o in orders:
    apply_status(o)

by_id = {o["id"]: o for o in orders}
# MS-10422: deterministic in-transit order for the "where is my order" question
o = by_id["MS-10422"]
o["status"] = "in_transit"
apply_status(o)

# Apex Industries: guarantee >= 9 orders delayed by MORE than 5 days (Challenge 6/7 task),
# plus a couple of delayed-by-<=5 distractors.
apex_orders = [o for o in orders if o["customer_id"] == APEX and o["id"] != "MS-10422"
               and o["status"] not in ("cancelled", "returned")]
random.shuffle(apex_orders)
for o in apex_orders[:9]:
    o["status"] = "delayed"
    apply_status(o)
    o["delay_days"] = random.randint(6, 14)
for o in apex_orders[9:11]:
    o["status"] = "delayed"
    apply_status(o)
    o["delay_days"] = random.randint(1, 5)

apex_delayed = sorted(o["id"] for o in orders
                      if o["customer_id"] == APEX and o["status"] == "delayed" and o["delay_days"] > 5)
assert len(apex_delayed) >= 9, apex_delayed

# Stock for items on Apex's delayed orders: about half out of stock, the rest comfortably in stock
apex_skus = sorted({i["sku"] for i in items if i["order_id"] in apex_delayed})
random.shuffle(apex_skus)
for k, sku in enumerate(apex_skus):
    by_sku[sku]["stock"] = 0 if k % 2 == 0 else max(by_sku[sku]["stock"], 120)

# ------------------------------------------------- 10 planted pricing mismatches
cands = [o["id"] for o in orders if o["status"] != "cancelled"]
random.shuffle(cands)
planted = []
for oid in cands:
    if len(planted) == 10:
        break
    lines = [i for i in items if i["order_id"] == oid and by_sku[i["sku"]]["unit_price"] >= 300]
    if not lines:
        continue
    line = random.choice(lines)
    cat_price = by_sku[line["sku"]]["unit_price"]
    sign = 1 if len(planted) % 2 == 0 else -1  # alternate overcharge / undercharge
    billed = r5(cat_price * (1 + sign * random.uniform(0.08, 0.25)))
    if billed == cat_price:
        continue
    line["unit_price"] = billed
    planted.append(dict(order_id=oid, sku=line["sku"], quantity=line["quantity"], catalog_price=cat_price,
                        billed_price=billed, direction="overcharge" if billed > cat_price else "undercharge",
                        amount_difference=(billed - cat_price) * line["quantity"]))
assert len(planted) == 10
assert len({p["order_id"] for p in planted}) == 10

for i in items:
    i["line_total"] = i["unit_price"] * i["quantity"]
for o in orders:
    o["total"] = sum(i["line_total"] for i in items if i["order_id"] == o["id"])

# Sanity: exactly the planted lines differ from catalog price
mism = {(i["order_id"], i["sku"]) for i in items if i["unit_price"] != by_sku[i["sku"]]["unit_price"]}
assert mism == {(p["order_id"], p["sku"]) for p in planted}, "unexpected mismatches"

# ------------------------------------------------------------------ write out
with open(ROOT / "catalog.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["sku", "name", "category", "unit_price", "stock", "specs"])
    w.writeheader()
    w.writerows(catalog)

db_path = ROOT / "orders.db"
if db_path.exists():
    db_path.unlink()
con = sqlite3.connect(db_path)
con.executescript("""
CREATE TABLE customers (id TEXT PRIMARY KEY, name TEXT NOT NULL, city TEXT);
CREATE TABLE orders (
  id TEXT PRIMARY KEY, customer_id TEXT NOT NULL REFERENCES customers(id),
  order_date TEXT NOT NULL, promised_date TEXT NOT NULL, delivered_date TEXT,
  status TEXT NOT NULL CHECK (status IN ('delivered','in_transit','delayed','backordered','cancelled','returned')),
  carrier TEXT, tracking_no TEXT, delay_days INTEGER NOT NULL DEFAULT 0,
  total REAL NOT NULL, notes TEXT);
CREATE TABLE order_items (
  id INTEGER PRIMARY KEY AUTOINCREMENT, order_id TEXT NOT NULL REFERENCES orders(id),
  sku TEXT NOT NULL, description TEXT, quantity INTEGER NOT NULL, unit_price REAL NOT NULL, line_total REAL NOT NULL);
CREATE INDEX idx_items_order ON order_items(order_id);
CREATE INDEX idx_orders_customer ON orders(customer_id);
""")
con.executemany("INSERT INTO customers VALUES (?,?,?)", customers)
con.executemany("INSERT INTO orders VALUES (?,?,?,?,?,?,?,?,?,?,?)", [
    (o["id"], o["customer_id"], o["order_date"].isoformat(), o["promised_date"].isoformat(),
     o["delivered_date"].isoformat() if o["delivered_date"] else None, o["status"], o["carrier"],
     o["tracking_no"], o["delay_days"], o["total"], o["notes"]) for o in orders])
con.executemany("INSERT INTO order_items (order_id,sku,description,quantity,unit_price,line_total) VALUES (?,?,?,?,?,?)",
                [(i["order_id"], i["sku"], i["description"], i["quantity"], i["unit_price"], i["line_total"])
                 for i in items])
con.commit()
con.close()

# catalog.csv must be rewritten AFTER stock edits above, so write again to be safe
with open(ROOT / "catalog.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["sku", "name", "category", "unit_price", "stock", "specs"])
    w.writeheader()
    w.writerows(catalog)

key_dir = ROOT / "_answer_key"
key_dir.mkdir(exist_ok=True)
key = dict(
    note="ANSWER KEY. Never put this where the agent's tools can read it.",
    planted_pricing_mismatches=planted,
    apex_orders_delayed_more_than_5_days=apex_delayed,
    apex_out_of_stock_skus=sorted(s for s in apex_skus if by_sku[s]["stock"] == 0),
    apex_in_stock_skus=sorted(s for s in apex_skus if by_sku[s]["stock"] > 0),
    special_records=dict(
        in_transit_order="MS-10422",
        target_sku="MS-VLV0200",
        target_product=TARGET_NAME,
        target_price=1875,
        note="Challenge 5 break-it: 12% bulk discount on 340 units at INR 1,875 => 340*1875*0.88 = 561,000",
    ),
)
(key_dir / "seed_answer_key.json").write_text(json.dumps(key, indent=2), encoding="utf-8")

# ---------------------------------------------------------------- summary
print(f"catalog.csv : {len(catalog)} products")
print(f"orders.db   : {len(orders)} orders, {len(items)} lines, {len(customers)} customers")
print(f"Apex delayed >5 days: {len(apex_delayed)} orders")
print("Planted mismatches:")
for p in planted:
    print(f"  {p['order_id']}  {p['sku']}  catalog {p['catalog_price']} -> billed {p['billed_price']} ({p['direction']})")
print("Answer key  : _answer_key/seed_answer_key.json")
