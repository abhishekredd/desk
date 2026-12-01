import re, sqlite3
from pathlib import Path

con = sqlite3.connect("orders.db")
known = {r[0] for r in con.execute("select id from orders")}
for f in sorted(Path("emails").glob("email_*.txt")):
    ids = set(re.findall(r"MS-\d{5}", f.read_text(encoding="utf-8")))
    bad = ids - known
    print(f"{f.name}: {sorted(ids) or '-'}" + (f"  NOT IN DB: {sorted(bad)}" if bad else ""))