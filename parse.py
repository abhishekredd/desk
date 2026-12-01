import json

answer = r"""
| Product | Quantity | Requested date |
|---|---:|---|
| MS-BRG0210 — Deep Groove Ball Bearing 6305 | 24 | 2026-10-12 |
| MS-BRG0110 — Tapered Roller Bearing 6208 | 8 | 2026-10-12 |
| MS-ELC0110 — Motor Starter 415V | 6 | 2026-10-20 |
| MS-ELC0100 — Push Button 415V | 30 | 2026-10-20 |
| MS-VLV0280 — 4-inch Stainless Steel Check Valve | 4 | 2026-10-29 |
| MS-TLS0190 — Allen Key Set - Industrial | 12 | 2026-11-16 |
| MS-TLS0140 — Bench Vice - Professional | 2 | 2026-11-16 |
| 1-inch PVC flange (SKU not provided) | 24 | By 2026-11-02 |
| 3-inch PVC ball valve (SKU not provided) | 6 | By 2026-11-02 |
"""

try:
    data = json.loads(answer)
    print("Parsed as JSON:", data)
except json.JSONDecodeError as e:
    print("Not valid JSON:", e)