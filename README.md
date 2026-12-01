# Desk (Meridian Supply Co.)

Setup
    python -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    cp .env.example .env     # add your keys

Seed data (do this ONCE, then commit the results; do not regenerate mid-challenge)
    python scripts/gen_data.py     # catalog.csv, orders.db, _answer_key/ (already included in this zip)
    python scripts/gen_docs.py     # policies/ and emails/ via Claude

Rules: C1-7 raw provider SDK only, no agent frameworks. Tag each finished challenge: git tag ch01, ch02, ...
Keep _answer_key/ out of anything the agent's tools or sandbox can read.
