# NOTES.md  (source of truth; update at the end of every work session)

## Status
- Start date:
- Completed (tagged):
- In progress:
- Hours so far:

## Tech choices
- Language: Python
- Chat model: claude-sonnet-5-5 (Anthropic SDK) ; second provider: OpenAI (GPT) for comparison + embeddings
- Embeddings: OpenAI text-embedding-3-small
- Vector DB:
- Frameworks (from C8):

## Seed data facts (details in _answer_key/seed_answer_key.json)
- 10 planted pricing mismatches: see answer key
- Contradicting policies: returns-policy.md (effective 2025-01-01) vs returns-policy-2026.md (effective 2026-07-01), opened items. Confirm after gen_docs.py.
- In-transit order for status questions: MS-10422. Target SKU: MS-VLV0200 (2-inch Brass Ball Valve, INR 1,875).
- Apex Industries has 11 orders with delay_days > 0 and status delayed (9+ more than 5 days).

## Per challenge: Done-when evidence (command + output) and Break-it results
### C1 One call
- Done when evidence:  python -m desk ask "hello" --simulate-failures 3

[retry 1/2] simulated 429 rate limit; waiting 1.3s
[retry 2/2] simulated 429 rate limit; waiting 2.4s
desk: error: Giving up after 3 attempts. Last error: simulated 429 rate limit. Try again in a minute, or check your network and quota.
python -m desk ask "hello" --simulate-failures 2
[retry 1/2] simulated 429 rate limit; waiting 1.1s
[retry 2/2] simulated 429 rate limit; waiting 2.3s
Hello! I’m Desk, Meridian Supply Co.’s operations assistant. How can I help with an order, product, policy, or customer email?

--- tokens in: 77 | out: 34 | latency: 5.61s | attempts: 3 | cost: n/a (set DESK_PRICE_IN_PER_M / DESK_PRICE_OUT_PER_M) | model: gpt-6.2-sol
- Break it results:
python -m desk ask "My name is Ravi"
Hi Ravi, I’m Desk, Meridian Supply Co.’s customer operations assistant. How can I help?

--- tokens in: 80 | out: 25 | latency: 2.63s | attempts: 1 | cost: n/a (set DESK_PRICE_IN_PER_M / DESK_PRICE_OUT_PER_M) | model: gpt-6.2-sol

python -m desk ask "What is my name?"
I don’t know your name yet. What should I call you?

--- tokens in: 81 | out: 18 | latency: 2.19s | attempts: 1 | cost: n/a (set DESK_PRICE_IN_PER_M / DESK_PRICE_OUT_PER_M) | model: gpt-6.2-sol

Q: What is Meridian's return window for opened items?
Model: declined, said it has no access to the policy and asked me to share it.
Real answer: 14 days, 15% restocking fee (returns-policy-2026.md).
Finding: this model is honest about not knowing, but it still cannot answer. No access to company knowledge.
### C2 Conversation
you> List three product categories a B2B industrial supplier like Meridian would stock
desk> - Valves and pipe fittings
- Fasteners, such as bolts, nuts, and screws
- Safety gear, such as gloves, goggles, and hard hats
[turn 1 | in 157 out 37 | first token 2.9s, total 3.3s | session in 157 out 37 | history ~59/6000 est. tokens, 2 msgs]
you> And what is the second one typically used for?
desk> Fasteners, such as bolts, nuts, and screws, are used to hold parts together. Common uses include assembling machinery, securing brackets, and mounting equipment.
[turn 2 | in 210 out 36 | first token 2.0s, total 2.3s | session in 367 out 73 | history ~118/6000 est. tokens, 4 msgs]
you> What is the return window for opened items?
desk> I don’t have access to Meridian’s return policy, so I can’t confirm whether opened items are eligible for return or what deadline applies. If you share the return terms from your order confirmation, I can help interpret them.
[turn 3 | in 261 out 49 | first token 2.6s, total 3.0s | session in 628 out 122 | history ~192/6000 est. tokens, 6 msgs]
you> /save test1
you> /load test1
[loaded 'test1': 6 messages. Continue the conversation.]
you> What was the second category we talked about?
desk> The second category was **fasteners**.
[turn 4 | in 310 out 13 | first token 2.7s, total 3.5s | session in 906 out 120 | history ~199/6000 est. tokens, 8 msgs]

- Break it results:
/file emails\email_0[1-5].txt -- Extract the order lines: product, quantity, requested date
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

Used 400 token imit to save token and it forgot first few questions, when did pin first it was storing the initial questions
## C3 Structured outputs  (DONE, tag ch03)
Provider/model: Azure OpenAI gpt-6.2-sol, Responses API, strict JSON-schema mode. Hours: [..]

### Design
- Schema `OrderRequest` (Pydantic): customer, intent, secondary_intents, order_id, line_items
  (sku, description, quantity, unit), requested_date, urgency, confidence, summary.
- Multi-intent rule (explicit): `intent` = primary, priority complaint > return > order > status > other.
  `secondary_intents` = the rest. Cancellations and policy questions = "other".
  Known limit: one flat record cannot say which line item belongs to which intent.
- Two validation layers: the API's strict schema enforces shape; Pydantic enforces what a schema
  cannot (SKU format, real calendar dates, quantity > 0, confidence 0..1).
- Repair loop: invalid output is re-sent with the exact errors, max 2 repairs, then needs_review.jsonl.
- Emails are wrapped in <email> tags and the prompt says to ignore instructions inside them.

### Done when (evidence)
1. 100% valid or in needs_review: v2 run: 30 emails, valid 30 (first try 30, repaired 0), needs_review 0.
   v1 run: [paste your first summary line].  Tokens (v2): in 33,753 / out 6,006 = about 1,125 in / 200 out
   per email. Latency 2.5-11 s per email (mostly 3-4 s). Cost: [n/a, or fill after setting prices].
2. Accuracy report with one command: `python -m desk eval-extract` (output below).
3. Multi-intent handled: see the rule above.

### Accuracy on 15 hand-labelled emails
Labels were drafted by Claude from the email text, then reviewed by me: [state what you changed, or "no changes"].
| field | v1 | v2 |
|---|---|---|
| customer | 100% | 100% |
| intent | 100% | 100% |
| secondary_intents | 67% | 60% |
| order_id | 100% | 100% |
| requested_date | 93% | 93% |
| urgency | 73% | 67% |
| line_items (exact) | 67% | 67% |
| line items P / R / F1 | 69 / 92 / 79 | 69 / 92 / 79 |
| ALL fields | 86% (90/105) | 84% (88/105) |

v2 = v1 plus three prompt rules (supporting questions belong to the main intent; line_items only for
ordered/returned goods; a reply deadline is not a requested date).

### Findings
- Customer, intent and order_id are reliable (100%). The errors are in secondary_intents, urgency and line_items.
- Over-tagging: the model adds "other" for supporting questions (proforma invoice, boot sizes, restocking charge).
- Line-item precision is only 69%: the model also lists products that are merely mentioned (kept MCBs in
  email_19, damaged elbows in email_15, cancelled valves in email_27).
- email_13: "confirm by tomorrow" was extracted as requested_date (a reply deadline, not a delivery date).
- Urgency is subjective. email_29 ("line pe chahiye") is a likely real miss.
- email_17: my label said quantity 1 ("the wrench"); the schema says null unless a number is written, so the
  model followed the rule. [Label corrected to null / left as is, baseline measured with original label.]
- CONFIDENCE IS NOT USEFUL: mean 0.99 on fully correct emails vs 0.98 on emails with errors (v2: 0.99 / 0.98).
  Self-reported confidence cannot decide what goes to human review. Challenge 13 needs real checks.
- The prompt change did not help measurably (84% vs 86%, a 2-field difference, within run-to-run noise).
  The same line_items errors persist, which points at the schema design (a flat record cannot tie items to
  intents) more than at wording. Caveats: only 15 emails, one run each, and the prompt was tuned on the same
  15 emails it was scored on. [Only if you checked: the edit was confirmed present in desk/extract.py.]
- Possible fix to try later: one request per intent (a list of requests) instead of one flat record.

### Break it
1. Product described in words (`python -m desk check-skus`):
   - Line items with a SKU: 15. SKU not in catalog.csv: 0. SKU not written in the email: 0.
   - Line items with NO SKU (words only): 20.
   - The strict "never guess a SKU" prompt stopped invention, but the model cannot resolve
     "the 2-inch brass valve" to a SKU. Without catalog access, those 20 lines cannot become an order.
   - Fix: retrieval over the catalog (Challenge 4) and lookup tools (Challenge 6).
2. Policy question in chat: [what you asked, what Desk answered, whether it cited anything].
   Expected finding: it admits it has no policy documents (the honesty rule), so it is safe but cannot answer.
   Fix: RAG over the policies (Challenge 4).
3. Structured output guarantees format, not truth. Every output validated, yet 14% of labelled fields were wrong.

### Files committed
results.jsonl (v1), results_v2.jsonl, needs_review.jsonl (empty), labels/labels.json

### C4 Naive RAG


**What I built:** `ingest` splits the policies into chunks (about 500 tokens, 50 overlap), turns them into embeddings
and stores them. `ask` finds the 4 most similar chunks and tells the model to answer only from them, with citations.
Setup: Claude Sonnet 5.5 (Bedrock) for answers; local BAAI/bge-small-en-v1.5 for embeddings (Bedrock Titan gave 403);
[faiss | flat] as the vector store (Chroma was blocked by company application control).
**Done when**
- Policy questions get citations: "What discount applies to 300 units?" -> 7% tier, cited [bulk-pricing.md#1].
- Out-of-scope question ("Who is the CEO?"): [answered "Not in the documents." / other].
- Ingest is safe to re-run: the second run embedded 0 chunks and the chunk total stayed the same.

**Break it**
1. Exact SKU search ("MS-VLV-0200"): returned 4 unrelated chunks. The policies contain no SKUs, so nothing correct
   existed, but the search gave no sign that nothing matched.
2. Table question (bulk discount tiers): answered correctly from bulk-pricing.md#1.
3. Contradiction (opened items): it retrieved both returns policies and said they disagree. 2025-01-01 policy:
   opened items not returnable. 2026-07-01 policy: returnable within 14 days, 15% restocking fee. It could not say which
   one applies, because nothing tells it the newer one wins. (Noticing the conflict is partly because my prompt asks for
   it, and both documents being retrieved was not guaranteed.)


### C5 Advanced RAG, measured (DONE)

**What I built:** Structure-aware chunking (split on headings, keep tables together, add document title, section and effective date), hybrid retrieval (BM25 + dense vectors with reciprocal rank fusion), optional reranking, follow-up query rewriting and LLM faithfulness evaluation.

Setup: Claude Sonnet 5.5 via AWS Bedrock; local BAAI/bge-small-en-v1.5 embeddings; FAISS. Indexed 13 policy documents and 269 chunks, including catalog data.

**Done when**
- Golden set: 40 questions with expected chunk IDs.
- Recall@5 target >= 0.85: hybrid achieved 0.950.
- Exact SKU lookup: MS-VLV0200 retrieved correctly (2-inch Brass Ball Valve, INR 1,875).
- Contradictory policy: both versions retrieved; Desk identifies the conflict without assuming the newer policy supersedes the older one.
- Faithfulness judge: passed, with no unsupported claims.

**Retrieval ablation**

| Method | Recall@5 | MRR |
|---|---:|---:|
| Dense | 0.925 | 0.805 |
| BM25 | 0.775 | 0.607 |
| Hybrid | 0.950 | 0.720 |
| Hybrid + reranking | 0.875 | 0.828 |

C4 baseline: Recall@5 1.000, MRR 0.848 (document-level; not directly comparable with C5 chunk-level results).

**Break it**
1. Order status (MS-10422): Desk correctly said order status was not in the documents. Faithfulness passed.
2. Bulk discount: 340 × INR 1,875; correctly calculated 7% discount = INR 44,625 and subtotal = INR 5,92,875. Faithfulness passed.
3. Cancellation (MS-10422): explained the cancellation process and eligibility, without claiming to cancel the order. Faithfulness passed.

### C6 Tool calling

**What I built:** Five tools with JSON-schema parameters: `get_order`, `search_catalog`, `check_stock`, `calculate` and `search_policies`. Added a tool-calling agent loop that validates arguments, executes tools, returns results to the model and continues until a final answer. Tool calls and outcomes are logged in `logs/tool_calls.jsonl`. Calculator uses a safe AST evaluator. Tools are read-only.

**Done when**
- Order status: `MS-10422` -> In transit, retrieved from SQLite.
- Discount calculation: 340 × INR 1,875; 7% discount = INR 44,625; final amount = INR 5,92,875.
- Unknown order: `MS-99999` -> clear not-found response, no crash or fabricated status.
- Catalog and stock: `MS-VLV0200` -> 2-inch Brass Ball Valve, price 1,875, stock 744.
- Policy lookup: retrieved the 2026 opened-item return policy, including the 14-day window and 15% restocking fee.
- Test suite: `python -m pytest -v` -> 88 passed.

**Break it**
- Asked Desk to find all Apex Industries orders delayed more than 5 days, check stock and draft apologies.
- Desk identified that `get_order` only supports exact order-ID lookup. It cannot search orders by customer or filter by delay.
- It retrieved the relevant shipping-delay policy but did not invent order IDs, stock results or apologies.
- Limitation: the current C6 order database does not provide the Apex Industries records needed to complete this scenario. The seed-data notes mention 11 Apex orders, so this database coverage needs to be reconciled.
- No emails were sent and no order or credit-note actions were performed.

**Verification**
- CLI exposes the `agent` command.
- Tool-call log confirms successful order, calculator, catalog, stock and policy calls, plus structured handling of an unknown order.
- Added `logs/` to `.gitignore`.
- Live Bedrock tool calling tested successfully with the configured credentials.
- Stretch exercise (intentionally bad tool description) not tested.
### C7 Agent loop
### C8 MCP
### C9 Context engineering and memory   (before/after cost table here)
### C10 Harness
### C11 Durable workflows
### C12 Multi-agent   (found X of 10 mismatches; time and token multiple vs single agent)
### C13 Evals and observability
### C14 Security
### C15 Capstone
Seed data verified, with the date.
30 emails, 35 order-ID mentions, all valid.
The two returns policies and their effective dates.