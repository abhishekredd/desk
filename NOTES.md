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
- Done when evidence:
- Break it results:
### C2 Conversation
### C3 Structured outputs
### C4 Naive RAG
### C5 Advanced RAG, measured   (ablation table here)
### C6 Tool calling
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