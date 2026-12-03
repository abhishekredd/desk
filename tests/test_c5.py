from desk.rag import Chunk, metrics, prefer_latest_policy, structure_chunks


def test_structure_chunks_keep_context_and_date():
    text = "# Returns\n**Effective date:** 2026-07-01\n\n## 1. Opened items\n\nOpened items are returnable.\n"
    chunks = structure_chunks(text, "returns-policy-2026.md")
    section = next(c for c in chunks if c["section"] == "1. Opened items")
    assert section["id"] == "returns-policy-2026.md#1-opened-items"
    assert "Document: Returns" in section["text"]
    assert "Effective date: 2026-07-01" in section["text"]


def test_table_remains_in_one_chunk():
    text = "# Pricing\n**Effective date:** 2025-01-01\n\n## 1. Tiers\n\n| Qty | Discount |\n|---|---|\n| 50-199 | 3% |\n| 200-499 | 7% |\n"
    chunks = structure_chunks(text, "pricing.md", max_chars=100)
    table_chunks = [c for c in chunks if "| Qty |" in c["text"]]
    assert len(table_chunks) == 1
    assert "| 200-499 | 7% |" in table_chunks[0]["text"]


def test_newer_version_is_prioritized():
    old = Chunk("returns-policy.md#1-return-eligibility", "returns-policy.md", "Return eligibility", "2025-01-01", "old", [])
    new = Chunk("returns-policy-2026.md#2-opened-items", "returns-policy-2026.md", "Opened items", "2026-07-01", "new", [])
    ranked = prefer_latest_policy([(old, .9), (new, .5)], "opened items return")
    assert ranked[0][0].id == new.id


def test_retrieval_metrics():
    result = metrics([["a", "b", "c"], ["x", "y"]], [["b"], ["z"]])
    assert result["recall_at_5"] == .5
    assert result["mrr"] == .25
