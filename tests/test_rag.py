"""Offline tests for Challenge 4 (no network; uses the hash embedder and a temporary Chroma store)."""
import io
import contextlib
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from desk import chat, embed, llm, rag, vstore


def store_available(kind: str) -> bool:
    """True if this vector store can load here (Chroma/FAISS may be blocked on locked-down machines)."""
    try:
        with mock.patch.dict(os.environ, {"DESK_VECTOR_STORE": kind}):
            with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
                vstore.open_store(Path(d), "probe", "probe", create=True)
        return True
    except Exception:  # noqa: BLE001
        return False


AVAILABLE = {k: store_available(k) for k in ("chroma", "faiss", "flat")}

DOC_A = """# Returns Policy
**Effective date:** 2025-01-01

## 1. Returns
1.1 Unopened items may be returned within 30 days of delivery.
1.2 Opened items are not returnable. The restocking fee is 10 percent on accepted returns.
"""

DOC_LONG = "# Packaging Guide\n\n" + "\n".join(
    f"1.{i} Filler clause number {i} about packaging, labels and carton handling." for i in range(1, 80))

DOC_B = """# Bulk Pricing
**Effective date:** 2025-04-01

## 1. Discount tiers
1.1 Orders of 200 to 499 units earn a seven percent discount on the list price.
1.2 Orders of 500 units or more earn a twelve percent discount.
"""

DOC_C = "# Credit Terms\n\n1.1 Tier one credit limit is five lakh rupees with net thirty day payment terms.\n"


class Base(unittest.TestCase):
    STORE = "flat"

    def setUp(self):
        if not AVAILABLE[self.STORE]:
            self.skipTest(f"vector store '{self.STORE}' cannot load on this machine")
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)   # Chroma keeps files open on Windows
        self.addCleanup(self.tmp.cleanup)
        self.pol = Path(self.tmp.name) / "policies"
        self.chroma = Path(self.tmp.name) / "chroma"
        self.pol.mkdir()
        (self.pol / "returns-policy.md").write_text(DOC_A, encoding="utf-8")
        (self.pol / "bulk-pricing.md").write_text(DOC_B, encoding="utf-8")
        (self.pol / "credit-terms.md").write_text(DOC_C, encoding="utf-8")
        (self.pol / "packaging-guide.md").write_text(DOC_LONG, encoding="utf-8")
        env = mock.patch.dict(os.environ, {"DESK_EMBED_PROVIDER": "hash", "DESK_VECTOR_STORE": self.STORE})
        env.start()
        self.addCleanup(env.stop)

    def ingest(self, **kw):
        return rag.ingest(policies_dir=self.pol, chroma_dir=self.chroma, **kw)


class ChunkTests(unittest.TestCase):
    def test_short_text_is_one_chunk(self):
        self.assertEqual(rag.chunk_text("hello world"), ["hello world"])

    def test_long_text_properties(self):
        words = [f"w{i}" for i in range(3000)]
        text = " ".join(words)
        chunks = rag.chunk_text(text)
        size = rag.CHUNK_TOKENS * rag.CHARS_PER_TOKEN
        self.assertGreater(len(chunks), 2)
        for c in chunks:
            self.assertTrue(c.strip())
            self.assertLessEqual(len(c), size)
            cw = c.split()
            # every chunk is a contiguous run of whole words (no mid-word cuts)
            i = words.index(cw[0])
            self.assertEqual(words[i:i + len(cw)], cw)
        # consecutive chunks overlap, and together they cover every word
        for a, b in zip(chunks, chunks[1:]):
            self.assertIn(b.split()[0], a.split())
        self.assertEqual(set(" ".join(chunks).split()), set(words))

    def test_no_whitespace_still_terminates(self):
        chunks = rag.chunk_text("x" * 10_000)
        self.assertGreater(len(chunks), 1)
        self.assertEqual(len("".join(chunks)) >= 10_000, True)


class IngestCases:
    def test_idempotent(self):
        first = self.ingest()
        self.assertEqual((first["docs"], first["new"], first["unchanged"]), (4, 4, 0))
        n = first["total_chunks"]
        self.assertGreaterEqual(n, 6)          # the long packaging guide needs several chunks
        second = self.ingest()
        self.assertEqual((second["new"], second["updated"], second["unchanged"]), (0, 0, 4))
        self.assertEqual(second["chunks_embedded"], 0)
        self.assertEqual(second["total_chunks"], n)   # no duplicates

    def test_changed_doc_replaced_and_removed_doc_deleted(self):
        before = self.ingest()["total_chunks"]
        (self.pol / "bulk-pricing.md").write_text(DOC_B + "\n1.3 A zebrafish surcharge applies.\n", encoding="utf-8")
        st = self.ingest()
        self.assertEqual((st["updated"], st["unchanged"]), (1, 3))
        self.assertEqual(st["total_chunks"], before)          # replaced, not appended
        hit = rag.Retriever(self.chroma).retrieve("zebrafish", 1)[0]
        self.assertIn("zebrafish", hit.text)
        (self.pol / "credit-terms.md").unlink()
        st = self.ingest()
        self.assertEqual(st["removed"], 1)
        docs = {h.doc for h in rag.Retriever(self.chroma).retrieve("credit limit net thirty", 10)}
        self.assertNotIn("credit-terms.md", docs)

    def test_rebuild_and_empty_folder(self):
        self.ingest()
        self.assertEqual(self.ingest(rebuild=True)["new"], 4)
        empty = Path(self.tmp.name) / "none"
        empty.mkdir()
        with self.assertRaises(llm.DeskError):
            rag.ingest(policies_dir=empty, chroma_dir=self.chroma)

    def test_collection_name_depends_on_embedding_model(self):
        self.assertNotEqual(rag.collection_name("azure:a"), rag.collection_name("azure:b"))
        self.assertLessEqual(len(rag.collection_name("azure:" + "x" * 200)), 63)


class RetrieverCases:
    def test_returns_relevant_chunk_with_scores(self):
        self.ingest()
        hits = rag.Retriever(self.chroma).retrieve("restocking fee for opened items", 4)
        self.assertEqual(hits[0].doc, "returns-policy.md")
        self.assertTrue(all(-1.0 <= h.score <= 1.0 for h in hits))
        self.assertEqual(hits, sorted(hits, key=lambda h: -h.score))
        self.assertTrue(all(h.id == f"{h.doc}#{h.idx}" for h in hits))

    def test_missing_index_is_a_clear_error(self):
        with self.assertRaisesRegex(llm.DeskError, "ingest"):
            rag.Retriever(self.chroma)


for _kind in ("chroma", "faiss", "flat"):
    for _cases in (IngestCases, RetrieverCases):
        _name = f"{_cases.__name__.replace('Cases', 'Tests')}_{_kind}"
        globals()[_name] = type(_name, (_cases, Base), {"STORE": _kind})


class FileStoreTests(Base):
    """Behaviour specific to the JSON-backed stores (flat/faiss) and to a blocked Chroma."""

    def test_flat_and_faiss_agree_on_ranking(self):
        if not AVAILABLE["faiss"]:
            self.skipTest("faiss cannot load here")
        results = {}
        for kind in ("flat", "faiss"):
            with mock.patch.dict(os.environ, {"DESK_VECTOR_STORE": kind}):
                self.ingest()
                hits = rag.Retriever(self.chroma).retrieve("opened items restocking fee", 4)
                results[kind] = hits
        flat, fa = results["flat"], results["faiss"]
        self.assertEqual([round(h.score, 4) for h in flat], [round(h.score, 4) for h in fa])
        # chunks with exactly equal scores (here: zero overlap with the query) may come back in any order,
        # so compare ids only for hits that actually scored
        self.assertEqual([h.id for h in flat if h.score > 1e-3], [h.id for h in fa if h.score > 1e-3])
        self.assertEqual(flat[0].doc, "returns-policy.md")

    def test_persists_across_instances_and_survives_reopen(self):
        self.ingest()
        again = rag.Retriever(self.chroma)            # a brand-new object reads the saved file
        self.assertEqual(again.retrieve("restocking fee", 1)[0].doc, "returns-policy.md")

    def test_damaged_index_file_gives_clear_error(self):
        self.ingest()
        for f in (self.chroma / "filestore").glob("*.json"):
            f.write_text("{not json", encoding="utf-8")
        with self.assertRaisesRegex(llm.DeskError, "--rebuild"):
            rag.Retriever(self.chroma)

    def test_index_built_with_other_embedding_model_is_rejected(self):
        self.ingest()
        f = next((self.chroma / "filestore").glob("*.json"))
        data = __import__("json").loads(f.read_text(encoding="utf-8"))
        data["embed_id"] = "azure:something-else"
        f.write_text(__import__("json").dumps(data), encoding="utf-8")
        with self.assertRaisesRegex(llm.DeskError, "stale"):
            rag.Retriever(self.chroma)

    def test_blocked_chroma_reports_the_real_cause(self):
        import sys
        with mock.patch.dict(os.environ, {"DESK_VECTOR_STORE": "chroma"}), \
                mock.patch.dict(sys.modules, {"chromadb": None}):
            with self.assertRaises(llm.DeskError) as cm:
                self.ingest()
        msg = str(cm.exception)
        self.assertIn("could not be loaded", msg)
        self.assertIn("DESK_VECTOR_STORE=faiss", msg)
        self.assertNotIn("not installed", msg)

    def test_unknown_store_name(self):
        with mock.patch.dict(os.environ, {"DESK_VECTOR_STORE": "pinecone"}):
            with self.assertRaisesRegex(llm.DeskError, "Unknown DESK_VECTOR_STORE"):
                self.ingest()


class PromptAndCitationTests(unittest.TestCase):
    HITS = [rag.Hit("returns-policy.md", 2, "text a", 0.7), rag.Hit("bulk-pricing.md", 1, "text b", 0.6)]

    def test_check_citations(self):
        ans = "Opened items: 14 days [returns-policy.md#2]. Fee 15% [bulk-pricing.md#1, warranty.md#9]. See [1]."
        cited, bad = rag.check_citations(ans, self.HITS)
        self.assertEqual(cited, ["returns-policy.md#2", "bulk-pricing.md#1", "warranty.md#9"])
        self.assertEqual(bad, ["warranty.md#9"])
        self.assertEqual(rag.check_citations("no citations here", self.HITS), ([], []))

    def test_not_in_documents_detection(self):
        for ok in ("Not in the documents.", "not in the documents", "  NOT IN THE DOCUMENTS  "):
            self.assertTrue(rag.is_not_in_docs(ok), ok)
        self.assertFalse(rag.is_not_in_docs("Not in the documents, but I think 14 days."))

    def test_augment_contains_labels_and_question(self):
        out = rag.augment("What is the fee?", self.HITS)
        self.assertIn("[returns-policy.md#2]\ntext a", out)
        self.assertTrue(out.endswith("Question: What is the fee?"))


class ChatRagTests(unittest.TestCase):
    def test_turn_sends_context_but_stores_plain_question(self):
        seen = {}

        def fake(messages, **kw):
            seen["messages"], seen["system"] = messages, kw.get("system")
            yield ("delta", "Fee is 10% [returns-policy.md#2] and 99% [nope.md#1].")
            yield ("usage", (10, 5, False))

        retr = mock.Mock()
        retr.retrieve.return_value = [rag.Hit("returns-policy.md", 2, "restocking fee 10 percent", 0.8)]
        s = chat.Session()
        buf = io.StringIO()
        with mock.patch.object(llm, "stream_chat", fake), contextlib.redirect_stdout(buf):
            chat.run_turn(s, "what is the fee?", None, None, 6000, False, retr, True, 4)
        retr.retrieve.assert_called_once_with("what is the fee?", 4)
        self.assertEqual(seen["system"], rag.RAG_SYSTEM)
        self.assertIn("restocking fee 10 percent", seen["messages"][-1]["content"])    # context was sent
        self.assertEqual(s.messages[0]["content"], "what is the fee?")                 # history stays plain
        self.assertIn("WARNING cites chunks that were NOT retrieved: nope.md#1", buf.getvalue())
        self.assertIn("similarity 0.800", buf.getvalue())                              # --debug output

    def test_followup_uses_raw_message_for_retrieval(self):
        """Documents the naive behaviour Challenge 5 fixes: a vague follow-up is embedded as-is."""
        retr = mock.Mock()
        retr.retrieve.return_value = []

        def fake(messages, **kw):
            yield ("delta", "ok")
            yield ("usage", (1, 1, False))

        s = chat.Session()
        with mock.patch.object(llm, "stream_chat", fake), contextlib.redirect_stdout(io.StringIO()):
            chat.run_turn(s, "what is the bulk discount for 300 units?", None, None, 6000, False, retr, False, 4)
            chat.run_turn(s, "what about for bulk?", None, None, 6000, False, retr, False, 4)
        self.assertEqual(retr.retrieve.call_args_list[1].args[0], "what about for bulk?")

    def test_retrieval_failure_leaves_history_clean(self):
        retr = mock.Mock()
        retr.retrieve.side_effect = llm.DeskError("embedding service down")
        s = chat.Session()
        with contextlib.redirect_stdout(io.StringIO()):
            chat.run_turn(s, "hello", None, None, 6000, False, retr, False, 4)
        self.assertEqual(s.messages, [])


class ProviderConfigTests(unittest.TestCase):
    def test_model_resolves_per_provider(self):
        with mock.patch.dict(os.environ, {"DESK_PROVIDER": "bedrock", "DESK_MODEL": "generic",
                                          "DESK_MODEL_BEDROCK": "global.anthropic.claude-sonnet-5-5",
                                          "DESK_MODEL_AZURE": "gpt-x"}):
            self.assertEqual(llm.default_model(), "global.anthropic.claude-sonnet-5-5")
            os.environ["DESK_PROVIDER"] = "azure"
            self.assertEqual(llm.default_model(), "gpt-x")
            os.environ["DESK_PROVIDER"] = "anthropic"
            self.assertEqual(llm.default_model(), "generic")       # falls back to DESK_MODEL
        with mock.patch.dict(os.environ, {"DESK_PROVIDER": "anthropic"}):
            os.environ.pop("DESK_MODEL", None)
            os.environ.pop("DESK_MODEL_ANTHROPIC", None)
            with self.assertRaisesRegex(llm.DeskError, "No chat model set"):
                llm.default_model()

    def test_prices_per_provider_with_fallback_and_blank_values(self):
        env = {"DESK_PROVIDER": "bedrock", "DESK_PRICE_IN_PER_M_BEDROCK": "3", "DESK_PRICE_OUT_PER_M_BEDROCK": "15",
               "DESK_PRICE_IN_PER_M": "1", "DESK_PRICE_OUT_PER_M": "1"}
        with mock.patch.dict(os.environ, env):
            self.assertAlmostEqual(llm.cost_usd(1_000_000, 1_000_000), 18.0)
            os.environ["DESK_PROVIDER"] = "azure"                  # no azure-specific prices -> generic ones
            self.assertAlmostEqual(llm.cost_usd(1_000_000, 1_000_000), 2.0)
            os.environ["DESK_PRICE_IN_PER_M_AZURE"] = ""           # blank .env line counts as unset
            self.assertAlmostEqual(llm.cost_usd(1_000_000, 0), 1.0)
        with mock.patch.dict(os.environ, {"DESK_PROVIDER": "azure"}):
            for k in ("DESK_PRICE_IN_PER_M", "DESK_PRICE_OUT_PER_M"):
                os.environ.pop(k, None)
            self.assertIsNone(llm.cost_usd(10, 10))


try:
    import boto3  # noqa: F401
    HAVE_BOTO = True
except ImportError:
    HAVE_BOTO = False


@unittest.skipUnless(HAVE_BOTO, "boto3 not installed")
class BedrockEmbedTests(unittest.TestCase):
    def setUp(self):
        env = mock.patch.dict(os.environ, {"DESK_EMBED_PROVIDER": "bedrock", "AWS_REGION": "us-east-1"})
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("DESK_BEDROCK_EMBED_MODEL", None)
        sleep = mock.patch.object(embed.time, "sleep", lambda s: None)
        sleep.start()
        self.addCleanup(sleep.stop)

    @staticmethod
    def _ok(vec, tokens=7):
        import json
        return {"body": io.BytesIO(json.dumps({"embedding": vec, "inputTextTokenCount": tokens}).encode())}

    @staticmethod
    def _err(code):
        from botocore.exceptions import ClientError
        return ClientError({"Error": {"Code": code, "Message": "nope"}}, "InvokeModel")

    def test_embeds_each_text_and_defaults_to_titan_v2(self):
        client = mock.Mock()
        client.invoke_model.side_effect = [self._ok([1.0, 0.0]), self._ok([0.0, 1.0])]
        with mock.patch("boto3.client", return_value=client):
            vecs, tokens = embed.embed_documents(["a", "b"])
        self.assertEqual((vecs, tokens), ([[1.0, 0.0], [0.0, 1.0]], 14))
        self.assertEqual(client.invoke_model.call_args.kwargs["modelId"], "amazon.titan-embed-text-v2:0")
        self.assertEqual(embed.embed_id(), "bedrock:amazon.titan-embed-text-v2:0")

    def test_throttling_is_retried_then_succeeds(self):
        client = mock.Mock()
        client.invoke_model.side_effect = [self._err("ThrottlingException"), self._ok([0.5])]
        with mock.patch("boto3.client", return_value=client), contextlib.redirect_stderr(io.StringIO()):
            vecs, _ = embed.embed_documents(["a"])
        self.assertEqual(vecs, [[0.5]])
        self.assertEqual(client.invoke_model.call_count, 2)

    def test_gives_up_after_three_throttles(self):
        client = mock.Mock()
        client.invoke_model.side_effect = [self._err("ThrottlingException")] * 3
        with mock.patch("boto3.client", return_value=client), contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaisesRegex(llm.DeskError, "Giving up after 3 attempts"):
                embed.embed_documents(["a"])

    def test_access_denied_gives_actionable_message_without_retry(self):
        client = mock.Mock()
        client.invoke_model.side_effect = [self._err("AccessDeniedException")]
        with mock.patch("boto3.client", return_value=client):
            with self.assertRaisesRegex(llm.DeskError, "bedrock:InvokeModel"):
                embed.embed_documents(["a"])
        self.assertEqual(client.invoke_model.call_count, 1)


if __name__ == "__main__":
    unittest.main()
