"""Offline tests for Challenge 3 (no network). Run:  python -m unittest discover tests -v"""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from pydantic import ValidationError

from desk import evaluate, extract, llm
from desk.schema import OrderRequest, strict_schema

GOOD = {
    "customer": "Kaveri Pumps", "intent": "order", "secondary_intents": ["status"], "order_id": None,
    "line_items": [{"sku": "MS-BRG0210", "description": None, "quantity": 24, "unit": None},
                  {"sku": None, "description": "2 inch brass ball valve", "quantity": 2, "unit": "dozen"}],
    "requested_date": "2026-10-12", "urgency": "normal", "confidence": 0.9, "summary": "Order bearings.",
}


def comp(obj, truncated=False):
    text = obj if isinstance(obj, str) else json.dumps(obj)
    return llm.Completion(text, 100, 50, 0.5, 1, truncated)


class SchemaTests(unittest.TestCase):
    def test_valid_example_passes(self):
        self.assertEqual(OrderRequest.model_validate(GOOD).intent, "order")
        OrderRequest.model_validate_json(json.dumps({**GOOD, "confidence": 1}))  # int where float expected

    def test_rejections(self):
        bad_cases = {
            "bad sku": {**GOOD, "line_items": [{"sku": "MS-VLV-0200", "description": None, "quantity": 1, "unit": None}]},
            "zero qty": {**GOOD, "line_items": [{"sku": None, "description": "x", "quantity": 0, "unit": None}]},
            "item with nothing": {**GOOD, "line_items": [{"sku": None, "description": " ", "quantity": 1, "unit": None}]},
            "bad intent": {**GOOD, "intent": "refund"},
            "fake date": {**GOOD, "requested_date": "2026-02-30"},
            "wrong date format": {**GOOD, "requested_date": "12 Oct 2026"},
            "confidence >1": {**GOOD, "confidence": 1.5},
            "secondary repeats primary": {**GOOD, "secondary_intents": ["order"]},
            "extra key": {**GOOD, "notes": "hi"},
            "quantity as word": {**GOOD, "line_items": [{"sku": None, "description": "x", "quantity": "two", "unit": None}]},
            "bad order id": {**GOOD, "order_id": "10422"},
        }
        for name, obj in bad_cases.items():
            with self.assertRaises(ValidationError, msg=name):
                OrderRequest.model_validate_json(json.dumps(obj))

    def test_strict_schema_rules(self):
        s = strict_schema()

        def check(node):
            if isinstance(node, dict):
                if "properties" in node:
                    self.assertIs(node["additionalProperties"], False)
                    self.assertEqual(node["required"], list(node["properties"]))
                self.assertNotIn("default", node)
                for v in node.values():
                    check(v)
            elif isinstance(node, list):
                for v in node:
                    check(v)
        check(s)


class RepairLoopTests(unittest.TestCase):
    def run_with(self, responses):
        seq = iter(responses)
        calls = []

        def fake(system, messages, schema, name, **kw):
            calls.append([m["content"] for m in messages])
            return next(seq)

        with mock.patch.object(llm, "generate_json", fake), mock.patch.dict(llm.os.environ, {"DESK_MODEL": "m"}):
            return extract.extract_text("From: x\nbody", "email_01.txt"), calls

    def test_valid_first_time(self):
        o, calls = self.run_with([comp(GOOD)])
        self.assertEqual((o.status, o.attempts), ("ok", 1))
        self.assertEqual(len(calls), 1)
        self.assertIn("<email>", calls[0][0])

    def test_repair_feeds_error_back_then_succeeds(self):
        bad = {**GOOD, "requested_date": "2026-02-30"}
        o, calls = self.run_with([comp(bad), comp(GOOD)])
        self.assertEqual((o.status, o.attempts), ("ok", 2))
        self.assertEqual(o.input_tokens, 200)  # tokens add up across attempts
        self.assertIn("requested_date", calls[1][-1])
        self.assertIn("failed validation", calls[1][-1])

    def test_garbage_then_json_succeeds_on_second_repair(self):
        o, _ = self.run_with([comp("Sure! Here is the JSON: {...}"), comp({**GOOD, "confidence": 3}), comp(GOOD)])
        self.assertEqual((o.status, o.attempts), ("ok", 3))

    def test_needs_review_after_two_repairs(self):
        bad = {**GOOD, "intent": "refund"}
        o, calls = self.run_with([comp(bad)] * 3)
        self.assertEqual(o.status, "needs_review")
        self.assertEqual(len(calls), 3)               # 1 initial + 2 repairs, no more
        self.assertIn("intent", o.error)
        self.assertIsNone(o.data)
        self.assertIn("refund", o.raw)

    def test_truncation_is_reported(self):
        o, _ = self.run_with([comp('{"customer": "Kav', truncated=True)] * 3)
        self.assertEqual(o.status, "needs_review")
        self.assertIn("cut off", o.error)


class EvalTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        (root / "labels").mkdir()
        (root / "emails").mkdir()
        for n in ("email_01.txt", "email_02.txt", "email_03.txt"):
            (root / "emails" / n).write_text("Subject: s\n\nMS-BRG0210 please", encoding="utf-8")
        (root / "catalog.csv").write_text("sku,name,category,unit_price,stock,specs\nMS-BRG0210,b,c,1,1,s\n",
                                          encoding="utf-8")
        for target, val in (("ROOT", root), ("LABELS", root / "labels" / "labels.json"),
                            ("EMAILS", root / "emails")):
            p = mock.patch.object(evaluate, target, val)
            p.start()
            self.addCleanup(p.stop)
        self.root = root

    def label(self, **kw):
        base = {"customer": "Kaveri Pumps", "intent": "order", "secondary_intents": [], "order_id": None,
                "line_items": [{"sku": "MS-BRG0210", "quantity": 24}], "requested_date": "2026-10-12",
                "urgency": "normal"}
        return {**base, **kw}

    def write(self, labels, results):
        (self.root / "labels" / "labels.json").write_text(json.dumps(labels), encoding="utf-8")
        with open(self.root / "results.jsonl", "w", encoding="utf-8") as fh:
            for r in results:
                fh.write(json.dumps(r) + "\n")

    def test_compare_fields(self):
        data = {**GOOD, "line_items": [{"sku": "MS-BRG0210", "description": None, "quantity": 24, "unit": None}],
                "secondary_intents": [], "customer": "Kaveri Pumps Pvt Ltd"}
        res = evaluate.compare(self.label(), data)
        self.assertTrue(all(res.values()), res)        # company-name containment counts as a match
        data["line_items"][0]["quantity"] = 25
        data["intent"] = "status"
        res = evaluate.compare(self.label(), data)
        self.assertFalse(res["line_items"])
        self.assertFalse(res["intent"])
        self.assertTrue(res["customer"])

    def test_mixed_none_sku_and_quantity_do_not_crash(self):
        label = self.label(line_items=[{"sku": None, "quantity": 2}, {"sku": "MS-BRG0210", "quantity": 24},
                                       {"sku": None, "quantity": None}])
        data = {**GOOD, "secondary_intents": [], "line_items": [
            {"sku": "MS-BRG0210", "description": None, "quantity": 24, "unit": None},
            {"sku": None, "description": "x", "quantity": None, "unit": None},
            {"sku": None, "description": "y", "quantity": 2, "unit": "dozen"}]}
        self.assertTrue(evaluate.compare(label, data)["line_items"])   # same items, different order
        data["line_items"].pop()
        self.assertFalse(evaluate.compare(label, data)["line_items"])

    def test_needs_review_counts_as_wrong(self):
        self.assertFalse(any(evaluate.compare(self.label(), None).values()))

    def test_item_f1_counts_fabricated_sku_as_error(self):
        tp, fp, fn = evaluate._prf(evaluate._item_keys([{"sku": None, "quantity": 2}]),
                                   evaluate._item_keys([{"sku": "MS-VLV0200", "quantity": 2}]))
        self.assertEqual((tp, fp, fn), (0, 1, 1))

    def test_run_eval_prints_report(self):
        ok = {"file": "email_01.txt", "status": "ok", "data": {**GOOD, "secondary_intents": [],
              "customer": "Kaveri Pumps", "line_items": [{"sku": "MS-BRG0210", "description": None,
                                                           "quantity": 24, "unit": None}]}}
        rev = {"file": "email_02.txt", "status": "needs_review", "data": None}
        self.write({"_instructions": "x", "email_01.txt": self.label(), "email_02.txt": self.label(),
                    "email_03.txt": {"intent": None, "urgency": None}}, [ok, rev])
        import io, contextlib
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(evaluate.run_eval(), 0)
        out = buf.getvalue()
        self.assertIn("2 hand-labelled emails", out)
        self.assertIn("not labelled yet", out)
        self.assertIn("1 needs_review", out)
        self.assertIn("intent", out)

    def test_label_template_never_overwrites(self):
        self.assertEqual(evaluate.write_label_template(), 0)
        labels = json.loads((self.root / "labels" / "labels.json").read_text(encoding="utf-8"))
        self.assertEqual(len([k for k in labels if not k.startswith("_")]), 15)
        (self.root / "labels" / "labels.json").write_text('{"mine": 1}', encoding="utf-8")
        self.assertEqual(evaluate.write_label_template(), 1)
        self.assertIn("mine", (self.root / "labels" / "labels.json").read_text(encoding="utf-8"))

    def test_check_skus(self):
        items = [{"sku": "MS-BRG0210", "description": None, "quantity": 1, "unit": None},   # fine
                 {"sku": "MS-VLV0200", "description": "brass valve", "quantity": 1, "unit": None},  # invented + not in catalog
                 {"sku": None, "description": "words only", "quantity": 1, "unit": None}]
        row = {"file": "email_01.txt", "status": "ok", "data": {**GOOD, "line_items": items}}
        self.write({}, [row])
        import io, contextlib
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            evaluate.check_skus()
        out = buf.getvalue()
        self.assertIn("carry a SKU:            2", out)
        self.assertIn("not in catalog.csv:               1", out)
        self.assertIn("not written anywhere in the email: 1", out)
        self.assertIn("NO SKU (words only):    1", out)


if __name__ == "__main__":
    unittest.main()
