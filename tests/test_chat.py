"""Offline tests for Challenge 2 (no network). Run:  python -m unittest discover tests -v"""
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import openai

try:  # newer openai releases depend on httpx2, older ones on httpx
    import httpx2 as httpx
except ImportError:
    import httpx  # type: ignore[import-not-found]

from desk import chat, llm


def convo(n_pairs, size=400):
    msgs = []
    for i in range(n_pairs):
        msgs += [{"role": "user", "content": f"q{i} " + "x" * size},
                 {"role": "assistant", "content": f"a{i} " + "y" * size}]
    return msgs


class TrimTests(unittest.TestCase):
    def test_no_drop_under_limit(self):
        m = convo(2) + [{"role": "user", "content": "new"}]
        self.assertEqual(chat.trim(m, 10_000), 0)
        self.assertEqual(len(m), 5)

    def test_drops_oldest_pairs_keeps_newest(self):
        m = convo(5) + [{"role": "user", "content": "newest"}]
        dropped = chat.trim(m, 500)
        self.assertGreater(dropped, 0)
        self.assertEqual(dropped % 2, 0)
        self.assertEqual(m[-1]["content"], "newest")
        self.assertEqual(m[0]["role"], "user")          # still starts on a user turn
        self.assertFalse(m[0]["content"].startswith("q0 "))

    def test_pin_first_keeps_first_exchange(self):
        m = convo(5) + [{"role": "user", "content": "newest"}]
        chat.trim(m, 500, pin_first=True)
        self.assertTrue(m[0]["content"].startswith("q0 "))
        self.assertTrue(m[1]["content"].startswith("a0 "))
        self.assertEqual(m[-1]["content"], "newest")
        self.assertEqual([x["role"] for x in m], ["user", "assistant"] * ((len(m) - 1) // 2) + ["user"])

    def test_huge_single_message_is_kept(self):
        m = [{"role": "user", "content": "z" * 100_000}]
        self.assertEqual(chat.trim(m, 100), 0)
        self.assertEqual(len(m), 1)


class SessionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.patch = mock.patch.object(chat, "SESSIONS", Path(self.tmp.name))
        self.patch.start()

    def tearDown(self):
        self.patch.stop()
        self.tmp.cleanup()

    def test_save_load_roundtrip(self):
        s = chat.Session(messages=convo(2), tin=10, tout=5, turns=2)
        chat.save_session("t1", s, "m")
        s2 = chat.Session()
        chat.load_session("t1", s2)
        self.assertEqual((s2.messages, s2.tin, s2.tout, s2.turns), (s.messages, 10, 5, 2))

    def test_missing_and_damaged(self):
        with self.assertRaises(llm.DeskError):
            chat.load_session("nope", chat.Session())
        (Path(self.tmp.name) / "bad.json").write_text("{not json", encoding="utf-8")
        with self.assertRaises(llm.DeskError):
            chat.load_session("bad", chat.Session())

    def test_name_validation_blocks_path_tricks(self):
        for bad in ["../x", "a/b", "", "a b", "x" * 41]:
            self.assertFalse(chat._valid_name(bad), bad)
        self.assertTrue(chat._valid_name("day1-test_2"))


def _conn_error():
    return openai.APIConnectionError(request=httpx.Request("POST", "http://x"))


class StreamRetryTests(unittest.TestCase):
    def setUp(self):
        p = mock.patch.object(llm.time, "sleep", lambda s: None)
        p.start()
        self.addCleanup(p.stop)
        mock.patch.dict(llm.os.environ, {"DESK_MODEL": "m"}).start()
        self.addCleanup(mock.patch.stopall)

    def _use(self, stream_fn):
        mock.patch.object(llm, "_provider", lambda: (openai, None, stream_fn)).start()

    def test_retry_before_first_token_then_success(self):
        calls = {"n": 0}

        def stream(model, msgs, temp, system=None):
            calls["n"] += 1
            if calls["n"] < 3:
                raise _conn_error()
            yield ("delta", "hi")
            yield ("usage", (5, 1, False))

        self._use(stream)
        out = list(llm.stream_chat([{"role": "user", "content": "x"}]))
        self.assertEqual(out, [("delta", "hi"), ("usage", (5, 1, False))])
        self.assertEqual(calls["n"], 3)

    def test_gives_up_after_three(self):
        def stream(model, msgs, temp, system=None):
            raise _conn_error()
            yield

        self._use(stream)
        with self.assertRaisesRegex(llm.DeskError, "Giving up after 3 attempts"):
            list(llm.stream_chat([{"role": "user", "content": "x"}]))

    def test_drop_mid_stream_is_not_retried(self):
        calls = {"n": 0}

        def stream(model, msgs, temp, system=None):
            calls["n"] += 1
            yield ("delta", "partial")
            raise _conn_error()

        self._use(stream)
        with self.assertRaisesRegex(llm.DeskError, "dropped while the answer was streaming"):
            list(llm.stream_chat([{"role": "user", "content": "x"}]))
        self.assertEqual(calls["n"], 1)

    def test_simulated_failures(self):
        def stream(model, msgs, temp, system=None):
            yield ("delta", "ok")
            yield ("usage", (1, 1, False))

        self._use(stream)
        self.assertEqual(len(list(llm.stream_chat([], simulate_failures=2))), 2)
        with self.assertRaises(llm.DeskError):
            list(llm.stream_chat([], simulate_failures=3))


class TurnTests(unittest.TestCase):
    def setUp(self):
        env = mock.patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("DESK_PRICE_IN_PER_M", None)
        os.environ.pop("DESK_PRICE_OUT_PER_M", None)

    def test_failed_turn_leaves_history_unchanged(self):
        s = chat.Session(messages=convo(1))
        with mock.patch.object(llm, "stream_chat", side_effect=llm.DeskError("boom")):
            chat.run_turn(s, "hello", None, None, 6000, False)
        self.assertEqual(len(s.messages), 2)

    def test_successful_turn_updates_history_and_totals(self):
        def fake(messages, **kw):
            yield ("delta", "Hello ")
            yield ("delta", "there")
            yield ("usage", (50, 7, False))

        s = chat.Session()
        with mock.patch.object(llm, "stream_chat", fake):
            chat.run_turn(s, "hi", None, None, 6000, False)
        self.assertEqual([m["content"] for m in s.messages], ["hi", "Hello there"])
        self.assertEqual((s.tin, s.tout, s.turns), (50, 7, 1))

    def test_followup_receives_full_history(self):
        seen = []

        def fake(messages, **kw):
            seen.append([m["content"] for m in messages])
            yield ("delta", "ok")
            yield ("usage", (1, 1, False))

        s = chat.Session()
        with mock.patch.object(llm, "stream_chat", fake):
            chat.run_turn(s, "My name is Ravi", None, None, 6000, False)
            chat.run_turn(s, "What is my name?", None, None, 6000, False)
        self.assertEqual(seen[1], ["My name is Ravi", "ok", "What is my name?"])


class CostTests(unittest.TestCase):
    def test_bad_or_missing_prices_give_none(self):
        with mock.patch.dict(os.environ, {"DESK_PRICE_IN_PER_M": "<USD per 1 million input tokens>",
                                          "DESK_PRICE_OUT_PER_M": "10"}):
            self.assertIsNone(llm.cost_usd(100, 100))
        with mock.patch.dict(os.environ):
            os.environ.pop("DESK_PRICE_IN_PER_M", None)
            self.assertIsNone(llm.cost_usd(100, 100))

    def test_cost_math(self):
        with mock.patch.dict(os.environ, {"DESK_PRICE_IN_PER_M": "2", "DESK_PRICE_OUT_PER_M": "8"}):
            self.assertAlmostEqual(llm.cost_usd(1_000_000, 500_000), 6.0)


class FileInputTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        for i in (1, 2, 3):
            (Path(self.tmp.name) / f"email_0{i}.txt").write_text(f"body {i}\nline two", encoding="utf-8")

    def test_glob_and_instruction_make_one_message(self):
        pattern = str(Path(self.tmp.name) / "email_0[1-2].txt")
        text = chat.read_files(f"{pattern} -- Extract the order lines")
        self.assertTrue(text.startswith("Extract the order lines\n\n"))
        self.assertIn("body 1\nline two", text)
        self.assertIn("body 2", text)
        self.assertNotIn("body 3", text)
        self.assertEqual(text.count("---"), 1)

    def test_missing_file_and_empty_usage(self):
        with self.assertRaises(llm.DeskError):
            chat.read_files(str(Path(self.tmp.name) / "nope.txt"))
        with self.assertRaises(llm.DeskError):
            chat.read_files("")

    def test_size_limit(self):
        big = Path(self.tmp.name) / "big.txt"
        big.write_text("x" * (chat.MAX_FILE_CHARS + 1), encoding="utf-8")
        with self.assertRaisesRegex(llm.DeskError, "over the"):
            chat.read_files(str(big))

    def test_paste_reads_until_end(self):
        import io
        with mock.patch("sys.stdin", io.StringIO("line a\nline b\n/end\nignored\n")):
            self.assertEqual(chat.read_paste(), "line a\nline b")
        with mock.patch("sys.stdin", io.StringIO("only text then EOF\n")):
            self.assertEqual(chat.read_paste(), "")


if __name__ == "__main__":
    unittest.main()
