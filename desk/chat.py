"""Challenge 2: interactive chat. 'Memory' is just resending the message list every turn."""
import glob
import json
import os
import re
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from . import llm, rag

ROOT = Path(__file__).resolve().parent.parent
SESSIONS = ROOT / "sessions"
NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,40}$")
DEFAULT_LIMIT = int(os.environ.get("DESK_HISTORY_TOKEN_LIMIT", "6000"))

HELP = """Commands:
  /reset          clear the conversation and the token totals
  /save <name>    save this session to sessions/<name>.json
  /load <name>    load a saved session and continue it
  /list           list saved sessions
  /history        show what is currently in the history
  /debug          toggle printing of the retrieved chunks each turn (RAG only)
  /paste          send a multi-line message (finish with a line containing only /end)
  /file <paths> [-- instruction]
                  send the contents of text file(s) as ONE message; globs work, e.g.
                  /file emails\\email_0[1-5].txt -- Extract the order lines from these emails
  /help           this help
  /quit           leave (Ctrl+C or Ctrl+D also works)"""


@dataclass
class Session:
    messages: list = field(default_factory=list)
    tin: int = 0     # sum of input tokens across turns (the history is billed again every turn)
    tout: int = 0
    turns: int = 0
    dropped: int = 0

    def reset(self):
        self.messages, self.tin, self.tout, self.turns, self.dropped = [], 0, 0, 0, 0


def est_tokens(text: str) -> int:
    """Rough estimate (~4 characters per token). The real count comes back from the API each turn."""
    return len(text) // 4 + 4


def history_tokens(messages: list) -> int:
    return sum(est_tokens(m["content"]) for m in messages)


def trim(messages: list, limit: int, pin_first: bool = False) -> int:
    """Sliding window: drop the oldest user+assistant pairs until under `limit` (estimated tokens).

    The newest message is never dropped. With pin_first, the first exchange is kept forever.
    Mutates `messages`; returns how many messages were dropped.
    """
    start = 2 if pin_first and len(messages) > 2 else 0
    dropped = 0
    while history_tokens(messages) > limit and len(messages) - start > 1:
        n = 2 if len(messages) - start > 2 else 1
        del messages[start:start + n]
        dropped += n
    return dropped


# ------------------------------------------------------------------ multi-line input
MAX_FILE_CHARS = 50_000


def read_files(arg: str) -> str:
    """Read one or more text files (globs allowed) and join them into one message.

    Syntax: '<path> [<path> ...] [-- instruction]'. The optional instruction goes first.
    """
    paths_part, _, instruction = arg.partition(" -- ")
    paths = []
    for token in paths_part.split():
        token = os.path.expanduser(token)
        paths += sorted(glob.glob(token)) or [token]
    if not paths:
        raise llm.DeskError("Usage: /file <path> [more paths] [-- instruction]")
    parts = []
    for p in paths:
        try:
            parts.append(Path(p).read_text(encoding="utf-8").strip())
        except (OSError, UnicodeDecodeError) as e:
            raise llm.DeskError(f"Could not read '{p}': {e}") from e
    text = "\n\n---\n\n".join(parts)
    if instruction.strip():
        text = instruction.strip() + "\n\n" + text
    if len(text) > MAX_FILE_CHARS:
        raise llm.DeskError(f"That is {len(text):,} characters, over the {MAX_FILE_CHARS:,} limit "
                            "for one message.")
    return text


def read_paste() -> str:
    """Read lines until a line containing only /end. Returns '' if cancelled."""
    print("Paste your text, then type /end on its own line (Ctrl+C cancels).")
    lines = []
    while True:
        try:
            line = input()
        except (EOFError, KeyboardInterrupt):
            return ""
        if line.strip() == "/end":
            return "\n".join(lines).strip()
        lines.append(line)


# ------------------------------------------------------------------ sessions on disk
def _valid_name(name: str) -> bool:
    return bool(NAME_RE.match(name))


def save_session(name: str, s: Session, model: str) -> Path:
    SESSIONS.mkdir(exist_ok=True)
    path = SESSIONS / f"{name}.json"
    data = {"name": name, "saved_at": datetime.now().isoformat(timespec="seconds"), "model": model,
            "messages": s.messages,
            "totals": {"input_tokens": s.tin, "output_tokens": s.tout, "turns": s.turns}}
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def load_session(name: str, s: Session) -> None:
    path = SESSIONS / f"{name}.json"
    if not path.exists():
        raise llm.DeskError(f"No saved session called '{name}'. Use /list to see saved sessions.")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        msgs = data["messages"]
        assert isinstance(msgs, list)
        for i, m in enumerate(msgs):
            assert m["role"] == ("user" if i % 2 == 0 else "assistant") and isinstance(m["content"], str)
        assert len(msgs) % 2 == 0, "history must end with an assistant reply"
    except (OSError, ValueError, KeyError, TypeError, AssertionError) as e:
        raise llm.DeskError(f"Session file '{name}.json' is damaged or not a Desk session ({e}).") from e
    t = data.get("totals", {})
    s.messages = msgs
    s.tin, s.tout, s.turns = t.get("input_tokens", 0), t.get("output_tokens", 0), t.get("turns", 0)


# ------------------------------------------------------------------ one chat turn
def run_turn(s: Session, text: str, model, temperature, limit: int, pin_first: bool,
             retriever=None, debug: bool = False, top_k: int = rag.TOP_K) -> None:
    s.messages.append({"role": "user", "content": text})
    dropped = trim(s.messages, limit, pin_first)
    if dropped:
        s.dropped += dropped
        print(f"[window] dropped {dropped} oldest message(s) to stay under ~{limit} tokens")
    if history_tokens(s.messages) > limit:
        print("[window] warning: the latest message alone is over the limit; sending it anyway")

    # Naive RAG: retrieve with the RAW latest message (no query rewriting; Challenge 5 fixes that).
    # Only the plain question is kept in history; the retrieved context is sent for this turn only.
    send, system, hits = s.messages, None, []
    if retriever is not None:
        try:
            hits = retriever.retrieve(text, top_k)
        except llm.DeskError as e:
            s.messages.pop()
            print(f"desk: error: {e}\n(your message was not added to the history; send it again)")
            return
        if debug:
            print(rag.format_hits(hits))
        send = s.messages[:-1] + [{"role": "user", "content": rag.augment(text, hits)}]
        system = rag.RAG_SYSTEM

    start = time.perf_counter()
    first, parts, usage = None, [], None
    print("desk> ", end="", flush=True)
    try:
        for kind, val in llm.stream_chat(send, model=model, temperature=temperature, system=system):
            if kind == "delta":
                if first is None:
                    first = time.perf_counter() - start
                parts.append(val)
                print(val, end="", flush=True)
            else:
                usage = val
    except llm.DeskError as e:
        s.messages.pop()
        print(f"\ndesk: error: {e}\n(your message was not added to the history; send it again)")
        return
    except KeyboardInterrupt:
        s.messages.pop()
        print("\n[interrupted; your message was not added to the history]")
        return
    print()

    answer = "".join(parts)
    if not answer.strip():
        s.messages.pop()
        print("[the model returned no visible text, possibly because hidden reasoning used the whole "
              "output cap; raise DESK_MAX_OUTPUT_TOKENS in .env and try again]")
        return

    tin, tout, truncated = usage or (0, 0, False)
    s.messages.append({"role": "assistant", "content": answer})
    s.tin += tin
    s.tout += tout
    s.turns += 1
    if truncated:
        print("[warning: the answer was cut off at the output token limit]")
    if retriever is not None:
        cited, bad = rag.check_citations(answer, hits)
        if cited or bad:
            note = "cited: " + (", ".join(cited) or "nothing")
            if bad:
                note += " | WARNING cites chunks that were NOT retrieved: " + ", ".join(bad)
            print(f"[{note}]")
    cost = llm.cost_usd(s.tin, s.tout)
    cost_s = f" | cost ${cost:.5f}" if cost is not None else ""
    print(f"[turn {s.turns} | in {tin} out {tout} | first token {first or 0:.1f}s, total "
          f"{time.perf_counter() - start:.1f}s | session in {s.tin} out {s.tout}{cost_s} | "
          f"history ~{history_tokens(s.messages)}/{limit} est. tokens, {len(s.messages)} msgs]")


# ------------------------------------------------------------------ the loop
def run_chat(model=None, temperature=None, limit: int = DEFAULT_LIMIT, pin_first: bool = False,
             use_rag: bool = True, debug: bool = False, top_k: int = rag.TOP_K) -> int:
    s = Session()
    try:
        shown_model = model or llm.default_model()
    except llm.DeskError:
        shown_model = "(no model set)"
    retriever = None
    if use_rag:
        try:
            retriever = rag.Retriever()
        except llm.DeskError as e:
            print(f"[RAG is OFF: {e}]")
    print(f"Desk chat | model {shown_model} | history window ~{limit} tokens"
          f"{' | first exchange pinned' if pin_first else ''}"
          f" | RAG {'on, top-' + str(top_k) if retriever else 'off'}")
    print("Type /help for commands.\n")
    while True:
        try:
            line = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not line:
            continue
        if line.startswith("/"):
            cmd, _, arg = line.partition(" ")
            arg = arg.strip()
            if cmd in ("/quit", "/exit"):
                return 0
            elif cmd == "/help":
                print(HELP)
            elif cmd == "/debug":
                debug = not debug
                print(f"[debug {'on' if debug else 'off'}]")
            elif cmd == "/reset":
                s.reset()
                print("[conversation cleared]")
            elif cmd == "/list":
                names = sorted(p.stem for p in SESSIONS.glob("*.json")) if SESSIONS.exists() else []
                print("Saved sessions: " + (", ".join(names) if names else "(none)"))
            elif cmd == "/history":
                for i, m in enumerate(s.messages):
                    snippet = m["content"].replace("\n", " ")
                    print(f"  {i:>2} {m['role']:<9} {snippet[:70]}{'...' if len(snippet) > 70 else ''}")
                print(f"  {len(s.messages)} messages, ~{history_tokens(s.messages)} est. tokens, "
                      f"{s.dropped} dropped so far")
            elif cmd == "/paste":
                text = read_paste()
                if text:
                    run_turn(s, text, model, temperature, limit, pin_first, retriever, debug, top_k)
                else:
                    print("[nothing to send]")
            elif cmd == "/file":
                try:
                    text = read_files(arg)
                except llm.DeskError as e:
                    print(f"desk: error: {e}")
                    continue
                print(f"[sending {len(text):,} characters as one message]")
                run_turn(s, text, model, temperature, limit, pin_first, retriever, debug, top_k)
            elif cmd in ("/save", "/load"):
                if not _valid_name(arg):
                    print(f"Usage: {cmd} <name>   (letters, digits, - and _ only, up to 40 characters)")
                    continue
                try:
                    if cmd == "/save":
                        print(f"[saved to {save_session(arg, s, shown_model)}]")
                    else:
                        load_session(arg, s)
                        print(f"[loaded '{arg}': {len(s.messages)} messages. Continue the conversation.]")
                except llm.DeskError as e:
                    print(f"desk: error: {e}")
            else:
                print(f"Unknown command {cmd}. Type /help.")
            continue
        run_turn(s, line, model, temperature, limit, pin_first, retriever, debug, top_k)
