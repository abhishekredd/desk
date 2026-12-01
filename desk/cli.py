import argparse
import sys

from . import chat, llm


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):  # Windows consoles default to a narrow encoding
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(prog="desk", description="Desk: Meridian customer-ops assistant")
    sub = parser.add_subparsers(dest="cmd", required=True)
    ask = sub.add_parser("ask", help="ask a single question")
    ask.add_argument("question", nargs="+")
    ask.add_argument("--model", help="override DESK_MODEL")
    ask.add_argument("--temperature", type=float, help="sampling temperature (some models reject it)")
    ask.add_argument("--simulate-failures", type=int, default=0, metavar="N",
                     help="fail the first N attempts with a fake 429 (to test retry; N=3 fails completely)")
    chat_p = sub.add_parser("chat", help="interactive conversation (streamed, with saved sessions)")
    chat_p.add_argument("--model", help="override DESK_MODEL")
    chat_p.add_argument("--temperature", type=float)
    chat_p.add_argument("--limit", type=int, default=chat.DEFAULT_LIMIT,
                        help="history window in estimated tokens (try 400 to see it slide)")
    chat_p.add_argument("--pin-first", action="store_true", help="never drop the first exchange")
    args = parser.parse_args(argv)

    if args.cmd == "chat":
        return chat.run_chat(model=args.model, temperature=args.temperature,
                             limit=args.limit, pin_first=args.pin_first)

    try:
        res = llm.ask(" ".join(args.question), model=args.model, temperature=args.temperature,
                      simulate_failures=args.simulate_failures)
    except llm.DeskError as e:
        print(f"desk: error: {e}", file=sys.stderr)
        return 1

    print(res.text)
    if res.truncated:
        print("\n[warning: output was cut off at the token limit]")
    cost = llm.cost_usd(res.input_tokens, res.output_tokens)
    cost_s = f"${cost:.5f}" if cost is not None else "n/a (set DESK_PRICE_IN_PER_M / DESK_PRICE_OUT_PER_M)"
    print(f"\n--- tokens in: {res.input_tokens} | out: {res.output_tokens} | "
          f"latency: {res.latency_s:.2f}s | attempts: {res.attempts} | cost: {cost_s} | model: {res.model}")
    return 0
