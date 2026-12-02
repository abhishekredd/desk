import argparse
import sys
import time

from . import chat, evaluate, extract, llm, rag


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
                     help="(with --no-rag) fail the first N attempts with a fake 429 to test retry")
    ask.add_argument("--no-rag", action="store_true", help="skip retrieval: the plain Challenge 1 behaviour")
    ask.add_argument("--debug", action="store_true", help="print the retrieved chunks and similarity scores")
    ask.add_argument("--top-k", type=int, default=rag.TOP_K, help="chunks to retrieve (default 4)")
    chat_p = sub.add_parser("chat", help="interactive conversation (streamed, with saved sessions)")
    chat_p.add_argument("--model", help="override DESK_MODEL")
    chat_p.add_argument("--temperature", type=float)
    chat_p.add_argument("--limit", type=int, default=chat.DEFAULT_LIMIT,
                        help="history window in estimated tokens (try 400 to see it slide)")
    chat_p.add_argument("--pin-first", action="store_true", help="never drop the first exchange")
    chat_p.add_argument("--no-rag", action="store_true", help="chat without retrieval")
    chat_p.add_argument("--debug", action="store_true", help="print retrieved chunks each turn (/debug toggles)")
    chat_p.add_argument("--top-k", type=int, default=rag.TOP_K)
    sub.add_parser("embed-test", help="check that the embeddings provider works and is semantic")
    ing = sub.add_parser("ingest", help="chunk, embed and index policies/ (safe to re-run)")
    ing.add_argument("--rebuild", action="store_true", help="drop this embedding model's index and start over")
    srch = sub.add_parser("search", help="show the top chunks for a query (no LLM call)")
    srch.add_argument("query", nargs="+")
    srch.add_argument("--top-k", type=int, default=rag.TOP_K)
    ext = sub.add_parser("extract", help="extract structured OrderRequests from emails/ into results.jsonl")
    ext.add_argument("--file", help="extract just this one email and print the JSON")
    ext.add_argument("--model", help="override DESK_MODEL")
    ext.add_argument("--temperature", type=float)
    ext.add_argument("--limit", type=int, help="only the first N emails")
    ext.add_argument("--out", default="results.jsonl", help="output file (default results.jsonl)")
    lab = sub.add_parser("label-template", help="create labels/labels.json for you to fill in by hand")
    lab.add_argument("--force", action="store_true", help="overwrite existing labels (careful!)")
    ev = sub.add_parser("eval-extract", help="print field-level accuracy against your hand labels")
    ev.add_argument("--results", default="results.jsonl")
    sk = sub.add_parser("check-skus", help="check extracted SKUs against catalog.csv and the email text")
    sk.add_argument("--results", default="results.jsonl")
    args = parser.parse_args(argv)

    if args.cmd == "extract":
        if args.file:
            return extract.run_single(args.file, args.model, args.temperature)
        return extract.run_batch(args.model, args.temperature, args.limit, args.out)
    if args.cmd == "label-template":
        return evaluate.write_label_template(args.force)
    if args.cmd == "eval-extract":
        return evaluate.run_eval(args.results)
    if args.cmd == "check-skus":
        return evaluate.check_skus(args.results)

    if args.cmd == "chat":
        return chat.run_chat(model=args.model, temperature=args.temperature, limit=args.limit,
                             pin_first=args.pin_first, use_rag=not args.no_rag, debug=args.debug,
                             top_k=args.top_k)
    if args.cmd == "embed-test":
        return _guarded(_embed_test)
    if args.cmd == "ingest":
        return _guarded(lambda: _ingest(args.rebuild))
    if args.cmd == "search":
        return _guarded(lambda: _search(" ".join(args.query), args.top_k))
    if args.cmd == "ask" and not args.no_rag:
        return _guarded(lambda: _ask_rag(" ".join(args.question), args))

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


def _guarded(fn) -> int:
    try:
        return fn()
    except llm.DeskError as e:
        print(f"desk: error: {e}", file=sys.stderr)
        return 1


def _ingest(rebuild: bool) -> int:
    st = rag.ingest(rebuild=rebuild)
    print(f"index: {st['embed_id']}")
    print(f"{st['docs']} documents: {st['new']} new, {st['updated']} updated, {st['unchanged']} unchanged, "
          f"{st['removed']} removed")
    print(f"{st['chunks_embedded']} chunks embedded this run ({st['tokens']} embedding tokens); "
          f"{st['total_chunks']} chunks in the index")
    return 0


def _search(query: str, top_k: int) -> int:
    print(rag.format_hits(rag.Retriever().retrieve(query, top_k)))
    return 0


def _ask_rag(question: str, args) -> int:
    hits = rag.Retriever().retrieve(question, args.top_k)
    if args.debug:
        print(rag.format_hits(hits) + "\n")
    parts, usage, t0, first = [], None, time.perf_counter(), None
    for kind, val in llm.stream_chat([{"role": "user", "content": rag.augment(question, hits)}],
                                     model=args.model, temperature=args.temperature, system=rag.RAG_SYSTEM):
        if kind == "delta":
            first = first or time.perf_counter() - t0
            parts.append(val)
            print(val, end="", flush=True)
        else:
            usage = val
    print()
    answer = "".join(parts)
    cited, bad = rag.check_citations(answer, hits)
    if rag.is_not_in_docs(answer):
        print("\n[answer: not in the documents]")
    elif cited:
        print("\nSources: " + ", ".join(f"[{c}]" for c in cited))
    else:
        print("\n[warning: the answer has no citations]")
    if bad:
        print("[WARNING: cites chunks that were NOT retrieved: " + ", ".join(bad) + "]")
    tin, tout, truncated = usage or (0, 0, False)
    cost = llm.cost_usd(tin, tout)
    cost_s = f"${cost:.5f}" if cost is not None else "n/a (set DESK_PRICE_IN_PER_M / DESK_PRICE_OUT_PER_M)"
    print(f"\n--- tokens in: {tin} | out: {tout} | latency: {time.perf_counter() - t0:.2f}s | "
          f"first token: {first or 0:.1f}s | cost: {cost_s}")
    return 0


def _embed_test() -> int:
    from . import embed

    texts = ["What is the return policy for opened items?", "Refund rules for products that were unsealed",
             "Lithium grease for bearings"]
    vecs, tokens = embed.embed_documents(texts)

    def cos(a, b):
        dot = sum(x * y for x, y in zip(a, b))
        return dot / ((sum(x * x for x in a) ** 0.5) * (sum(y * y for y in b) ** 0.5))

    related, unrelated = cos(vecs[0], vecs[1]), cos(vecs[0], vecs[2])
    print(f"embedding index id : {embed.embed_id()}")
    print(f"dimensions         : {len(vecs[0])}  (embedding tokens used: {tokens})")
    print(f"similarity, same meaning, different words : {related:.3f}")
    print(f"similarity, unrelated topics              : {unrelated:.3f}")
    print("OK: looks semantic." if related > unrelated + 0.05 else
          "WARNING: related and unrelated texts score alike. This embedder is not semantic (hash?).")
    return 0
