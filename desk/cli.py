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
    c5ing = sub.add_parser("c5-ingest", help="build the Challenge 5 structure-aware policy index")
    c5ing.add_argument("--policies", default="policies", help="policy Markdown folder")
    c5ev = sub.add_parser("c5-eval", help="score the 40-question Challenge 5 golden set")
    c5ev.add_argument("--mode", choices=["c4", "dense", "bm25", "hybrid"], default="hybrid")
    c5ev.add_argument("--rerank", action="store_true", help="rerank top 20 with optional cross-encoder")
    c5ask = sub.add_parser("c5-ask", help="answer a policy question using the Challenge 5 retriever")
    c5ask.add_argument("question", nargs="+")
    c5ask.add_argument("--mode", choices=["dense", "bm25", "hybrid"], default="hybrid")
    c5ask.add_argument("--rerank", action="store_true")
    c5ask.add_argument("--judge", action="store_true", help="run an LLM faithfulness check after answering")
    sub.add_parser("c5-chat", help="interactive C5 chat with standalone follow-up query rewriting")
    c5sr = sub.add_parser("c5-search", help="search the Challenge 5 index")
    c5sr.add_argument("query", nargs="+")
    c5sr.add_argument("--mode", choices=["dense", "bm25", "hybrid"], default="hybrid")
    c5sr.add_argument("--rerank", action="store_true")
    ev = sub.add_parser("eval-extract", help="print field-level accuracy against your hand labels")
    ev.add_argument("--results", default="results.jsonl")
    sk = sub.add_parser("check-skus", help="check extracted SKUs against catalog.csv and the email text")
    sk.add_argument("--results", default="results.jsonl")
    agent = sub.add_parser("agent", help="run the Challenge 6 tool-calling agent")
    agent.add_argument("question", nargs="+")
    agent.add_argument("--max-rounds", type=int, default=8, help="maximum model/tool round trips (default 8)")
    args = parser.parse_args(argv)

    if args.cmd == "c5-ingest":
        return _guarded(lambda: _c5_ingest(args.policies))
    if args.cmd == "c5-eval":
        return _guarded(lambda: _c5_eval(args.mode, args.rerank))
    if args.cmd == "c5-search":
        return _guarded(lambda: _c5_search(" ".join(args.query), args.mode, args.rerank))
    if args.cmd == "c5-ask":
        return _guarded(lambda: _c5_ask(" ".join(args.question), args.mode, args.rerank, args.judge))
    if args.cmd == "c5-chat":
        return _guarded(_c5_chat)
    if args.cmd == "agent":
        return _guarded(lambda: _agent(" ".join(args.question), args.max_rounds))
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


def _c5_ingest(policies: str) -> int:
    from pathlib import Path
    st = rag.build_index(policy_dir=Path(policies))
    print(f"C5 index: {st['index']}")
    print(f"{st['policy_documents']} policy documents (+ catalog if present) -> {st['chunks']} chunks")
    print(f"embedding space: {st['embed_id']}")
    return 0

def _c5_eval(mode: str, rerank: bool) -> int:
    result = rag.evaluate_c4_baseline() if mode == "c4" else rag.evaluate(mode=mode, rerank=rerank)
    print(f"Questions: {result['questions']}")
    print(f"Recall@5:  {result['recall_at_5']:.3f}")
    print(f"MRR:       {result['mrr']:.3f}")
    if mode == "c4": print("Note: C4 baseline is document-level because its fixed-size chunk IDs do not match C5 section labels.")
    return 0

def _c5_search(query: str, mode: str, rerank: bool) -> int:
    hits = rag.retrieve(query, top_k=5, mode=mode, use_reranker=rerank)
    hits = rag.prefer_latest_policy(hits, query)
    for rank, (chunk, score) in enumerate(hits, 1):
        print(f"{rank}. [{chunk.id}] effective={chunk.effective_date} score={score:.5f}")
        print("   " + " ".join(chunk.text.split())[:420])
    return 0


def _c5_ask(question: str, mode: str, rerank: bool, judge: bool=False) -> int:
    answer, hits = rag.answer(question, mode=mode, rerank=rerank)
    print(answer)
    print("\nRetrieved sources:")
    for hit in hits:
        print(f"- [{hit.id}] (effective {hit.effective_date})")
    if judge:
        print("\nLLM faithfulness judge:")
        print(rag.judge_faithfulness(question, answer, hits))
    print("\nSpot-check: verify each factual claim against the cited policy text.")
    return 0


def _agent(question: str, max_rounds: int) -> int:
    from . import tools
    if max_rounds < 1 or max_rounds > 20:
        raise llm.DeskError("--max-rounds must be between 1 and 20")
    print(tools.run_agent(question, max_rounds=max_rounds))
    print(f"\nTool-call log: {tools.LOG_PATH.relative_to(tools.ROOT)}")
    return 0


def _c5_chat() -> int:
    history = []
    print("Desk C5 chat. Type /quit to exit.")
    while True:
        try:
            question = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not question: continue
        if question.lower() in {"/quit", "/exit"}: break
        answer, hits = rag.answer(question, history=history)
        print(f"desk> {answer}")
        print("sources: " + ", ".join(f"[{h.id}]" for h in hits))
        history.extend([{"role":"user","content":question},{"role":"assistant","content":answer}])
    return 0
