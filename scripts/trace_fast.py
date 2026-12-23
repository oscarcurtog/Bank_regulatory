"""Run the FAST path in memory and look at its trace. Everything stays on this machine.

    PYTHONPATH=. .venv/bin/python scripts/trace_fast.py ask "Which incidents must be reported?"
    PYTHONPATH=. .venv/bin/python scripts/trace_fast.py ask --stdin < question.txt
    PYTHONPATH=. .venv/bin/python scripts/trace_fast.py check

ask     one question. The spans go to stdout, one JSON object per line, and the results to
        stderr, so that `ask "..." > spans.jsonl` keeps only the trace. The question is not in it.
        A question that is empty or only whitespace is refused with exit code 2, before the model
        loads.
        --stdin reads the question from the standard input instead of the command line, so it is
        not among the process's arguments. Any way of writing the question inside the command line
        can still leave it in the shell's history, depending on how the shell is configured:
        `echo "..." | ask --stdin` is one example. A file, or typing it after the program starts,
        keeps it out of the command line. The whole input is the question, several lines included,
        unchanged. At a terminal a prompt goes to stderr and the input ends with
        Ctrl-D; from a pipe or a file no terminal is needed and there is no prompt.
check   the proof that tracing changes nothing, over the 90 DEV queries (their text only: no
        label is read). Writes no file. Exits with 1 if any check fails.

It needs the "embed" extra and the derived data (data/chunks/, data/embeddings/ and, for check,
data/runs/). What is missing stops it with the reason; nothing is replaced or skipped.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import TextIO

from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from ingest import benchmark as bm
from ingest import embeddings as em
from ingest import fast
from ingest import retrieval as rt
from ingest.tracing import local_tracer_provider

E5 = Path("config/embeddings/multilingual-e5-large.json")
TOP = 10
STAGES = ["encode", "search", "fast.retrieve"]  # in the order they end
USAGE_ERROR = 2  # the exit code argparse gives a wrong command line


def read_question(stdin: TextIO) -> str:
    """The whole input, unchanged: several lines stay several lines. A prompt only at a terminal,
    and on stderr, so that stdout keeps nothing but spans."""
    if stdin.isatty():
        print("Question (end it with Ctrl-D on a new line):", file=sys.stderr, flush=True)
    return stdin.read()


def ask(question: str) -> int:
    if not question.strip():  # only to tell an empty question: the text goes on unchanged
        print("refused: the question is empty or only whitespace", file=sys.stderr)
        return USAGE_ERROR
    provider = local_tracer_provider(sys.stdout)
    path = fast.load_fast_path(E5)
    try:
        ranked = replace(path, tracer=provider.get_tracer("ingest.fast")).retrieve(question)
    except em.EmbeddingError as error:
        print(f"refused: {type(error).__name__}: {error}", file=sys.stderr)
        return 1
    for rank, (chunk, score) in enumerate(
        zip(ranked.chunk_ids[:TOP], ranked.scores[:TOP], strict=True), start=1
    ):
        print(f"{rank:2}  {score:.4f}  {chunk}", file=sys.stderr)
    return 0


def well_formed(spans: Sequence[ReadableSpan]) -> bool:
    """One trace: encode and search under fast.retrieve, one after the other, without errors."""
    if [s.name for s in spans] != STAGES:
        return False
    encode, search, root = spans
    if root.context is None or root.parent is not None:
        return False
    for child in (encode, search):
        if child.parent is None or child.parent.span_id != root.context.span_id:
            return False
        if child.context is None or child.context.trace_id != root.context.trace_id:
            return False
    times = [root.start_time, encode.start_time, encode.end_time]
    times += [search.start_time, search.end_time, root.end_time]
    known = [t for t in times if t is not None]
    return len(known) == 6 and known == sorted(known) and all(s.status.is_unset for s in spans)


def holds_text(spans: Sequence[ReadableSpan], text: str) -> bool:
    """Whether the exported form of the spans holds the text, escaped as JSON escapes it."""
    return any(json.dumps(text)[1:-1] in s.to_json() for s in spans)


def check() -> int:
    manifest = json.loads((bm.DEV_DIR / "manifest.json").read_text(encoding="utf-8"))
    rows = (bm.DEV_DIR / "queries.jsonl").read_text(encoding="utf-8").splitlines()
    queries = {q["query_id"]: q["text"] for q in map(json.loads, rows)}
    runs, _ = rt.load_system_run("multilingual-e5-large", 500, manifest["benchmark_version"])
    stored = {r.query_id: r.chunk_ids[:TOP] for r in runs}

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    plain = fast.load_fast_path(E5)
    traced = replace(plain, tracer=provider.get_tracer("ingest.fast"))

    repeated = same = top = formed = leaked = 0
    for query_id, text in queries.items():
        first, second = plain.retrieve(text, query_id), plain.retrieve(text, query_id)
        exporter.clear()
        result = traced.retrieve(text, query_id)
        spans = exporter.get_finished_spans()
        repeated += first == second
        same += result == first  # ids and scores of every chunk, bit for bit
        top += result.chunk_ids[:TOP] == stored[query_id]
        formed += well_formed(spans)
        leaked += holds_text(spans, text)

    # The controls: each comparison above must be able to fail.
    ids = result.chunk_ids
    swapped = replace(result, chunk_ids=(ids[1], ids[0], *ids[2:]))
    exporter.clear()
    with provider.get_tracer("control").start_as_current_span("control") as span:
        span.set_attribute("planted", text)
    planted = holds_text(exporter.get_finished_spans(), text)

    # A question over E5's limit: refused before the model runs, and visible as an error.
    exporter.clear()
    refused = False
    try:
        traced.retrieve("obligation " * plain.config.max_input_tokens, "too-long")
    except em.TruncationRefusedError:
        refused = True
    failed = [(s.name, s.status.status_code.name) for s in exporter.get_finished_spans()]

    n = len(queries)
    results = [
        ("control: two runs without tracing are identical", repeated == n, f"{repeated}/{n}"),
        ("traced = untraced, every chunk and score", same == n, f"{same}/{n}"),
        ("top 10 = the stored E5 run, in order", top == n, f"{top}/{n}"),
        ("three spans, nested and in order, no error", formed == n, f"{formed}/{n}"),
        ("the question is in no span", leaked == 0, f"{leaked} found"),
        ("control: a swap of two results is noticed", swapped != result, ""),
        ("control: a planted question is noticed", planted, ""),
        (
            "a question over the limit: encode and the root fail, search never starts",
            refused and failed == [("encode", "ERROR"), ("fast.retrieve", "ERROR")],
            str(failed),
        ),
    ]
    for name, ok, detail in results:
        print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}".rstrip())
    return 0 if all(ok for _, ok, _ in results) else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    source = commands.add_parser(
        "ask", help="one question, with its trace"
    ).add_mutually_exclusive_group(required=True)
    source.add_argument("question", nargs="?", help="the question, on the command line")
    source.add_argument(
        "--stdin",
        action="store_true",
        help="read the question from the standard input, so it is not among the process's "
        "arguments; writing it anywhere in the command line, for example with echo, can still "
        "leave it in the shell history, depending on the shell's configuration",
    )
    commands.add_parser("check", help="tracing changes no result")
    args = parser.parse_args(argv)
    if args.command == "check":
        return check()
    return ask(read_question(sys.stdin) if args.stdin else args.question)


if __name__ == "__main__":
    sys.exit(main())
