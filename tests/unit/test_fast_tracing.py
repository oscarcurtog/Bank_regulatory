"""The traced FAST path (ingest/fast.py, ingest/tracing.py), the `ask` command of
scripts/trace_fast.py and the two parts of its `check` that need no model, with a fake encoder, so
they also run in CI, which has no embedding model. scripts/trace_fast.py check runs on the real one
and stays a manual check."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExporter
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from ingest import embeddings as em
from ingest import fast
from ingest.tracing import local_tracer_provider

CONFIG = em.load_config(
    Path(__file__).parents[2] / "config" / "embeddings" / "multilingual-e5-large.json"
)
QUESTION = "which incidents must a bank report"
DOC_IDS = ("DORA:19.1", "DORA:17", "MiCA:8")
DOC_VECTORS = np.array([[0.6, 0.8], [1.0, 0.0], [0.0, 1.0]], dtype=np.float32)


class WordTokenizer:
    """One token per word, between a start and an end token."""

    def encode(self, sequence: str):
        words = sequence.split()
        return SimpleNamespace(
            ids=list(range(len(words) + 2)),
            special_tokens_mask=[1, *([0] * len(words)), 1],
            offsets=[(0, 0)] * (len(words) + 2),
        )


class FakeEncoder:
    def __init__(self, vector=(1.0, 0.0), error: Exception | None = None) -> None:
        self.vector, self.error = vector, error

    def encode(self, inputs):
        if self.error is not None:
            raise self.error
        return np.array([self.vector], dtype=np.float32)


def fast_path(encoder=None, tracer=None) -> fast.FastPath:
    path = fast.FastPath(
        CONFIG, WordTokenizer(), encoder or FakeEncoder(), DOC_IDS, DOC_VECTORS, "layer-hash"
    )
    return path if tracer is None else replace(path, tracer=tracer)


@pytest.fixture
def exporter():
    return InMemorySpanExporter()


@pytest.fixture
def tracer(exporter):
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return provider.get_tracer("test")


def test_one_trace_with_a_span_per_stage(exporter, tracer):
    fast_path(tracer=tracer).retrieve(QUESTION, "q1")
    encode, search, root = exporter.get_finished_spans()  # in the order they ended
    assert [encode.name, search.name, root.name] == ["encode", "search", "fast.retrieve"]
    assert root.parent is None
    assert {s.parent.span_id for s in (encode, search)} == {root.context.span_id}
    assert len({s.context.trace_id for s in (encode, search, root)}) == 1
    assert encode.end_time <= search.start_time
    assert all(s.status.is_unset for s in (encode, search, root))
    # "query:" + six words + the two special tokens
    assert encode.attributes["fundamento.query.tokens"] == 9
    assert search.attributes["fundamento.search.candidates"] == 3
    assert "fundamento.query.id" not in root.attributes  # not even a well-formed id
    assert root.attributes["fundamento.retrieval.backend"] == "memory"
    assert root.attributes["fundamento.results.chunk_ids"] == ("DORA:17", "DORA:19.1", "MiCA:8")


def test_tracing_changes_no_result_and_is_off_by_default(exporter, tracer):
    off, on = fast_path(), fast_path(tracer=tracer)
    with off.tracer.start_as_current_span("probe") as span:
        assert not span.is_recording()
    assert off.retrieve(QUESTION) == on.retrieve(QUESTION)
    assert len(exporter.get_finished_spans()) == 3


def test_a_question_over_the_limit_fails_in_encode_and_never_searches(exporter, tracer):
    with pytest.raises(em.TruncationRefusedError):
        fast_path(tracer=tracer).retrieve("word " * CONFIG.max_input_tokens)
    spans = exporter.get_finished_spans()
    assert [(s.name, s.status.status_code.name) for s in spans] == [
        ("encode", "ERROR"),
        ("fast.retrieve", "ERROR"),
    ]
    assert {s.attributes["error.type"] for s in spans} == {
        "ingest.embeddings.TruncationRefusedError"
    }


def test_a_failure_of_the_search_is_seen_in_the_search(exporter, tracer):
    with pytest.raises(ValueError):
        fast_path(FakeEncoder(vector=(1.0, 0.0, 0.0)), tracer).retrieve(QUESTION)
    assert [(s.name, s.status.status_code.name) for s in exporter.get_finished_spans()] == [
        ("encode", "UNSET"),
        ("search", "ERROR"),
        ("fast.retrieve", "ERROR"),
    ]


# Looking for the question in an export. The SDK exports with json.dumps, which writes "ï" as
# "\u00ef", so a plain search would miss a non-ASCII text: `holds` looks for both forms. MARKED is
# non-ASCII on purpose and carries a synthetic mark at each end, so that `leaks` also finds a
# fragment that keeps its beginning or its end. These searches find the cases built here, not every
# leak: a fragment from the middle, or the text changed (case, Unicode form, a summary), is missed.
FIRST_MARK, LAST_MARK = "MARKER-A1", "MARKER-7Q"
MARKED = f"{FIRST_MARK} Must a naïve fintech in São Paulo report a €5,000 incident? {LAST_MARK}"


def exported(spans) -> str:
    return "".join(s.to_json() for s in spans)


def holds(blob: str, text: str) -> bool:
    """Whether an export holds the text, as written or escaped as JSON escapes it."""
    return text in blob or json.dumps(text)[1:-1] in blob


def leaks(blob: str) -> bool:
    """Whether an export holds MARKED whole, or either of its marks on its own."""
    return any(holds(blob, text) for text in (MARKED, FIRST_MARK, LAST_MARK))


def test_the_question_is_in_no_span_even_when_the_error_quotes_it(exporter, tracer):
    fast_path(tracer=tracer).retrieve(QUESTION)
    broken = fast_path(FakeEncoder(error=RuntimeError(f"cannot encode: {QUESTION}")), tracer)
    with pytest.raises(RuntimeError, match=QUESTION):  # the caller still gets the whole error
        broken.retrieve(QUESTION)
    blob = exported(exporter.get_finished_spans())
    assert "RuntimeError" in blob
    assert not holds(blob, QUESTION)
    # what OpenTelemetry does by default, so that the line above is known to be able to fail
    exporter.clear()
    with pytest.raises(RuntimeError), tracer.start_as_current_span("default"):
        raise RuntimeError(f"cannot encode: {QUESTION}")
    assert holds(exported(exporter.get_finished_spans()), QUESTION)


def test_a_question_passed_as_its_own_id_stays_out_of_the_trace(exporter, tracer):
    ranked = fast_path(tracer=tracer).retrieve(MARKED, MARKED)
    spans = exporter.get_finished_spans()
    assert [s.name for s in spans] == ["encode", "search", "fast.retrieve"]
    assert not leaks(exported(spans))
    assert ranked.query_id == MARKED  # only the trace drops the id: the result still carries it
    # the controls: what is put into a span on purpose, the same searches find
    exporter.clear()
    with tracer.start_as_current_span("control") as span:
        span.set_attribute("planted", MARKED)
    blob = exported(exporter.get_finished_spans())
    assert holds(blob, MARKED)
    assert MARKED not in blob  # found only escaped: the control goes through the escaped search
    for fragment in (MARKED[:20], MARKED[-20:]):  # one keeps the first mark, the other the last
        exporter.clear()
        with tracer.start_as_current_span("control") as span:
            span.set_attribute("planted", fragment)
        blob = exported(exporter.get_finished_spans())
        assert leaks(blob)
        assert not holds(blob, MARKED)  # found by a mark only: the control goes through the marks


def test_an_id_quoted_by_the_error_stays_out_of_the_trace(exporter, tracer):
    too_long = MARKED + " word" * CONFIG.max_input_tokens
    with pytest.raises(em.TruncationRefusedError) as refused:
        fast_path(tracer=tracer).retrieve(too_long, MARKED)
    assert str(refused.value).startswith(MARKED)  # the error the caller gets still quotes the id
    spans = exporter.get_finished_spans()
    assert [(s.name, s.status.status_code.name) for s in spans] == [
        ("encode", "ERROR"),
        ("fast.retrieve", "ERROR"),
    ]
    assert not leaks(exported(spans))


def test_the_local_provider_writes_one_json_line_per_span(monkeypatch):
    monkeypatch.setenv("OTEL_TRACES_SAMPLER", "always_off")  # the environment cannot drop spans
    out = io.StringIO()
    fast_path(tracer=local_tracer_provider(out).get_tracer("test")).retrieve(QUESTION)
    spans = [json.loads(line) for line in out.getvalue().splitlines()]
    assert [s["name"] for s in spans] == ["encode", "search", "fast.retrieve"]
    assert spans[0]["parent_id"] == spans[2]["context"]["span_id"]
    assert spans[2]["resource"]["attributes"]["service.name"] == "fundamento"


def test_a_failing_exporter_does_not_break_the_retrieval():
    class Broken(SpanExporter):
        def export(self, spans):
            raise OSError("disk full")

    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(Broken()))
    traced = fast_path(tracer=provider.get_tracer("test"))
    assert traced.retrieve(QUESTION) == fast_path().retrieve(QUESTION)


# scripts/trace_fast.py: `ask` with the fake FAST in place of the real one, and the two parts of
# `check` that need no model. The rest of `check` needs E5 and the derived data, which CI has not.

SCRIPT = Path(__file__).parents[2] / "scripts" / "trace_fast.py"
SPAN_NAMES = ["encode", "search", "fast.retrieve"]


class RecordingTokenizer(WordTokenizer):
    """The fake tokenizer, keeping every string it is given: what the model would receive."""

    def __init__(self) -> None:
        self.seen: list[str] = []

    def encode(self, sequence: str):
        self.seen.append(sequence)
        return super().encode(sequence)


class Stdin(io.StringIO):
    def __init__(self, text: str, tty: bool = False) -> None:
        super().__init__(text)
        self.tty = tty

    def isatty(self) -> bool:
        return self.tty


@pytest.fixture
def script():
    spec = importlib.util.spec_from_file_location("trace_fast", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def cli(script, monkeypatch, capsys):
    tokenizer, loads = RecordingTokenizer(), []

    def load(config_path):
        loads.append(config_path)
        return replace(fast_path(), tokenizer=tokenizer)

    monkeypatch.setattr(fast, "load_fast_path", load)

    def run(argv, stdin=""):
        """The exit code, stdout and stderr of one command."""
        monkeypatch.setattr(sys, "stdin", stdin if isinstance(stdin, Stdin) else Stdin(stdin))
        try:
            code = script.main(argv)
        except SystemExit as stop:  # argparse refuses a command line this way
            code = stop.code
        out, err = capsys.readouterr()
        return code, out, err

    return SimpleNamespace(run=run, seen=tokenizer.seen, loads=loads)


def span_names(out: str) -> list[str]:
    """The name of each line of stdout, every one of which must be a JSON span."""
    return [json.loads(line)["name"] for line in out.splitlines()]


def test_ask_with_the_question_as_an_argument_still_works(cli):
    code, out, err = cli.run(["ask", QUESTION])
    assert code == 0
    assert span_names(out) == SPAN_NAMES
    assert [line.split()[2] for line in err.splitlines()] == ["DORA:17", "DORA:19.1", "MiCA:8"]
    assert cli.seen == [em.model_input(CONFIG, "query", QUESTION)]


def test_stdin_and_the_argument_carry_the_same_text_to_the_same_result(cli):
    by_argument = cli.run(["ask", MARKED])
    by_stdin = cli.run(["ask", "--stdin"], MARKED)  # the same text exactly: no line end added
    assert by_argument[0] == by_stdin[0] == 0
    assert cli.seen == [em.model_input(CONFIG, "query", MARKED)] * 2
    assert by_argument[2] == by_stdin[2]

    def attributes(out):
        return [json.loads(line)["attributes"] for line in out.splitlines()]

    assert attributes(by_argument[1]) == attributes(by_stdin[1])


def test_stdin_passes_several_lines_on_unchanged(cli):
    text = "Which incidents\nmust a bank report?\n\n"
    assert cli.run(["ask", "--stdin"], text)[0] == 0
    assert cli.seen == [em.model_input(CONFIG, "query", text)]


def test_from_a_pipe_no_terminal_is_needed_and_there_is_no_prompt(cli):
    code, out, err = cli.run(["ask", "--stdin"], Stdin(QUESTION, tty=False))
    assert code == 0
    assert span_names(out) == SPAN_NAMES
    assert "Ctrl-D" not in err


def test_at_a_terminal_the_prompt_goes_to_stderr_and_stdout_keeps_only_spans(cli):
    code, out, err = cli.run(["ask", "--stdin"], Stdin(QUESTION, tty=True))
    assert code == 0
    assert "Ctrl-D" in err.splitlines()[0]
    assert span_names(out) == SPAN_NAMES


@pytest.mark.parametrize(
    ("argv", "stdin"),
    [
        (["ask", ""], ""),
        (["ask", " \t\n "], ""),
        (["ask", "--stdin"], ""),
        (["ask", "--stdin"], "\n  \n"),
    ],
)
def test_an_empty_question_is_refused_before_the_model_loads(cli, argv, stdin):
    code, out, err = cli.run(argv, stdin)
    assert (code, out) == (2, "")
    assert "empty" in err
    assert cli.loads == []


@pytest.mark.parametrize("argv", [["ask"], ["ask", QUESTION, "--stdin"]])
def test_the_question_comes_one_way_or_the_command_is_refused(cli, argv):
    code, out, _ = cli.run(argv, QUESTION)
    assert (code, out) == (2, "")
    assert cli.loads == []


@pytest.mark.parametrize("argv", [["ask", MARKED], ["ask", "--stdin"]])
def test_the_question_reaches_neither_stdout_nor_stderr(cli, argv):
    code, out, err = cli.run(argv, MARKED)
    assert code == 0
    assert not leaks(out)
    assert not leaks(err)


def test_ask_refuses_a_question_over_the_limit_without_its_text(cli):
    """The script's side of a refusal: exit code 1, the `refused` line, the two failed spans. The
    fake tokenizer counts words, so this does not check how E5 counts tokens, nor the message of
    any other error."""
    code, out, err = cli.run(["ask", MARKED + " word" * CONFIG.max_input_tokens])
    assert code == 1
    assert err.startswith("refused: TruncationRefusedError: adhoc: ")
    assert err.rstrip("\n").endswith(
        f"over the limit of {CONFIG.max_input_tokens}, and a query is never truncated"
    )
    assert span_names(out) == ["encode", "fast.retrieve"]
    assert not leaks(err)
    assert not leaks(out)


def one_trace(encoder=None, question=QUESTION, raises=None, inside=None) -> list:
    """The spans of one retrieval in their own trace, in the order the exporter received them.
    `raises`: the error the retrieval must end with; `inside`: the name of a span to run it in."""
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracer = provider.get_tracer("test")
    path = fast_path(encoder, tracer)
    with contextlib.ExitStack() as stack:
        if inside is not None:
            stack.enter_context(tracer.start_as_current_span(inside))
        if raises is not None:
            stack.enter_context(pytest.raises(raises))
        path.retrieve(question)
    return list(exporter.get_finished_spans())


def test_check_accepts_the_trace_it_expects_and_refuses_broken_ones(script):
    """`well_formed` is the local contract of `check` for this trace: encode, then search, under
    fast.retrieve, in one trace and without errors, listed in the order this code ends them and
    the exporter receives them. That order is how these spans end here, not a rule of
    OpenTelemetry. Four of its six checks (the names, a root with no parent, children of that
    root, no error) are each the only one that refuses one of these traces. The other two (one
    trace id, times in order) never are: a child with the right parent in another trace, or a
    search that ends before its encode, cannot be made with the real code, so not tried."""
    good, other = one_trace(), one_trace()
    nested = one_trace(inside="fast.retrieve")  # encode, search, the real root, the outer one
    assert script.well_formed(good)
    broken = {
        "listed out of order": [good[1], good[0], good[2]],
        "no search (encode failed)": one_trace(
            question="word " * CONFIG.max_input_tokens, raises=em.TruncationRefusedError
        ),
        "the root under another span": one_trace(inside="outer")[:3],
        "encode from another trace": [other[0], good[1], good[2]],
        "children of another root in the same trace": [nested[0], nested[1], nested[3]],
        "a failed search": one_trace(FakeEncoder(vector=(1.0, 0.0, 0.0)), raises=ValueError),
    }
    for name, spans in broken.items():
        assert not script.well_formed(spans), name


def test_check_finds_a_planted_question_in_its_escaped_form(script, exporter, tracer):
    with tracer.start_as_current_span("control") as span:
        span.set_attribute("planted", MARKED)
    assert script.holds_text(exporter.get_finished_spans(), MARKED)  # exported as \u00ef...
    assert not script.holds_text(one_trace(question=MARKED), MARKED)
