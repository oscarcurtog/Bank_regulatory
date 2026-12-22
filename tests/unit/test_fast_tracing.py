"""The traced FAST path (ingest/fast.py, ingest/tracing.py) with a fake encoder, so it also runs
in CI, which has no embedding model. scripts/trace_fast.py check is the same on the real one."""

from __future__ import annotations

import io
import json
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


def test_the_question_is_in_no_span_even_when_the_error_quotes_it(exporter, tracer):
    fast_path(tracer=tracer).retrieve(QUESTION)
    broken = fast_path(FakeEncoder(error=RuntimeError(f"cannot encode: {QUESTION}")), tracer)
    with pytest.raises(RuntimeError, match=QUESTION):  # the caller still gets the whole error
        broken.retrieve(QUESTION)
    exported = "".join(s.to_json() for s in exporter.get_finished_spans())
    assert "RuntimeError" in exported
    assert QUESTION not in exported
    # what OpenTelemetry does by default, so that the line above is known to be able to fail
    exporter.clear()
    with pytest.raises(RuntimeError), tracer.start_as_current_span("default"):
        raise RuntimeError(f"cannot encode: {QUESTION}")
    assert QUESTION in exporter.get_finished_spans()[0].to_json()


# Non-ASCII on purpose: the SDK exports with json.dumps, which writes "ï" as "\u00ef", so a plain
# search for the text would miss it in the export.
MARKED = "Must a naïve fintech in São Paulo report a €5,000 incident? MARKER-7Q"


def exported(spans) -> str:
    return "".join(s.to_json() for s in spans)


def holds(blob: str, text: str) -> bool:
    """Whether an export holds the text, as written or escaped as JSON escapes it."""
    return text in blob or json.dumps(text)[1:-1] in blob


def test_a_question_passed_as_its_own_id_stays_out_of_the_trace(exporter, tracer):
    ranked = fast_path(tracer=tracer).retrieve(MARKED, MARKED)
    spans = exporter.get_finished_spans()
    assert [s.name for s in spans] == ["encode", "search", "fast.retrieve"]
    assert not holds(exported(spans), MARKED)
    assert ranked.query_id == MARKED  # only the trace drops the id: the result still carries it
    # the control: once put into a span on purpose, the same search finds it
    exporter.clear()
    with tracer.start_as_current_span("control") as span:
        span.set_attribute("planted", MARKED)
    blob = exported(exporter.get_finished_spans())
    assert holds(blob, MARKED)
    assert MARKED not in blob  # found only escaped: the control goes through the escaped search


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
    assert not holds(exported(spans), MARKED)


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
