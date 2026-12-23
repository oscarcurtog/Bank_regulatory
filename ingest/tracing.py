"""Local tracing: one span per stage, kept on this machine and without the user's words.

A trace is one request; a span is one stage of it, with its start, its end, its parent and
whether it failed. The code that does the work only needs `stage`, which uses OpenTelemetry's
API: without a tracer provider its spans are no-ops, so tracing is off unless a program turns it
on. `local_tracer_provider` is how a program turns it on here, with the SDK: each finished span
becomes one JSON line in a stream the caller gives. No network exporter is installed or
configured, so nothing here can send a span anywhere.

An error is recorded by its type only. OpenTelemetry would also copy the exception's message and
stack trace into the span, and a message can quote the question that caused it. The exception
itself is not touched: the caller still receives it whole.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import IO, TYPE_CHECKING

from opentelemetry.trace import Span, StatusCode, Tracer

if TYPE_CHECKING:
    from opentelemetry.sdk.trace import TracerProvider

SERVICE_NAME = "fundamento"


@contextmanager
def stage(tracer: Tracer, name: str) -> Iterator[Span]:
    """A span around a block, child of the span already open, if any. An exception marks the
    span as failed with `error.type` and goes on to the caller. UNSET means that no status was
    set explicitly, not that the stage succeeded: KeyboardInterrupt is not an Exception, so an
    interrupted stage also ends as UNSET, and the interruption goes on to the caller."""
    with tracer.start_as_current_span(
        name, record_exception=False, set_status_on_exception=False
    ) as span:
        try:
            yield span
        except Exception as error:
            kind = type(error)
            span.set_attribute("error.type", f"{kind.__module__}.{kind.__qualname__}")
            span.set_status(StatusCode.ERROR)
            raise


def local_tracer_provider(out: IO[str]) -> TracerProvider:
    """Every span, as one JSON object per line of `out`, written when the span ends: a child is
    therefore written before its parent. Nothing is sampled out: with one person asking one
    question at a time there is no volume to reduce."""
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import ConsoleSpanExporter, SimpleSpanProcessor
    from opentelemetry.sdk.trace.sampling import ALWAYS_ON

    provider = TracerProvider(
        sampler=ALWAYS_ON, resource=Resource.create({"service.name": SERVICE_NAME})
    )
    exporter = ConsoleSpanExporter(out=out, formatter=lambda span: span.to_json(indent=None) + "\n")
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return provider
