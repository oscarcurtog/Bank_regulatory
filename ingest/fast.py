"""The FAST path in memory, for any question and with a trace of its stages.

FAST is the retrieval path selected in S5-S6: E5 encodes the question and an exact search ranks
every chunk of the layer. Until now it only ran inside the measurement harness
(scripts/s5_cost.py, system S1). This module gives it an entry point and computes nothing of its
own: the input contract, the encoder and the ranking rule are the ones the harness measured.

    fast.retrieve
    |-- encode   tokenize the question, check the 512-token limit, run E5
    `-- search   one dot product per chunk, then the ranking

It is FAST in memory, not a whole request: no API, no PostgreSQL and no generation. Loading the
model and the vectors happens once, before any question, and is not part of the trace.

A span never holds the question, nor the caller's id for it: an id is free text, and a caller
could pass the question as one. The spans hold what was searched (model, revision, layer), the
first TRACED_RESULTS results with their scores, and the question's length in tokens. The length is
added once prepare_inputs returns: it is there if the encoder fails afterwards, and missing if the
question is refused for being over the limit. The trace's own trace_id tells one request from
another.

Importing this module needs opentelemetry-api (requirements-dev.lock.txt); load_fast_path also
needs the "embed" extra and the derived data (data/chunks/, data/embeddings/).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np
from opentelemetry import trace

from ingest import benchmark as bm
from ingest import chunks as ch
from ingest import download as dl
from ingest import embeddings as em
from ingest import retrieval as rt
from ingest.tracing import stage

TRACED_RESULTS = 10


class QueryEncoder(Protocol):
    def encode(self, inputs: Sequence[em.ModelInput]) -> np.ndarray: ...


@dataclass(frozen=True)
class FastPath:
    """Everything FAST needs, already loaded. The default tracer follows the program's tracer
    provider; with none configured, its spans are no-ops."""

    config: em.EmbeddingConfig
    tokenizer: em.TokenizerLike
    encoder: QueryEncoder
    doc_ids: tuple[str, ...]
    doc_vectors: np.ndarray
    layer_sha256: str
    tracer: trace.Tracer = field(default_factory=lambda: trace.get_tracer(__name__))

    def retrieve(self, question: str, query_id: str = "adhoc") -> rt.Ranked:
        """Every chunk of the layer, best first; the caller takes as many as it needs.
        `query_id` stays out of the trace, but it is still the result's query_id, and the
        errors of the input contract quote it in their message: it must not be the question."""
        with stage(self.tracer, "fast.retrieve") as root:
            root.set_attributes(
                {
                    "fundamento.retrieval.path": "fast",
                    "fundamento.retrieval.backend": "memory",
                    "fundamento.embedding.model": self.config.model_id,
                    "fundamento.embedding.revision": self.config.revision,
                    "fundamento.layer.sha256": self.layer_sha256,
                }
            )
            with stage(self.tracer, "encode") as span:
                inputs = em.prepare_inputs(
                    [(query_id, question)], "query", self.tokenizer, self.config
                )
                span.set_attribute(
                    "fundamento.query.tokens", inputs[0].record.original_model_tokens
                )
                vector = self.encoder.encode(inputs)[0]
            with stage(self.tracer, "search") as span:
                span.set_attribute("fundamento.search.candidates", len(self.doc_ids))
                ranked = rt.rank_by_scores(query_id, self.doc_ids, self.doc_vectors @ vector)
            root.set_attributes(
                {
                    "fundamento.results.chunk_ids": ranked.chunk_ids[:TRACED_RESULTS],
                    "fundamento.results.scores": ranked.scores[:TRACED_RESULTS],
                }
            )
            return ranked


def load_fast_path(config_path: Path) -> FastPath:
    """FAST over the stored chunk layer. The stored vectors are refused unless their whole
    identity (model, tokenizer, runtime and layer) is the current one; none is computed here."""
    from ingest.encoder import Encoder

    config = em.load_config(config_path)
    loaded = em.load_tokenizer(config)
    manifest = dl.load_manifest()
    docs = [ch.load_chunks(act, manifest) for act in bm.ACTS]
    source = em.layer_source(docs)
    meta, vectors = em.load_embedding_set(
        em.embedding_dir(config, f"layer-{source.max_tokens}"),
        em.artifact_identity(config, loaded, em.runtime_identity(config), source),
    )
    if list(meta.item_ids) != [c.chunk_id for d in docs for c in d.chunks]:
        raise rt.RetrievalError("the stored vectors are not in the layer's order")
    return FastPath(
        config,
        loaded.tokenizer,
        Encoder(config),
        tuple(meta.item_ids),
        vectors,
        source.content_sha256,
    )
