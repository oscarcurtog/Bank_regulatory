# Fundamento

Engineering foundation for a reproducible RAG system over EU financial regulation.

The goal is a system that answers which regulatory obligations apply to a case and cites the exact
article, verifying every citation before showing it. That system does not exist yet. This
repository contains its foundation: reproducible ingestion of the source texts, a parser for their
legal structure, validated data contracts, measurement tooling, tests, Docker images and CI.

## Status

- **Goal:** a RAG system that answers with verifiable citations to the exact article.
- **Implemented today:** ingestion and source handling, legal hierarchy parsing, structural
  chunking, a retrieval benchmark (contracts, validation, node-to-chunk projection, metrics and
  a DEV set of 30 judged questions), retrieval baselines measured on DEV (three dense embedding
  models with exact search, BM25, and a one-hop cross-reference expansion) under a protocol fixed
  before the results, Pydantic data contracts, stale-layer detection, measurement tooling, tests,
  Docker and CI.
- **Evaluated, not production:** an answer-generation harness with a deterministic citation
  verifier, run once on DEV under a pre-registered protocol (S7-S8, see below). It is an
  exploratory evaluation, not a pipeline anyone should rely on.
- **Not implemented yet:** an answer pipeline fit for use, API and deployment. Retrieval is
  selected and a small local generator was evaluated, but nothing in this repository answers
  questions for users.

### Roadmap

- **Foundations:** implemented
- **Chunking:** implemented (structural, v1)
- **Retrieval benchmark:** implemented; DEV holds 30 judged questions, reviewed and sealed under
  protocol v1.4
- **Indexing and retrieval:** five retrieval iterations on DEV are done (three dense models,
  BM25, cross-reference expansion, dependency retrieval, graph propagation, cross-encoder
  rerankers, a local language model as set selector, closed-catalog query reformulation, question
  decomposition with a zero-shot and a fine-tuned reranker). The best measured, question
  decomposition with a zero-shot reranker, reaches Recall@10 0.824 against
  `multilingual-e5-large`'s 0.763; no configuration reaches the useful target, and none has been
  checked on new needs. The dense baseline also runs as an exact search in PostgreSQL with
  pgvector (T3), with the same top 10 for every evaluated query and the same metrics
- **External validation:** the frozen retrieval, run once on a task it took no part in (T4:
  JuriFindIT's anti-money-laundering questions over Italian statute articles). E5 and an Italian
  BM25 come out level there, and E could not complete: its frozen reranker ran out of memory on
  long articles
- **Internal TEST set (S3-S4), TEST v2, closed on 2026-11-01:** a prospective protocol (D-067,
  `config/holdout/test-v2-protocol.md`): 200 evaluable needs from DEV's task profiles, each
  anchored in a legal unit sampled by article, generated in parallel and deduplicated once,
  globally; qrels from a judged pool of five frozen retrievers, E and E5 among them, with the
  decisive set judged twice blind; incompleteness measured on 15 needs, never fatal. It was built
  and evaluated once: E improves over E5 on both co-primary metrics (see [TEST v2 result and
  closure](#test-v2-result-and-closure)). That is a retrieval result on one private,
  model-judged sample, not a measure of answer quality. The earlier protocol (TEST
  v1, seven constructions) is kept as history: the seventh, its first confirmatory attempt,
  stopped under the frozen minimum feasibility rule before any retrieval
- **Retrieval architecture selection (S5-S6), closed on 2026-11-02:** a pre-registered selection
  on DEV between the dense baseline, hybrid fusion, a reranker at two depths and the
  decomposition-based systems. **FAST PATH: E5. QUALITY PATH: E.** E5 is selected on measured cost,
  latency and simplicity because no alternative met the pre-registered bar to displace it, not
  because it was shown to be better; E's advantage over E5 rests on TEST v2. Incomplete relevance
  judgments left several comparisons formally unresolved. See [Retrieval architecture selection
  (S5-S6)](#retrieval-architecture-selection-s5-s6)
- **Generation, grounding, abstention and citations (S7-S8), closed on 2026-11-02:** a
  pre-registered exploratory evaluation on DEV of a local 4-bit `Qwen3-4B-Instruct-2507` that
  answers in a strict format, with every claim carrying a chunk id and a literal quote that a
  deterministic check verifies. **Automatic routing from the FAST to the QUALITY retrieval path is
  not justified by this evidence**, the deterministic check proves provenance and integrity of the
  citations but not that they support the claim, and a larger model did not improve the result
  under the same contract. See [Generation, grounding and abstention
  (S7-S8)](#generation-grounding-and-abstention-s7-s8)
- **Observability:** started with the FAST path in memory, as a local trace with one span per stage
  (see [Tracing the FAST path](#tracing-the-fast-path)). Metrics, logs and the trace of a whole
  request come with the API
- **API and deployment:** later

## What is implemented

The corpus covers three acts, 331 articles in total, downloaded on 2026-09-05:

| Act | Source document (CELEX) | Articles |
|---|---|---|
| DORA, Regulation (EU) 2022/2554 | text published in the Official Journal (`32022R2554`) | 64 |
| MiCA, Regulation (EU) 2023/1114 | consolidated version (`02023R1114-20240109`) | 150 |
| PSD2, Directive (EU) 2015/2366 | consolidated version (`02015L2366-20151223`) | 117 |

- **Ingestion** (`ingest/download.py`): downloads each act from CELLAR, the Publications Office
  repository behind EUR-Lex. A response only counts if it has status 200 and a realistic size, and
  each document is recorded in `data/manifest.json` with its URL, SHA-256, size and download date.
- **Legal hierarchy parsing** (`ingest/hierarchy.py`): turns EUR-Lex XHTML into articles and
  citable nodes (article, paragraph, subparagraph, point) with materialized paths such as `45.1.a`
  or `9.1.sub_5.a`. The first subparagraph of a paragraph stays implicit, so the usual paths keep
  their form; from the second on, a subparagraph is a node of its own (`sub_<k>`, or `unp_<k>`
  for the unnumbered paragraphs of an article). Every node keeps its own text, every article its
  full text, and a path identifies exactly one node of its article. It handles the two markup
  families EUR-Lex uses for original and consolidated texts.
- **Structural chunking** (`ingest/chunks.py`, `scripts/run_t2.py`): each article is cut into the
  largest legal unit that fits in a token budget, measured with `cl100k_base` on the exact text
  that will be embedded: the article heading, the text of the ancestors that govern the unit, and
  the unit itself. The budget is a run parameter (500 by default). A paragraph that does not fit
  keeps its own text in a chunk of its own, and every source text belongs to exactly one chunk.
  Chunk IDs are structural, such as `MiCA:3.1.5` or `MiCA:3.1:own`.
- **Retrieval benchmark** (`ingest/benchmark.py`, `ingest/evaluation.py`, `ingest/ir_metrics.py`,
  `scripts/benchmark.py`): information needs, their queries in English and Spanish, and relevance
  judgments graded 0-3 on legal nodes (`MiCA:50.2`), never on chunks, so the same judgments
  evaluate any chunking. See [Retrieval benchmark](#retrieval-benchmark).
- **Retrieval** (`ingest/embeddings.py`, `ingest/encoder.py`, `ingest/lexical.py`,
  `ingest/references.py`, `ingest/retrieval.py`, `ingest/run_report.py`): dense retrieval with
  exact search under a per-model contract, BM25, explicit cross-reference expansion, rank fusion,
  and one report that measures every retriever the same way. See
  [Retrieval iteration](#retrieval-iteration).
- **Vector index** (`ingest/vector_index.py`, `scripts/pgvector_baseline.py`, `compose.yaml`):
  the chunk layer, its provenance and the E5 vectors in PostgreSQL with pgvector, searched
  exactly, with the integrity rules enforced by the database. See [Vector index](#vector-index-t3).
- **External validation** (`ingest/external.py`, `scripts/external_t4.py`,
  `config/external/jurifindit-aml.md`): an adapter that keeps the corpus, the questions and the
  relevance judgments in separate files, and a protocol fixed before any download: one run per
  system, and the rankings frozen by hash before any judgment is read. See
  [External validation](#external-validation-t4).
- **Internal TEST set** (`ingest/holdout_v2*.py`, `scripts/holdout_v2.py`, `config/holdout/`):
  the machinery that built and evaluated TEST v2, a private set of information needs written
  independently of the development loop, its evaluation, and the contract that fixes both
  before the first topic. TEST v1's machinery (`ingest/holdout*.py`, `scripts/holdout.py`) is
  kept to reproduce runs 1 to 7. See [Internal TEST set](#internal-test-set-s3).
- **Retrieval selection** (`ingest/cost_protocol.py`, `scripts/s5_cost.py`,
  `scripts/s5_mlx_worker.py`, `ingest/selection_rules.py`, `ingest/selection_read.py`,
  `scripts/s5_selection.py`): the operational-cost harness (latency, memory, cold start and
  reproducibility, no label read) and the rules and single read of the S5-S6 selection, with a
  deterministic coverage sensitivity envelope. Their protocols are private documents pinned by
  hash in `config/retrieval/s5-s6-preregistration-*.json`. See [Retrieval architecture selection
  (S5-S6)](#retrieval-architecture-selection-s5-s6).
- **Traced FAST path** (`ingest/fast.py`, `ingest/tracing.py`, `scripts/trace_fast.py`): an entry
  point to FAST in memory for any question, with a local OpenTelemetry trace that never holds the
  question. See [Tracing the FAST path](#tracing-the-fast-path).
- **Data contracts** (Pydantic): the manifest, the processed layer (`data/processed/{act}.json`),
  the chunk layer (`data/chunks/{act}.json`) and the benchmark files are validated when they are
  written and when they are read. Loading aborts instead of returning partly checked data.
- **Stale-layer detection** (`ingest/processed.py`): the processed layer is rejected if another
  parser version wrote it, or if its source snapshot no longer matches the manifest.
- **Measurement tooling** (`scripts/`): node-level and article-level text and token profiles of the
  corpus.
- **Tests and static checks:** 1991 tests (unit, integration, and regression tests for real defects
  found during development), Ruff and mypy.
- **Docker:** a multi-stage build with a non-root runtime image and a separate image for the tests.
- **CI:** GitHub Actions runs the checks and validates the runtime image on every push and pull
  request.

## Repository layout

```
ingest/              library: download, parser, processed and chunk layers, benchmark, retrieval
config/embeddings/   the contract of each embedding model, and the model comparison policy
config/retrieval/    the retrieval iterations' protocols, the contracts of BM25, fusion, rerankers and the S5-S6 pins
config/external/     the protocol of the external validation (T4)
config/holdout/      TEST v2's protocol, contract and S4 plan; TEST v1's, historical (S3)
scripts/             pipeline and measurement entry points
tests/unit/          isolated tests, no files involved
tests/integration/   tests on real EUR-Lex excerpts (tests/fixtures/, see PROVENANCE.md)
ci/                  runtime image contract, run by CI
compose.yaml         the local PostgreSQL with pgvector of the vector index (T3)
data/                manifest, measurement reports and the benchmark (the corpus is not versioned)
```

## Running the checks

Requirements: [uv](https://docs.astral.sh/uv/) and, for the images, Docker. The commands are for a
macOS or Linux shell.

```bash
git clone https://github.com/oscarcurtog/Bank_regulatory.git
cd Bank_regulatory
uv venv --python 3.12.14
uv pip install --require-hashes --no-deps -r requirements-dev.lock.txt
```

`requirements-dev.lock.txt` pins every package, with hashes, to the versions CI installs. The
dense retrieval baseline also needs the optional `embed` extra (torch and transformers), which
CI and the images do not install:

```bash
uv pip install --require-hashes --no-deps -r requirements-embed.lock.txt
```

```bash
.venv/bin/python -m pytest -rs
.venv/bin/python -m ruff check .
.venv/bin/python -m ruff format --check .
.venv/bin/python -m mypy ingest scripts tests
```

Without the corpus, pytest skips the 308 tests marked `corpus`: they need `data/raw/`, which is
not in the repository (see [Data and reproducibility](#data-and-reproducibility)). The 31 tests
marked `embedding_model` need the `embed` extra and the weights of the three embedding models and
the two rerankers (1.2 to 2.3 GB each, downloaded once into `.cache/huggingface`); two of them also
need the 4-bit MLX build of Qwen3-4B-Instruct-2507 in its own environment, `.cache/mlx-venv`, on
Apple silicon (see [config/retrieval/necessity-selection.md](config/retrieval/necessity-selection.md)).
Without them they fail, unless the environment declares `FUNDAMENTO_EMBEDDING_MODEL=unsupported`, as
CI does. The 16 tests marked `postgres` need the PostgreSQL of `compose.yaml`, reached through the
libpq variables (see [Vector index](#vector-index-t3)); without it they fail, unless the
environment declares `FUNDAMENTO_POSTGRES=unsupported`, as the test image does. CI runs them
against a service container of the same pinned image. The one test marked
`requires_private_holdout_environment` checks the real private TEST area and is skipped where it
does not exist; every other test of the internal TEST set makes a synthetic one. One contract
test needs the history back to E's DEV result and is skipped in a shallow clone such as CI's,
and the host identity test runs on macOS only. In CI (no corpus, no model, PostgreSQL up)
pytest reports `1648 passed, 343 skipped`.

## Docker

```bash
docker build --target runtime -t fundamento .
docker run --rm -i fundamento python - < ci/check_runtime_image.py
```

The runtime image runs as a non-root user (UID 10001). Inside `/app` it can only write to `data/`
and `.cache/tiktoken`, and it contains no test tooling. The second command checks those properties
inside the image, as CI does. The project always passes `--target` explicitly: without it, Docker
builds whichever stage comes last in the Dockerfile.

The tests have their own image, which needs `data/` mounted because the manifest tests read
`data/manifest.json`:

```bash
docker build --target dev -t fundamento:dev .
docker run --rm -v "$PWD/data:/app/data" fundamento:dev
# the same, reusing the host's tokenizer file instead of downloading it (see Tokenizer file)
docker run --rm -v "$PWD/data:/app/data" -v "$PWD/.cache/tiktoken:/app/.cache/tiktoken" fundamento:dev
```

The test image does not install the benchmark evaluator (`ir_measures`): its backend,
`pytrec-eval-terrier`, publishes no Linux ARM64 wheel. The image declares
`FUNDAMENTO_EVALUATOR=unsupported`, which is the only thing that skips the 21 tests marked
`evaluator`, and pytest prints the reason. Those tests run in the project venv and in CI. In the
same way, neither image installs torch or the embedding model, and the test image declares
`FUNDAMENTO_EMBEDDING_MODEL=unsupported` for the 31 tests marked `embedding_model`, and
`FUNDAMENTO_POSTGRES=unsupported` for the 16 tests marked `postgres`: no image starts a database.

## Continuous integration

`.github/workflows/ci.yml` runs two independent jobs on every push and pull request:

- `quality`: installs `requirements-dev.lock.txt` with hash checking, then runs Ruff,
  `ruff format --check`, mypy and pytest. Before pytest it restores `.cache/tiktoken` from the
  GitHub Actions cache, keyed by runner OS, tiktoken version and encoding, and loads the
  tokenizer, so only a run with a cold cache downloads it. A service container runs the same
  pinned pgvector image as `compose.yaml`, so the `postgres` tests check the index's schema and
  integrity rules on every push.
- `runtime-image`: builds the runtime image and runs `ci/check_runtime_image.py` inside it.

The runner does not have the corpus, so the 209 `corpus` tests are skipped there. A green run does
not validate the full 331-article corpus. The `evaluator` tests do run there: CI checks the
benchmark machinery on synthetic data, while evaluation against the real corpus runs locally.

Reading a job log needs a signed-in GitHub account, so the test run also prints its summary as
workflow commands: the counts, each skip reason and the versions of the evaluator backend appear
as annotations on the check run, which the public API serves to anyone.

## Data and reproducibility

| Path | Versioned | What it is |
|---|---|---|
| `data/manifest.json` | yes | the exact source documents: URL, SHA-256, size and download date |
| `data/t1_report.json`, `data/t2_node_profile.json`, `data/t2_token_profile.json`, `data/t2_chunk_profile.json` | yes | measurement reports, kept as evidence |
| `data/raw/` | no | the downloaded EUR-Lex documents |
| `data/processed/` | no | the processed layer, derived from `data/raw/` |
| `data/t2_nodes.json` | no | per-node measurement output, derived from `data/raw/` |
| `data/chunks/` | no | the chunk layer, derived from `data/processed/` |
| `.cache/tiktoken/` | no | the tokenizer file, downloaded the first time (see [Tokenizer file](#tokenizer-file)) |
| `data/benchmark/` | yes | the retrieval benchmark: DEV, fixtures, protocol, templates, PSD2 exclusions |
| `data/benchmark/test/` | no | the internal TEST set (S3), private, with a local history of its own; only its commitment is published |
| `data/reference/` | no | later versions of an act, downloaded only to derive the PSD2 exclusions |
| `data/external/` | no | the external benchmark of T4 (third-party data, CC BY-NC-SA 4.0) and everything derived from it |

Without the corpus you can run the test suite (in CI, 1648 tests pass and 343 are skipped with
`FUNDAMENTO_EMBEDDING_MODEL=unsupported` and PostgreSQL up), the linters and
type checks, and both Docker images. The vector index is derived data too: it lives in a Docker
volume and is rebuilt from `data/chunks/` and `data/embeddings/`.

With the source documents listed in `data/manifest.json` placed in `data/raw/`, the derived files
can be rebuilt from the repository root:

```bash
PYTHONPATH=. .venv/bin/python scripts/run_t1.py          # data/processed/, data/t1_report.json
PYTHONPATH=. .venv/bin/python scripts/measure_nodes.py   # data/t2_nodes.json, data/t2_node_profile.json
PYTHONPATH=. .venv/bin/python scripts/profile_tokens.py  # data/t2_token_profile.json
PYTHONPATH=. .venv/bin/python scripts/run_t2.py          # data/chunks/, data/t2_chunk_profile.json
```

With documents that match the SHA-256 values in the manifest, the four versioned reports come out
identical byte for byte. The last three scripts need the tokenizer file (see
[Tokenizer file](#tokenizer-file)), and `profile_tokens.py` also downloads `bert-base-uncased` from
the Hugging Face Hub. The runtime image runs the first step by default:

```bash
docker run --rm -v "$PWD/data:/app/data" fundamento
```

There is no command to download the corpus yet. `ingest.download.fetch_all()` exists as a library
function, but a fresh download is not checked against the SHA-256 values recorded in the manifest.

### Tokenizer file

`run_t2.py`, `measure_nodes.py`, `profile_tokens.py` and the chunker tests (also without the
corpus) count tokens with tiktoken's `cl100k_base`. Its file (1.7 MB) does not ship with the
tiktoken package: it is downloaded the first time and kept in `.cache/tiktoken` under the working
directory, or in `TIKTOKEN_CACHE_DIR` if that is set, as it is in the images
(`/app/.cache/tiktoken`). tiktoken checks the file against a SHA-256 pinned in its own source,
both when it downloads it and whenever it reads it from the cache. Once the file is there, nothing
needs the network. Without the file and without network they stop with an explicit error: they
never count with another tokenizer or with an estimate.

### Retrieval benchmark

A benchmark directory holds `needs.jsonl` (what a user wants to know, the unit of the DEV/TEST
split), `queries.jsonl` (how it is asked: English, and natural Spanish), `qrels.jsonl` (which
legal nodes answer it, graded 0-3, each with a rationale and the SHA-256 of the judged text) and a
`manifest.json` that seals them against the parser, the corpus snapshot and the files. The
evaluation datasets under `data/benchmark/` contain Spanish queries on purpose, because
retrieval from Spanish questions over the English corpus is one of the things measured; code
and documentation stay in English.

```bash
PYTHONPATH=. .venv/bin/python scripts/benchmark.py validate data/benchmark/dev
PYTHONPATH=. .venv/bin/python scripts/benchmark.py seal data/benchmark/dev --role dev --version 0.2.0
PYTHONPATH=. .venv/bin/python scripts/benchmark.py prompt data/benchmark/dev N004
PYTHONPATH=. .venv/bin/python scripts/build_psd2_exclusions.py --check
```

`validate` checks the seal, the dataset rules and the corpus, and reports the lexical overlap of
every query with its evidence. `seal` is the only writer of a manifest and writes nothing if a
check fails. `prompt` prints the query-variant prompt of a question, built from its statement
alone. `data/benchmark/psd2_excluded_articles.json` lists the nine PSD2 articles amended after the
parsed snapshot (by Directive 2022/2556 and Regulation 2024/886); no question may rely on them. It
is derived by comparing the parsed version with the consolidated version of 2025-01-17, kept in
`data/reference/`, without changing which version Fundamento parses.

`data/benchmark/dev/` holds 30 DEV needs in two batches, built and judged with
`data/benchmark/PROTOCOL.md`. Every need and its queries were committed before any evidence was
searched. Every candidate was graded by two judges who did not see each other's grades, and every
disagreement by an independent third judge; `adjudications.jsonl` records the three judgments
next to the data. `data/benchmark/dev/CALIBRATION.md` records what the batch measured. Its
proposals became protocol v1.1, and the review of the batch against v1.1 led to v1.2: a
definition counts only when it is necessary, a hard negative needs a scope check, and the first
judge never settles its own disagreement. Under v1.2 two needs were replaced (N005 by N014, N007
by N015) and four were narrowed, each with new queries and its own lock. The methodological review
of the batch led to v1.3: a grade 3 needs the facts of the need to establish that the node
applies, ambiguity is kept for interpretation, and the drivers have a definition. Batch 2 (N016 to
N035) was planned, written, locked and judged under v1.3, and the same calibration record
covers it. A methodological review of the 30 needs followed, before any retrieval result existed.
It led to v1.4: answerability is judged against the legal snapshot that the manifest declares,
and `cross_reference` has a definition. The review also applied the necessity test to every
definition graded 2 again, and DEV was sealed at 0.10.0.

### Dense retrieval baseline

```bash
for model in multilingual-e5-large bge-m3; do
  PYTHONPATH=. .venv/bin/python scripts/embed_baseline.py \
      --config config/embeddings/$model.json --expect-version 0.10.0
  PYTHONPATH=. .venv/bin/python scripts/report_embedding_run.py \
      data/results/dev-0.10.0/$model-layer-500/summary.json
done
PYTHONPATH=. .venv/bin/python scripts/compare_embedding_runs.py \
    multilingual-e5-large bge-m3 --expect-version 0.10.0
```

The contract of each embedding model is a versioned file in
[`config/embeddings/`](config/embeddings/README.md), with the source of every value and the model
comparison policy: one fixed chunk layer, a tokenizer check per model, and explicit, recorded
truncation of a chunk that exceeds the model's input limit. `ingest/embeddings.py` counts every
input whole before encoding, cuts only documents and only at the tail, refuses to cut a query, and
ranks exactly (one dot product per query and chunk; with L2-normalized vectors that is the cosine).
`ingest/encoder.py` runs the model on token ids, never on text, so it cannot truncate by itself.

The embeddings (`data/embeddings/`) and the full run (`data/runs/`) are derived and not versioned.
Their `meta.json` records the full identity they were computed with: the model contract, the
tokenizer file, the runtime versions and the chunk layer or queries they came from. A set whose
identity differs in any field is refused as stale, naming the fields that changed. The summary and
the report of each run, and the paired comparison, are versioned in `data/results/`.

The comparison changes only the model: same DEV 0.10.0, chunk layer, queries, qrels, projection
and evaluator ([report](data/results/dev-0.10.0/comparisons/multilingual-e5-large-vs-bge-m3-layer-500/comparison.md)).
On DEV's 27 evaluable needs, no difference between BGE-M3 (dense output) and
`multilingual-e5-large` can be told apart from noise: in English nDCG@10 is 0.536 against 0.552
and Recall@10 0.761 against 0.777; in Spanish 0.498 against 0.479 and 0.723 against 0.735. Every
paired 95% interval contains zero. Counted by any change of nDCG@10, 38 queries improve, 38 get
worse and 5 are equal; counted by the report's failure transitions (a query fails when a relevant
chunk is outside its top 10), 14 move to a better state, 14 to a worse one and 53 keep theirs.
The main failure, where the chunk that answers ranks first and the evidence it
depends on (definitions, conditions, the other act) ranks far below, is the same for both models.
Both are reproduced bit for bit by a new process.

### Vector index (T3)

```bash
echo "FUNDAMENTO_PG_PASSWORD=$(openssl rand -hex 24)" >> .env   # once; .env is git-ignored
docker compose up -d --wait postgres
export PGHOST=127.0.0.1 PGPORT=5432 PGUSER=fundamento PGDATABASE=fundamento
export PGPASSWORD="$(sed -n 's/^FUNDAMENTO_PG_PASSWORD=//p' .env)"
PYTHONPATH=. .venv/bin/python scripts/pgvector_baseline.py --expect-version 0.10.0 \
    --score-tolerance 1e-5
```

The E5 baseline, moved into PostgreSQL 18.6 with pgvector 0.8.7 (`compose.yaml`: the image pinned
by tag and digest, the port bound to 127.0.0.1, no cloud service). It is an infrastructure
migration, not an experiment: the cached vectors are moved and never recomputed, and every number
has to stay the same.

`ingest/vector_index.py` keeps the chunk layer, the provenance of each act, the chunks, the
embedding sets with their full identity (D-028) and one `vector(1024)` per set and chunk. The
database itself refuses a vector of another dimension, a vector that is not unit-norm, two vectors
for one chunk of a set, a vector for a chunk outside its set's own layer, an orphan vector, and
the deletion of a chunk that still has one. Loading rebuilds the stored layer into the same
Pydantic models and compares it with the files, and hashes the matrix read back against the one
`meta.json` records. The search is exact (no HNSW or IVFFlat index): `<#>`, pgvector's negative
inner product, is the contract's dot product, and ties fall back to the chunk id under `COLLATE
"C"`. The default collation of the image, `en_US.utf8`, would put `DORA:10` before `DORA:1.2`,
the opposite of Python's order.

Against the stored E5 run ([report](data/results/dev-0.10.0/t3-pgvector/report.md)):

- the top 10 is identical, in the same order, for all 81 evaluated queries, and the official
  metrics and every diagnostic block are identical;
- all 810 of those results resolve to act, path, text and source document;
- the scores are not bit-identical: pgvector adds the 1,024 products in float32 one after the
  other and numpy's BLAS in blocks. The largest difference is 1.9e-6 (32 float32 ulps, median 5),
  the size that √n·u predicts for n = 1,024; the proposed tolerance is 1e-5;
- the full rankings differ only from position 25 on, always between neighbours whose stored gap
  is within their own two score differences, and no chunk moves more than two places;
- three top-11 neighbour pairs had gaps under twice the largest difference and kept their order.
  One is positions 10 and 11 of N008-es-1, so the identical top 10 is observed on this machine,
  not guaranteed by the margins.

One warm top-10 search takes 5.6 ms at the median and 6.8 ms at p95 as a client round trip (90
queries × 5 passes), of which about 4.0 ms is server execution. The in-memory search of the
baseline on the same vectors takes 0.05 ms. pgvector stores each 4,100-byte vector out of line
(TOAST). Approximate indexes are deferred to a separate experiment.

### External validation (T4)

```bash
PYTHONPATH=. .venv/bin/python scripts/external_t4.py download   # then, in this order: adapt,
# audit, bm25, e5-embed, e5-run, e-gate, e-estimate, e-run, freeze, evaluate, analyse
```

The frozen retrieval, run once on an external task that took no part in its development: the
anti-money-laundering and counter-terrorism questions of JuriFindIT (Dalla Noce et al., Findings
of EACL 2026). An expert of the area wrote them and judged every relevant article, 14.5 per
question on average and up to 292, over 23,458 Italian and EU statute articles in Italian. The
protocol (`config/external/jurifindit-aml.md`) was committed before the download, the rankings
were frozen by hash before any judgment was read, and nothing was tuned. The dataset, under CC
BY-NC-SA 4.0, is not redistributed: `data/external/` is not versioned, and the results hold
numbers and question ids only ([report](data/results/external/jurifindit-aml@d765a619/report.md)).

The 27 validation questions are the external result; the 108 pooled with train are a secondary
analysis. These numbers are not comparable with DEV's (another corpus, language, labels and
unit): the comparison lives inside the benchmark.

| validation-27 | Recall@10 | nDCG@10 | MRR@10 |
|---|---|---|---|
| BM25, standard Italian analysis | 0.093 | 0.150 | 0.212 |
| E5, the frozen contract | 0.123 | 0.159 | 0.271 |

- E5 − BM25 is +0.030 of Recall@10 [-0.019, +0.087] and +0.009 of nDCG@10 [-0.064, +0.085]
  (95% bootstrap over questions): inconclusive, and so on the 108 (+0.014 and -0.012). On DEV,
  E5 led BM25 by 0.397 of Recall@10, and by 0.131 on formal English queries alone; that lead does
  not show here.
- By relevance density, E5 does better on the questions with one to four relevant articles and
  BM25 on those with more: on the 108, nDCG@10 0.127 against 0.063 with one to four, and 0.180
  against 0.313 with sixteen or more.
- 46% of the relevant articles are longer than E5's 512 tokens and reach it truncated, while BM25
  reads them whole; 80% of them are Italian national law, not EU acts.
- E passed its prompt gate and decomposed all 108 questions, then stopped: its frozen reranker
  (batches of 8 on Apple's GPU, pairs of up to 32,768 tokens) ran out of memory on the long
  articles, which DEV's chunks (662 tokens at most per pair) never exercised. E is reported as
  not completed, with no variant.

### Internal TEST set (S3)

```bash
PYTHONPATH=. .venv/bin/python scripts/holdout_v2.py validate --contract <sha256>  # builds nothing
PYTHONPATH=. .venv/bin/python scripts/holdout_v2.py status                        # counts only
```

DEV's numbers are development numbers: the retrieval iterations were selected on it. The internal
TEST set measures the same task on information needs written independently of that loop.

#### TEST v2 (D-067)

**The question:** on an independent private sample of information needs drawn from DEV's task
taxonomy, does the frozen E improve over the frozen E5 at top-10 retrieval? The protocol is
`config/holdout/test-v2-protocol.md` and the analysis `config/holdout/s4-analysis-plan.v2.md`;
`config/holdout/test-v2-contract.json` freezes both, the code (`ingest/holdout_v2*.py`,
`scripts/holdout_v2.py`) and every identity they rely on before any topic exists.

- **Sample:** N = 200 evaluable needs, fixed (roughly adequate power for +0.03 Recall@10). A bank
  of 260 candidates, DEV's answerable profiles replicated, each with a legal anchor drawn by
  article (never by chunk or node frequency) and a priority drawn from a private salt; the
  earliest candidates that survive and are evaluable form the sample, the tail is the only
  reserve, and nothing is regenerated.
- **Topics:** three isolated hops (a concept from the profile and its anchor, a statement from the
  concept alone, three queries from the statement alone), an anchor-copy filter, and one global
  deduplication in priority order (a bounded BGE-M3 and Jaccard prefilter, the frozen
  `overlap_gate.v2` deciding) against DEV, the fixtures, 99 historical statements and the
  development topics. The topics are frozen before any retrieval.
- **Qrels:** per need, the pool of E@20, E5@20, BM25@20, BGE-M3@10, Qwen3-Embedding-0.6B@20 and
  the anchor's chunk over the three formulations; every node a pooled chunk owns judged blind
  (B1, explicit 0s kept), a second blind judgment (B2) of every node B1 graded 1 or more or found
  ambiguous and of the whole E-vs-E5 decisive set, and judge C only where the two differ. A need
  is evaluable when it holds a final non-ambiguous grade 2 or more; answerability and metadata
  are descriptive.
- **S4:** Recall@10 and nDCG@10, co-primary, as before; eight sensitivity analyses and ten pool
  diagnostics fixed in advance, none of which can replace the primary result. A completeness
  diagnostic screens the whole layer outside the pool for 15 needs and only feeds a sensitivity
  analysis. An optional blind human audit never corrects a label.
- **Stops:** integrity only (contract, corpus, retrievers, model or runtime identity, isolation,
  state, a topic changed after its freeze). New relevance, ambiguity, disagreement, a small N or
  any result are reported, never a stop.

It runs through `scripts/holdout_v2.py`: development pilots (`pilot-generation`,
`pilot-judging`, `faithfulness`, `pool-validation`, `forecast`) on DEV and development material
only, `prepare` for the contract, and `start` and `resume`, the only commands that run a model on
TEST v2, each needing the contract's full SHA-256 typed again.

`config/holdout/test-v2-contract.json` (SHA-256
`bc7d4710ae4ac8431904f8956a157d307ebb52c0e83c4d28139d128b24fd84ba`) was written before any TEST
v2 topic existed. It re-issues `a38b638c…`, which a third review of the engine superseded before
any START (capacity refusals now survive pauses and resumes); nothing existed under it. It fixes by content 86 files: the import closure of the code, the
retrieval configs, the templates, the protocol and the plan. It also fixes the corpus and chunk
layer, E, E5 and BM25 as recomputed from their DEV runs, the evaluator's versions, and the
requested and effective Claude model with its pinned binary. It fixes E's MLX runtime and the
sealed Gate 1 certification it relies on. It fixes the bank by its hash: the bank is drawn from
a private salt, so nobody can compute it from the contract. The private inputs enter by identity
alone: the 99 historical statements and the 35 development references. The commit that adds the
contract is its public timestamp. Before that freeze, every frozen system reproduced its DEV run
exactly on DEV's 90 queries, E end to end included. TEST v2 ran after that commit.

#### TEST v2 result and closure

TEST v2 ran from 2026-10-26 to 2026-11-01 under the contract above and was evaluated once, on
2026-11-01. The S3-S4 phase is closed: TEST 1.0.0, its labels and its evaluation will not be
changed or run again.

**Result** (N = 200 evaluable needs; paired bootstrap over needs, 10,000 resamples, seed
20261013):

| Metric | E | E5 | Difference (E - E5) | 95 % interval | Verdict |
|---|---|---|---|---|---|
| Recall@10 | 0.696 | 0.604 | +0.092 | [0.071, 0.114] | holds |
| nDCG@10 | 0.514 | 0.473 | +0.041 | [0.034, 0.048] | holds |

Both co-primary metrics hold, which under the claim table fixed in advance licenses "E improves
retrieval over E5". Seven of the eight pre-registered sensitivity analyses (SA1 to SA6 and SA8)
keep that verdict; SA7, the optional human audit, was not run. Judged@10, the share of each
system's top 10 that has a judgment, is 0.971 for E and 0.970 for E5.

**Known deviation.** The frozen capacity classifier did not recognise the CLI's real "session
limit" message (HTTP 429), so 307 provider refusals were counted as failures, against the
protocol. It was corrected only prospectively, by operational supplement v2
(`config/holdout/operations-amendment.v2.json`, SHA-256 `f6cf1052…`); the ledger was not
rewritten. By job, the defect exhausted 2 jobs, so it replaced at most 2 of the 200 needs, which
bounds the shift of the mean difference by 0.02. That bound is arithmetic, not a re-analysis.

**What this does not show.**

- *That the labels are correct.* One model family writes the needs and judges them, and no legal
  expert took part. A blind audit by a model of another family (15 needs, 259 passages) agreed
  exactly on 71.8 % of the passages and on the side of grade 2 on 91.5 %, and kept the verdict.
  It is not the human audit, it computes no chance-corrected agreement, and it does not validate
  the labels. Its 15 needs were shown to an external model, so they are no longer private in the
  strict sense.
- *That E is worth its cost.* E takes about 77 s per query on the measured machine (Apple
  silicon). Cost and latency were not part of the primary hypothesis: quality and cost are
  separate questions.
- *That E generalizes.* T4 does not show generalization to long documents: E could not complete
  there.
- *That a complete RAG answers and cites correctly.* This phase measures retrieval only.

At closure the append-only ledger holds 18,415 events with head `e71a751b…`, seven freezes and
no integrity stop. The private set, its qrels and its history stay private.

#### TEST v1 (historical, runs 1 to 7)

The rest of this section describes the earlier protocol, kept to reproduce its seven
constructions; none of its machinery is used by TEST v2. Its seventh run, the first confirmatory
attempt (contract `6762368c…`, commit `a216b14`), stopped under the frozen `minimum` feasibility
rule (240 events, 0 READY) before any retrieval: no E-vs-E5 TEST result was ever observed.

S4 would have evaluated the frozen systems on it by the plan fixed in
`config/holdout/s4-analysis-plan.md`. The internal
TEST v1 set was built by a pipeline of isolated model roles (`ingest/holdout_pipeline.py`): contexts with no
access to the systems, DEV or their results write each need's concept and statement, a separate
gatekeeper drops what overlaps DEV or a statement of an earlier, aborted construction (hidden
references no author sees), judges grade the evidence, and a local Qwen3-8B gives a diagnostic.
No person reads or approves a statement.

Every need's evidence is found the same way (`config/holdout/evidence-discovery.md`): three
blind searches, each a fresh isolated context with the same frozen packet, reading the corpus
only through an evidence broker and seeing nothing of the others. Their listed candidates are
joined, and every node one of them reached enters an exposure pool, listed or not (exposure v2,
rule A): every node the broker gave it in full, every node its search pages named, which a judge
then reads in full from the corpus (never from the snippet), and every ancestor with its own text
of a node so reached. No article is expanded. Coverage does not depend on what a search chooses
to list. A pool node no search listed is
graded blind by judge B's pool variant, in batches of at most 34 nodes and 9,773 tokens; each
node it is shown needs an explicit grade, and one left out or ungraded is a failure of its
contract, never a grade 0. A grade
1 or more, or an ambiguity, gets a second blind judgment, and judge C decides where the two
differ. In 12 cells fixed before authoring, a fourth blind search is the omission audit: a node
its own exposure reaches by the same rules outside the pool, adjudicated grade 1 or more, stops
the construction before the freeze. Its label on a node the pool held already is counted as a
discrepancy, never
used as a label. Every answer is admitted only after its complete contract holds
(`ingest/holdout_admission.py`), every execution is bounded and its processes verified gone
(`ingest/holdout_process.py`), and every reachable failure has a classified, durable outcome
(`config/holdout/failure-paths.md`). A well-formed answer that violates a frozen semantic
invariant tying its labels to the need's evidence (the metadata's drivers against the final
grades, a search's answerability against its own grades) in all three executions of its stage
rejects the attempt, with nothing inferred or repaired; a failure of a role's contract stays
technical. What a judge grades is named by an opaque item id the orchestrator gives it, and
the orchestrator alone maps the id back to its legal node: an answer whose ids are missing,
unknown, repeated or not the ones given, or that names another node beside an id, is a failure
of the role's contract, never repaired and never bound by its position. An unattended controller (`ingest/holdout_controller.py`)
may run START or RESUME and resume again only under its own policy: a technical failure that
the invocation just produced, of a kind the protocol retries. It never freezes.

Before the first need, the construction is frozen. `config/holdout/pre-authoring-contract.json`
(SHA-256 `6762368c07204a849413a50a0bb167a84056e82f5638a33bc83df457c73cbdf3`) fixes by content 79 files (the code and
configs of E, E5, BM25 and the evaluation, the S4 plan, and the construction's code, inputs and
templates), the corpus snapshot and chunk layer, and the identity of every model runtime: the
requested and effective Claude model and its binary, and the MLX packages, model files and host
(macOS version and build, Mac model) of the diagnostic. It also names the sealed Gate 1
certification it relies on and the identity (SHA-256 and count) of the private development need
exclusions. It holds no account data. The commit
that adds it is the public timestamp of that freeze: the launcher (`ingest/holdout_launcher.py`)
does not start before that commit is recorded, and stops before any model whenever a frozen
identity differs. `start` and `resume` are the only commands that run a model on TEST, and each
needs the contract's full SHA-256 typed again.

TEST lives in `data/benchmark/test/`, which is not versioned: a local git history of its own
that refuses every push, verified backups outside the repository, and the durable state of each
construction (SQLite, an append-only event log). TEST v2 has a namespace of its own there
(`v2/`), never an earlier run's. No TEST v1 need was ever frozen: its seventh construction
stopped with none ready.

The six constructions before it were aborted and are kept privately, whole, as development evidence;
none of their needs, READY records, qrels, judgments or other outputs is reused (the contract's
`aborted_runs`). Their admitted statements serve only as hidden references of the overlap gate,
so that none of them returns as a TEST need. The first, under contract
`fe18917551276d676a6f3e0c5c20d14ee34f2f4a66c9de18407f264366a858f9` (commit `3226afa`), stopped
with no ready need on the diagnostic's recovery policy: Qwen3-8B decodes greedily, so executing it
again could not repair a malformed answer. Its correction makes such an answer leave the
diagnostic unavailable, and a blind judge D then grades every candidate and the answerability.
The second, under contract `d4f3a1f2826d5a18ff8a1e43ac8ae62347b99a20b07a24121591e5e63956b381`
(commit `57ec4c9`), amended once (`CONSTRUCTION_AMENDMENT_1`,
`config/holdout/construction-amendment-1.json`, commit `73bfb18`), stopped with 8 ready needs on
its omission audit: a second blind search found evidence judge A had missed, adjudicated grade 1
or more. That rule asks for the evidence search to be corrected for every need alike. The review
that followed also found control-flow defects. So TEST restarts prospectively under one final
procedure, the one above, rather than being repaired. The grid, the order, the omission cells,
the templates, the judges, the thresholds, the systems and the S4 metrics are unchanged. The
third, under contract `c6b0c6912b67c077c86738e186180c5000d305965e585a74744e5d63b215dbd6`
(commit `1765ae3`), stopped with 6 ready needs when three independent executions of the metadata
adjudicator violated the same frozen semantic rule, which technical retries could not repair;
the transition for that class was then defined prospectively, as described above. The fourth,
under contract `433edd5d633777c575e81302423c19b8646c566e20ceb0a9698b7250c1634225` (commit
`3740fc7`), stopped with 5 ready needs when three executions of judge C answered the item they
were given for another legal node: a candidate's identity was carried by its act and path, which
the model wrote back itself. It is now an opaque id the orchestrator owns, as described above.
The fifth, under contract `b824db37fb9e13202f4d3efdc38a706a03c9c56fe030607a39ae5a6a167846d7`
(commit `808762e`), stopped with 3 ready needs on its omission audit: the audit search listed a
node outside the two searches' union, adjudicated grade 1. A structural review of the
development runs (counts, ids and grades only) found that most omissions were nodes the search
that missed them had read in full and not listed. Coverage is now mechanical, as described above.
The sixth, under contract `eac1d3eb66f546c68233185f8cf24b3f6347e6b315c311847d97f23302745e9a`
(commit `30ffb93`), stopped with 2 ready needs on its omission audit: the audit search reached
three nodes outside the exposure pool, each adjudicated grade 1. A read-only structural review
found no controller or bookkeeping defect but a gap in the exposure policy: one node only a
search snippet had named, and two article lead-ins shown to the judges as the context of their
children, never as candidates. The exposure policy was revised after that stop, and is declared
as such: rule A, described above, chosen before any new TEST for its structure and cost, not from
any grade. A wider rule that took every node of an article a search listed was evaluated and not
adopted.

DEV keeps its historical qrels, built from one search per need and its listing; TEST's come from
three searches and their exposure pool. The paired
comparison of the systems within TEST, on one common set of qrels, is not affected; the absolute
difference between DEV's metrics and TEST's cannot be attributed to overfitting alone
(`config/holdout/s4-analysis-plan.md`, section 5).

### Retrieval iteration

```bash
PYTHONPATH=. .venv/bin/python scripts/bm25_baseline.py --expect-version 0.10.0
PYTHONPATH=. .venv/bin/python scripts/retrieval_oracle.py --expect-version 0.10.0
PYTHONPATH=. .venv/bin/python scripts/xref_expansion.py --base multilingual-e5-large \
    --expect-version 0.10.0
PYTHONPATH=. .venv/bin/python scripts/embed_baseline.py \
    --config config/embeddings/qwen3-embedding-0.6b.json --expect-version 0.10.0
PYTHONPATH=. .venv/bin/python scripts/retrieval_leaderboard.py --expect-version 0.10.0
```

A sequence of controlled experiments on the frozen DEV benchmark, each one chosen by a rule
applied to the previous result. The rules, the grids and the measures were committed before the
first result ([`config/retrieval/README.md`](config/retrieval/README.md)), and every run is in
[the record](data/results/dev-0.10.0/retrieval-iteration/log.md), losers included.

- **BM25** (`ingest/lexical.py`, Lucene's variant through bm25s): global Recall@10 0.366 against
  E5's 0.763. Its union with E5's top 10 adds 0.006 of Recall@10, so a hybrid was not built.
- **One-hop cross-reference expansion** (`ingest/references.py`, a deterministic parser of
  explicit references): it reaches real dependent evidence (dependent Recall@10 0.300 to 0.380)
  but most references name whole articles, 1.3% of the added chunks are relevant, and global
  Recall@10 falls to 0.653.
- **A third dense model**, Qwen3-Embedding-0.6B: global Recall@10 0.730, under E5; dense model
  swapping stops there.
- **No reranker**: no retriever reaches the Recall@50 of 0.95 that would give it the evidence
  to reorder (best 0.894).

[The leaderboard](data/results/dev-0.10.0/retrieval-iteration/leaderboard.md) holds every
system, measured by one code path. E5 stays the best retriever measured. What it misses is
mostly evidence the answer depends on without being the answer: 54 of its 63 missed (query,
relevant chunk) pairs are grade 2, at a median rank of 103.

A second iteration ([protocol](config/retrieval/dependency-retrieval.md),
[record](data/results/dev-0.10.0/retrieval-iteration-2/log.md)) targeted that evidence.
Anchor-conditioned dependency retrieval (`ingest/dependencies.py`: references, defined terms and
definitions by reference read from E5's top 10, plus "What is <term>?" bridges) gathers it: the
candidate list's Recall@100 rises from 0.883 to 0.947 and its dependent evidence at 50 from 0.582
to 0.774. Ordering it failed three times: a dense-seeded Personalized PageRank over the law's
graph, the cross-encoder `bge-reranker-v2-m3` with the question or with the bridges
(`ingest/reranker.py`), and a fixed quota of the top 10. None changed Recall@10 by a material
amount; the bridge-scored reranking fell to 0.629.

A third iteration ([protocol](config/retrieval/necessity-selection.md),
[record](data/results/dev-0.10.0/retrieval-iteration-3/log.md)) asked a different question of
the same evidence: not "is this passage relevant?" but "is it necessary to apply the anchor to the
question?". `Qwen3-Reranker-0.6B`, shown the anchor, the relation and the clause that creates it,
said "yes" to nearly everything and ranked worse than without them (average precision 0.185
against 0.238), so its evidence-set step did not run. A local 4-bit `Qwen3-4B-Instruct-2507`
(MLX, in its own environment) then judged the legal function of each candidate of an expanded
population whose oracle reaches Recall@10 0.948. It used 14% of that margin (Recall@10 0.789
against E5's 0.763, inside the noise) and worsened nDCG@10 by 0.067, because it judges most
candidates necessary. Rewriting the question with the facts, or the facts and concepts copied from
a closed catalog of the corpus's own headings and defined terms, and fusing it with E5, lowered
Recall@10 to 0.729 and 0.701. E5 stays the reference and, by the iteration's registered stop
rule, optimization on DEV stops.

A fourth round, D ([protocol](config/retrieval/decomposition.md),
[record](data/results/dev-0.10.0/retrieval-iteration-4/log.md)), reopened DEV once at zero
additional cost. A local model reads the question and E5's first three results and writes two to
four questions about the points of law a complete answer needs. E5 searches each one over the
whole corpus, and a fixed rule keeps E5's first six and gives places 7 to 10 to what the questions
find. With Qwen3-4B, Recall@10 rose to 0.803 and nDCG@10 to 0.552. With Qwen3-8B, run without
thinking as a capacity control, they rose to 0.794 and 0.548, with dependent evidence at 0.460
(E5: 0.300) and full-evidence at 0.691. For both, nDCG@10's paired interval excludes zero: the
first gain over E5 of the iterations to do so. The 8B passes the registered minimum signal and the 4B misses it
by 0.005 of full-evidence; neither reaches the useful target (Recall@10 0.85). The questions reach
most of the missing evidence in their first 50 results but less than half of it in their first 5.
A last experiment, E ([protocol](config/retrieval/requirement-reranking.md)), reranked each of the
4B's questions' first 50 results with `Qwen3-Reranker-0.6B`, zero-shot, and kept D's rule. Its
registered diagnostic, the questions' Recall@5, did not move (0.823 to 0.825), so the reranking
signal is negative by the protocol. The ten still improved: Recall@10 0.824 (+0.061 against E5, the
first gain in Recall@10 whose interval excludes zero), nDCG@10 0.561, `multi_provision` 0.617,
because the reranker improves the first place of each list, which is the place the rule takes.
Against D-4B the gain is inside the noise, and none of these DEV numbers has been checked on new
needs.
F ([protocol](config/retrieval/reranker-finetuning.md)) then fine-tuned that reranker once, with
LoRA on its last 8 of 28 layers, on 1,071 questions the 4B wrote from the corpus's own chunks (no
DEV data), split by article from 185 validation questions. Training succeeded on the held-out
synthetic questions (MRR 0.837 to 0.960, +0.123 [+0.067, +0.179]) and did not transfer: on DEV the
adapter is worse than the zero-shot model, both on the decomposed questions (Recall@1 0.629
against 0.663) and in the ten (Recall@10 0.805 against 0.824). The validation questions came from
the same generator as the training ones and counted only their source chunk (and its near-copies)
as correct, so they measured how well the adapter learned synthetic questions, not real ones. By
its rule, no second recipe runs on DEV.
A fifth iteration ([protocol](config/retrieval/iteration-5.md),
[record](data/results/dev-0.10.0/retrieval-iteration-5/log.md)) ran unattended overnight, under
rules fixed before F's DEV result was read and audited by an independent reviewer: three changes
to the merge, each evaluated once with F's adapter. Filling places 7 to 10 by the best normalized
score (G1) reached Recall@10 0.815; interleaving the questions of the 4B and the 8B (G2), 0.814,
with full-evidence 0.691 and dependent evidence 0.427; reranking each question's first 100
results instead of 50 (G3), 0.801. None met the iteration's rule for replacing its reference,
none beats E's Recall@10 and none reaches the useful target. By F's stop rule, E stays the
retrieval candidate.

### Retrieval architecture selection (S5-S6)

S5-S6 asked which retrieval architecture should feed the generation stage, weighing quality
against measured cost. It was decided on DEV, which by then was an exploratory set already used
by about twenty systems, under rules fixed before the results and pinned in three steps, each by
the SHA-256 of a private document: the measurement protocol (stage A) and its power amendment
(A.1), published before any cost was measured, and the experimental rules (stage B), published
before any new relevance label was read
(`config/retrieval/s5-s6-preregistration-a.json`, `-a1.json` and `-b.json`; the commit that adds
each file is its public timestamp). The budget was six labelled looks and exactly six were used.

**Outcome**

- **FAST PATH: E5** (`multilingual-e5-large`, exact dense search). It is selected on measured
  cost, latency, memory and simplicity, and on the burden of proof: no alternative in its latency
  class met the pre-registered bar to displace it. It is not selected because it was shown to be
  better than the alternatives.
- **QUALITY PATH: E** (question decomposition by a local 4-bit `Qwen3-4B-Instruct-2507`, E5 over
  each sub-question, `Qwen3-Reranker-0.6B` reordering). Its advantage over E5 was confirmed on
  TEST v2 (see [TEST v2 result and closure](#test-v2-result-and-closure)); the DEV read in this
  phase is descriptive and confirms nothing. E trades a much higher operational cost for that
  confirmed gain.
- **Not selected:** hybrid fusion with BM25 (RRF), the reranker over E5's top 20 and top 50, and
  the decomposition without the reranker (D-4B, kept as an intermediate reference). None was
  formally discarded.

**Measured cost.** One Apple M1, one query at a time, models already loaded, retrieval only.
`measured on M1`: these are not production figures, not throughput, and say nothing about
another machine or about generation. Memory is the sum of the peak footprints of the processes
involved, so it is an upper bound.

| System | p95 latency | Memory (upper bound) |
|---|---|---|
| E5, exact search in process | 0.154 s (0.166 s through PostgreSQL with pgvector in Docker) | 0.66 GiB |
| E5 + BM25, RRF fusion | 0.156 s | 0.65 GiB |
| E5 + reranker, top 20 | 9.6 s | 5.95 GiB |
| D-4B (decomposition, no reranker) | 18.3 s | 4.14 GiB |
| E5 + reranker, top 50 | 19.7 s | 6.05 GiB |
| E (decomposition + reranker) | 85.7 s | 8.99 GiB |

**Quality on DEV, exploratory** (27 evaluable needs; `selected/explored on DEV, not independently
confirmed`). The point estimates below are descriptive. They do not rank the variants: Judged@10,
the share of each top 10 that has a relevance judgment, is only 0.29 to 0.38 for every system,
and the variants bring in between 2.5 and 5.4 chunks per query that E5's top 10 does not contain,
most of them unjudged.

| System | Recall@10 | nDCG@10 | Judged@10 | Status against E5 |
|---|---|---|---|---|
| E5 | 0.763 | 0.528 | 0.322 | FAST PATH |
| E5 + BM25, RRF | 0.649 | 0.414 | 0.293 | not selected, unresolved by coverage |
| E5 + reranker, top 20 | 0.773 | 0.534 | 0.369 | not selected, quality unresolved |
| E5 + reranker, top 50 | 0.747 | 0.518 | 0.348 | not selected, quality unresolved |
| D-4B | 0.803 | 0.552 | 0.358 | intermediate reference, not selected |
| E | 0.824 | 0.561 | 0.377 | QUALITY PATH (confirmed on TEST v2) |

The coverage rule fixed in advance asks, for each comparison of a variant with E5, whether any
legal assignment of the DEV grades to the unjudged chunks in the two top 10 lists could change
the decision. For all four variants it could, so each comparison is reported as not evaluable due
to qrel coverage; nothing displaced E5 and nothing was discarded. The candidates of the fusion
and the reranker come from E5's frozen DEV rankings, and the reranker scores are the ones saved
during the cost measurement: nothing was rescored.

**What this does not show**

- That E5 is better than hybrid fusion, the rerankers or D-4B, or that they are equivalent. The
  data cannot say either.
- That the selection holds outside DEV, on a new corpus, or with other judges. E over E5 is the
  only comparison with an independent confirmation, and its labels come from one model family.
- That the latencies hold in production. They are single-query timings on one laptop.
- That retrieval quality turns into answer quality. Generation has not been built or measured.

**Lesson kept.** A pooled benchmark built around earlier systems can evaluate those systems and
still tell little about new architectures that retrieve different documents. A future evaluation
should widen the pool before freezing relevance judgments, judge deeper, or use an independent set
when a really new family is introduced. The judgments of DEV were not extended after seeing the
results.

**When this would be reopened.** A lexical product need (queries dominated by exact article
references or identifiers) for the hybrid; a need for more quality than E5 with E operationally
unviable, for the intermediate D-4B; and, for an independent evaluation, a decision that depends
on telling E5 from a variant, a public claim of superiority, a new corpus, expert-made labels or a
publication.

### Generation, grounding and abstention (S7-S8)

S7-S8 asked whether a small local generator can answer from the retrieved articles with citations
that a deterministic check can verify, and whether it abstains when its sources do not suffice. It
is an exploratory evaluation on DEV (18 needs for evaluation, 6 others used to develop the prompt,
which was frozen after two versions), under rules fixed before the results and pinned by the
SHA-256 of private documents: the evaluation, an addendum on how the labels of the audit are
read, and an addendum with a correction for the larger-model diagnostic
(`config/generation/s7-s8-*.json`; the commit that adds each file is its public timestamp). TEST
v2 was not used.

**Setup.** The generator is a 4-bit `Qwen3-4B-Instruct-2507` run greedily with MLX. It must reply
with a strict JSON object: whether its sources suffice, atomic claims, and for each claim one or
more citations made of a chunk id and a quote copied literally from that chunk. A deterministic
verifier ("layer 0", `ingest/answer_verifier.py`) checks that the chunk was in the context, that the
quote is a literal passage of it and that any figure in the claim appears in the cited chunks. The
combined rule accepts an answer only if the model says its sources suffice, it has at least one
claim and every claim passes layer 0. Four contexts were compared: the chunks the DEV judgments
call relevant (`GOLD_KNOWN`), the top 10 of E5 (FAST), the top 10 of E (QUALITY) and the top 5 of
E5. Fifteen negative contexts were built in advance, where abstaining was the aim.

**Outcome** (exploratory, 18 needs, `explored on DEV, not independently confirmed`)

| Context | Model says sources suffice | Accepted by the combined rule |
|---|---|---|
| `GOLD_KNOWN` | 15/18 | 8/18 |
| E5 top 10 (FAST) | 14/18 | 7/18 |
| E top 10 (QUALITY) | 13/18 | 6/18 |
| E5 top 5 | 15/18 | 7/18 |

- **Routing.** FAST accepted 7 of 18, QUALITY 6 and a cascade (E5, then E only where E5 abstained)
  9. QUALITY rescued 2 needs where FAST abstained, but the cascade failed the external check
  below, so **automatic FAST to QUALITY routing is not justified**. E stays the QUALITY path on the
  strength of its retrieval evidence, to be used on demand.
- **Negatives.** One of the 15 pre-registered negative contexts produced an answer that should not
  have been given (0 of 3 natural, 1 of 6 constructed insufficient contexts, 0 of 6 mismatched
  contexts; 95 % Wilson interval 1 to 30 %). The constructed contexts are insufficient only under
  the DEV relevance judgments, not in law. This is not a safety claim.
- **What layer 0 proves.** Provenance and integrity of the citations, nothing about meaning. A
  separate language model, working blind on 40 claims that had passed layer 0, judged 21 supported
  by their cited text and 19 not (52.5 % supported), and judged that 8 of the 9 accepted answers
  addressed the question and one did so partially. **An answer can address the question and still
  contain claims its citations do not support.** These are `model-audited, not human-validated`
  labels (the auditing model and version were not captured) and no legal expert reviewed anything.
- **Larger model.** A diagnostic with `Qwen3-8B` (4-bit, first Qwen3 generation, run without
  thinking; not a scaled-up 4B-Instruct-2507) on `GOLD_KNOWN` only, with the same prompt, schema,
  verifier and decoding: 8 of 18 accepted again, and 15 of 26 citations verified against 17 of 26
  for the 4B. It failed its pre-registered rule and nothing more was run with it. **Under the
  frozen `GOLD_KNOWN` diagnostic, the tested 8B model did not improve the operational acceptance
  rate over the 4B model and showed lower deterministic citation verification.** This says nothing
  about other models of that size or about larger models in general.

**What this does not show.** That the answers are correct or legally valid, that the system is
safe to abstain, that the results hold outside DEV or with other models, or that anything here is
ready for production. The main failure is reproducing a literal quote exactly; whether that
contract, rather than model size, is the bottleneck was not tested.

**Reading the hashes.** The hashes pinned in `config/generation` belong to the code that was
executed. A later commit translated the Spanish strings that frame the review packets in
`ingest/answer_report.py` to English, a language-only change after the experiment: the analysis it
produces is byte-identical, but the file has a different hash from then on, so the guards that
compare the pinned hashes refuse to start a new run from this tree.

**When this would be reopened.** A decision that depends on the semantic support of the citations
(a verifier of meaning, or a different citation contract), a larger or different generator under a
new pre-registration, an independent evaluation set, expert-made labels, or any plan to put
answers in front of users.

### Tracing the FAST path

```bash
PYTHONPATH=. .venv/bin/python scripts/trace_fast.py ask \
    "Which incidents must a financial entity report to its supervisor?" > spans.jsonl
PYTHONPATH=. .venv/bin/python scripts/trace_fast.py ask --stdin < question.txt > spans.jsonl
PYTHONPATH=. .venv/bin/python scripts/trace_fast.py check
```

It needs `requirements-dev.lock.txt` (which now includes the OpenTelemetry SDK), the `embed` extra
and the derived data. `ask` prints the ten best chunks to stderr and the trace to stdout, one JSON
object per span:

```
fast.retrieve    the whole retrieval: model, revision, layer, the first ten chunk ids and scores
|-- encode       tokenize the question, check the 512-token limit, run E5; the length in tokens
`-- search       one dot product per chunk and the ranking; the number of chunks searched
```

A child ends before its parent, so it is written first; `parent_id` and `trace_id` rebuild the tree.

- **Same retrieval.** `ingest/fast.py` computes nothing of its own: it calls the input contract, the
  encoder and the ranking rule that S5-S6 measured. `check` runs the 90 DEV queries without and with
  tracing and requires the same 1,354 chunks in the same order with bit-identical scores, and the
  top 10 of the stored E5 run. It reads no label and writes no file. Two controls show that its
  comparisons can fail.
- **Errors.** A stage that fails ends with the status `ERROR` and an `error.type`, and so does
  `fast.retrieve`. A question over E5's limit fails in `encode`, and `search` never starts. `UNSET`
  means that no status was set explicitly, not that the stage succeeded: a stage interrupted with
  Ctrl-C (`KeyboardInterrupt`) also ends as `UNSET` and without `error.type`, so the trace does not
  tell it from a normal one. The interruption still reaches the caller.
- **When the length is missing.** `fundamento.query.tokens` is added to `encode` once
  `prepare_inputs` has returned. So it is there if the encoder fails afterwards, and missing if the
  question is refused during that preparation for being over the limit. That trace keeps the
  `error.type`, not the number of tokens; the number is in the error's message, which `ask` prints
  to stderr.
- **No question in the trace.** A span can hold the question's length, never its text, and not the
  caller's id for it either: an id is free text, and a caller could pass the question as one. The id
  still travels in the result and in the messages of the input-contract errors. For the same reason
  an error is recorded by its type, without the message and stack trace OpenTelemetry copies by
  default, because a message can quote the question. The caller still receives the whole exception.
  The chunk ids do hint at the topic.
- **Two ways in for the question.** `ask "..."` takes it from the command line, so it is among the
  process's arguments while it runs, and the shell may keep it in its history. `ask --stdin` reads
  the whole standard input instead, several lines included and unchanged, so the question is not
  among the process's arguments. Any way of writing the question inside the command line can still
  leave it in the history, depending on how the shell is configured: `echo "..." | ask --stdin` is
  one example. A file, or typing it after the program starts, keeps it out of the command line. At a
  terminal the prompt goes to stderr and Ctrl-D ends the question; from a pipe no terminal is
  needed. Neither way hides the question on the screen, nor in what an unexpected error prints. An
  empty question, or one of whitespace only, is refused with exit code 2 before the model loads.
- **Local.** The spans go to a stream of the process. No network exporter is installed, and no
  account or service is needed. `ingest/fast.py` uses only OpenTelemetry's API, so its spans are
  no-ops unless the program configures a provider.
- **What CI checks, and what only `check` does.** CI has neither the model nor the derived data,
  so `check` is a manual step. The CI tests run the traced path with a fake encoder and the two
  parts of `check` that need no model: the shape it requires of a trace, and its search for the
  question in escaped form. They also run `ask` up to its `refused` line, exit code and failed
  spans. They do not show how E5 counts tokens, the message of any other error, or that tracing
  leaves the real retrieval unchanged: only `check` does. Rerun it after any change that can reach
  the real path: `ingest/fast.py`, `ingest/tracing.py`, `scripts/trace_fast.py`, the `ingest`
  modules they import, `config/embeddings/`, the derived data or the locks. Recorded runs,
  each valid for its own commit: `68d204d` and `6bd0dc1` on 2026-12-22, `57fcf61` and
  `5d98af7` on 2026-12-23, with every line passed and 90 of 90 queries.

What it does not cover: this is FAST in memory, not a request. There is no API, PostgreSQL or
generation in the trace, loading the model is outside it, and the QUALITY path is not instrumented.
The durations of one run are not a benchmark (S5.3's harness measures latency), and the cost of
tracing itself has not been measured. Left for the service: the root span and the request id of the
API, the pgvector search, generation and citation checks, propagation between processes, the names
of the `gen_ai.*` conventions (still in development, so the attributes here are the project's own),
where traces are stored and for how long, whether the text of a question is ever kept, sampling, and
metrics. Concurrency, memory and capacity are a separate study.

## Known limitations

- The corpus is not in the repository and there is no download command yet.
- CI skips the 209 `corpus` tests, so the full corpus is only validated where it is present.
- The DEV benchmark holds 30 judged questions in two batches (27 evaluable), so a difference
  between two retrievers needs to be large to be told apart from noise (about 0.08 of nDCG@10).
  The retrieval iterations selected on DEV, so their numbers are development numbers; an
  independent TEST set has not been built for the iterations, only for E over E5 (TEST v2). No
  approximate index (HNSW, IVFFlat) has been measured (the pgvector index is exact); hybrid fusion
  was measured once, in S5-S6, with an unresolved result; and
  neither the cross-encoder rerankers nor a local language model judging candidates improved on
  E5; the decomposition of round D improves nDCG@10 on DEV, and has not been tested on new needs;
  fine-tuning the reranker on synthetic questions from the corpus improved on held-out synthetic
  questions and not on DEV. The benchmark evaluator is not in the Docker images (no Linux ARM64
  wheel for its backend).
- The external validation (T4) rests on 27 validation questions (108 with train) of one
  benchmark, whose judgments come from one expert per area, drawn from candidate pools built by
  keyword search; its intervals are wide. E could not be evaluated there on this machine. The
  internal TEST set (TEST v2) measured E against E5 on 200 new needs, but its labels come from
  one model family and no legal expert reviewed them, its optional human audit was not run, and it
  measures retrieval, not answers; the seven constructions of TEST v1 were aborted before any
  result.
- S5-S6 selected the retrieval architecture on DEV, where only 29 to 38 % of each system's top 10
  has a relevance judgment, from one model family. The comparisons between E5 and its variants
  are formally unresolved, the latencies are single-query timings on one Apple M1, and E is
  currently tied to Apple silicon (MLX). The selection says nothing about the quality of answers.
- S7-S8 evaluated one small generator on 18 DEV needs and 15 negative contexts, once, so every
  interval is wide. Its semantic-support check came from one other language model on 40 claims, with
  no human or legal-expert validation, and showed that about half of the claims that pass the
  deterministic citation check were not judged supported. The negative contexts are constructed
  under the DEV judgments. The larger-model diagnostic covered one model on one context. Nothing
  there is a measure of legal correctness or a production claim.
- Subparagraphs are detected from the markup alone, without reading the words. As a result, a
  heading line inside a paragraph (the "Method A/B/C" lines of PSD2 Article 9(1)) and a quoted text
  after a colon become subparagraphs of their own. Inside a point nothing is split, so in 4
  articles the text a point has after its sub-points stays joined to its lead-in.
- The node `kind` and markup `family` fields use five legacy serialized schema codes, documented in
  `ingest/processed.py`; the two node kinds added for subparagraphs are English. Renaming the
  legacy codes is a deliberate schema migration that has not been done.
- The test image installs pytest, Ruff and mypy without pinning their versions, and pyarrow by
  version without its hash. CI uses the hashed lock.
- The images have been built and run with Docker Desktop on macOS, and CI builds and checks the
  runtime image on Linux. On native Linux, a bind-mounted `data/` or `.cache/tiktoken` keeps its
  host ownership, so it needs to be writable by UID 10001; this has not been tested.

## Engineering records

Code comments cite identifiers such as `D-004`, `M-006` or `EF-3`. They refer to internal
engineering decision and measurement records kept outside this public repository. They are not
needed to run the code or to understand its behaviour.

## License and sources

The code in this repository is licensed under the [MIT License](LICENSE).

The MIT License does not cover the regulatory texts. The source documents come from
[EUR-Lex](https://eur-lex.europa.eu), © European Union, 1998-2026. The repository contains parts
of them: the excerpts in `tests/fixtures/` (sources in
[PROVENANCE.md](tests/fixtures/PROVENANCE.md)), the article titles and text previews in
`data/t1_report.json`, and short quotations in the tests and in the rationales of the benchmark
(`data/benchmark/`).

- Legal documents published in EUR-Lex can be reused under the Commission's reuse policy
  (Decision 2011/833/EU).
- EUR-Lex consolidated texts, the source used here for MiCA and PSD2, are licensed under
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), which requires acknowledging the
  source and indicating changes. The changes made here are: extracting excerpts; in derived text,
  removing consolidation markers and footnote text (footnote references become `<FN>`) and
  normalizing whitespace, quotation marks and punctuation; and truncating the previews.

EUR-Lex marks each consolidated text as "meant purely as a documentation tool" with "no legal
effect", and its legal notice states: "Only European Union documents published in the Official
Journal of the European Union are deemed authentic." Nothing in this repository is legal advice.
