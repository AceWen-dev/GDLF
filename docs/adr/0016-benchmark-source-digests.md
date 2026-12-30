# ADR 0016 — `benchmark_id` pins evaluator source digests (Phase 3)

## Context

Data bytes and split membership are now content-addressed (ADR 0014, ADR 0015),
but `benchmark_id` still pinned the evaluation protocol only by human-entered
strings: `transform` (name), `metrics` (`name -> version`), `evaluator_version`.
Editing `core/metrics/mae.py` or a transform implementation without bumping
that version string kept the same `benchmark_id`, so old and new numbers looked
comparable and `eval.py` accepted an old frozen manifest for changed code.

## Decision

- `BenchmarkSpec` gains two optional fields: `transform_digest` and
  `metric_digests` (`metric name -> digest`). When present, both are included
  in the canonical `benchmark_id` payload; validation requires a
  `transform_digest` whenever `metric_digests` is non-empty and requires
  `metric_digests` keys to equal `metrics` keys.
- Legacy manifests without digests still load and keep their original
  `benchmark_id` (the digest keys are omitted from the payload and JSON), so
  historical eval records and claims remain readable. Current builders always
  emit digests, so evaluating an old manifest against current code fails fast
  and asks for a new benchmark manifest.
- The template computes digests with `core/source_digest.py`: it hashes the
  implementation source file plus every project-local module reachable through
  its imports (relative imports and absolute imports that resolve under the
  project root). Third-party packages and DLEF adapters are external; the
  digest covers relative paths + file bytes, so it is stable across checkouts
  and changes when a helper module changes. Missing/unparseable source fails
  loudly instead of leaving the evaluator unpinned.
- `build_benchmark` fills `transform_digest =
  transform_source_digest(eval_transform)` and `metric_digests =
  metric_source_digests(config.metrics)`.
- `eval.py`/`benchmark.py verify` already compare `benchmark_id`, so changed
  evaluator source automatically rejects the old manifest. `make check`
  (`_check_benchmark`) and `make audit` (`_audit_benchmark_sources`) compare
  the frozen manifest's digests against current source and report drift with
  the remedy: create a new benchmark manifest.
- `test_set_id` does not include source digests: changing evaluator code keeps
  the test-access counter on the same test set (no reset by re-freezing).

## Consequences

- Changing eval transform or metric implementation — including imported helpers
  — changes `benchmark_id` even if every version string stays unchanged.
- A new benchmark manifest/name is required after evaluator code changes; old
  manifests and old eval records remain valid records of what was run.
- Template's frozen `input/benchmarks/synthetic-test-v1.json` was regenerated
  to carry the source digests; a test asserts it matches current source.
- Source hashing is implementation-side (template), core keeps only the id
  contract and remains domain-agnostic.
