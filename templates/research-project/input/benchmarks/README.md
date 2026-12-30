# Benchmarks

One JSON file per frozen benchmark. Create it with:

```bash
python core/tools/benchmark.py create \
  --config input/configs/base.yaml \
  --out input/benchmarks/synthetic-test-v1.json
```

Commit the manifest. Treat it as immutable: if the test membership, labels,
eval transform, metric protocol or evaluator implementation code changes,
create a new benchmark file/version (do not edit the old one). The manifest
records `transform_digest` and `metric_digests` (source hashes of the eval
transform and metric implementations, including project-local imports), so
changing code without bumping a version string changes `benchmark_id`.
`make check` / `make audit` report source drift, and `eval.py --split test`
verifies the manifest before running. Old manifests without digest fields
still load for history, but must be re-frozen before new test evals.
