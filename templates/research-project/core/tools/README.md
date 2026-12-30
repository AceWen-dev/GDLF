# Tools

Generic project maintenance utilities shipped with the template. They are not
experiment commands and not project-specific scripts.

```text
core/tools/
  benchmark.py   # create / verify a frozen benchmark manifest
  check.py       # initialization + phase gate
  audit_data.py  # provenance cards + data/split/leakage first pass
  configs.py     # list / validate experiment configs
  datasets.py    # dataset + split versions: create / verify / list / diff / deprecate / split
  new_experiment.py  # create a variant from base.yaml
  new_benchmark.py   # freeze a named benchmark manifest
  status.py      # one-screen status / handoff
  runs.py        # experiment summary / run index (filters, --all, --json)
  run_info.py    # one run: config -> benchmark -> source files
  candidates.py  # shortlist: add / list / show / promote / reject / archive (owner-approved)
  digests.py    # checkpoint digests: --find <sha256-prefix> / --run <id>
  experiments.py # experiment ids: list / resolve <id> / add / backfill
  index.py       # regenerate output/INDEX.md: funnel + experiments + shortlist + claims
  variants.py    # variant count: declared (configs) / observed (runs) + drift
  _bootstrap.py  # internal: find the core when running in-repo
```

Rules:

- `core/commands/` is only train/eval/sweep; `core/tools/` is only generic maintenance.
- Project-specific automation goes under `scripts/`, not here.
- Tools do not write run manifests, metrics or checkpoints.
