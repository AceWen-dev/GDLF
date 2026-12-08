# Experiment configs

One directory per experiment, one YAML per variant. The directory carries the
experiment's registry id as a zero-padded prefix:

```text
experiments/
  0001-baseline/
    adamw.yaml
  0002-ablation-lr/
    adamw-lr-0.005.yaml
```

Do not create per-seed files; a seed is a run. Each file is a complete config
(the template has no YAML inheritance); copy `../base.yaml` and change the
variant fields.

`make new-experiment` allocates the id and creates the prefixed directory.
`python core/tools/configs.py rename --apply` migrates existing unprefixed
directories; `configs.py list --check` rejects a missing or mismatched prefix.
