PYTHON ?= python
OUTPUT ?= $(if $(DLEF_OUTPUT_ROOT),$(DLEF_OUTPUT_ROOT),output)
EXPERIMENT ?= baseline
TENSORBOARD_PORT ?= 6006
TENSORBOARD_ARGS ?=

.PHONY: train eval inspect runs runs-all configs variants variants-runs experiments datasets sweep report index gc-dry check audit new-experiment new-benchmark status handoff test doctor tensorboard

train:
	$(PYTHON) core/commands/train.py --config input/configs/base.yaml

eval:
	@test -n "$(CHECKPOINT)" || (echo "usage: make eval CHECKPOINT=$(OUTPUT)/runs/.../checkpoints/last.pt"; exit 2)
	$(PYTHON) core/commands/eval.py --checkpoint $(CHECKPOINT)

inspect:
	@test -n "$(RUN)" || (echo "usage: make inspect RUN=<run_id>"; exit 2)
	$(PYTHON) core/tools/run_info.py --runs $(OUTPUT)/runs --run $(RUN)

runs:
	$(PYTHON) core/tools/runs.py --runs $(OUTPUT)/runs

runs-all:
	$(PYTHON) core/tools/runs.py --runs $(OUTPUT)/runs --all

tensorboard:
	$(PYTHON) -m tensorboard.main --logdir $(OUTPUT)/runs --port $(TENSORBOARD_PORT) $(TENSORBOARD_ARGS)

configs:
	$(PYTHON) core/tools/configs.py list

# Short numeric ids for experiments: the owner says "experiment 3".
experiments:
	$(PYTHON) core/tools/experiments.py list

# Dataset version cards under input/datasets/.
datasets:
	$(PYTHON) core/tools/datasets.py list

# How many structures are declared under each model.name? A high count means a
# topology switch should have been a new model.name.
variants:
	$(PYTHON) core/tools/variants.py configs

# How many structures actually ran, and did the model code drift in place?
variants-runs:
	$(PYTHON) core/tools/variants.py runs --runs $(OUTPUT)/runs

new-experiment:
	@test -n "$(NAME)" || (echo "usage: make new-experiment NAME=<variant> [EXPERIMENT=<experiment>]"; exit 2)
	$(PYTHON) core/tools/new_experiment.py --name $(NAME) --experiment $(EXPERIMENT)

new-benchmark:
	@test -n "$(NAME)" || (echo "usage: make new-benchmark NAME=<benchmark>"; exit 2)
	$(PYTHON) core/tools/new_benchmark.py --name $(NAME)

status:
	$(PYTHON) core/tools/status.py

handoff:
	$(PYTHON) core/tools/status.py --handoff

sweep:
	$(PYTHON) core/commands/sweep.py --config input/configs/base.yaml

INDEX_METRIC ?= mae

report:
	$(PYTHON) -m dlef.cli report --runs $(OUTPUT)/runs --claims $(OUTPUT)/claims --candidates $(OUTPUT)/candidates --out $(OUTPUT)/reports/report.md
	$(PYTHON) core/tools/index.py --runs $(OUTPUT)/runs --candidates $(OUTPUT)/candidates --claims $(OUTPUT)/claims --metric-key $(INDEX_METRIC) --out $(OUTPUT)/INDEX.md

index:
	$(PYTHON) core/tools/index.py --runs $(OUTPUT)/runs --candidates $(OUTPUT)/candidates --claims $(OUTPUT)/claims --metric-key $(INDEX_METRIC) --out $(OUTPUT)/INDEX.md

# Change --metric-key to this project's primary metric before relying on it.
gc-dry:
	$(PYTHON) -m dlef.cli gc --runs $(OUTPUT)/runs --sweeps $(OUTPUT)/sweeps --candidates $(OUTPUT)/candidates --keep-last 3 --keep-best 1 --metric-key mae --keep-tag reported --keep-tag baseline --sweep-ttl-days 30

check:
	$(PYTHON) core/tools/check.py --project PROJECT.yaml --config input/configs/base.yaml
	$(PYTHON) core/tools/configs.py list --check
	$(PYTHON) -m unittest discover -s tests -v

audit:
	$(PYTHON) core/tools/audit_data.py --config input/configs/base.yaml --project PROJECT.yaml

test:
	$(PYTHON) -m unittest discover -s tests -v

doctor:
	$(PYTHON) -m dlef.cli doctor
