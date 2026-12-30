# 从零跑通一个 DLEF 项目（模板维护教程）

这份文件是 `templates/research-project/` 的维护教程；`dlef init` **不会**把它
复制进项目。项目应写自己的 `README.md` / `AGENTS.md` / runbook。

```text
装依赖 → 跑通模板 → 换成自己的数据/模型/loss/metric
→ train → eval val → sweep → candidate（备选） → 冻结 benchmark
→ eval test → claim → report
```

框架规则以 [`AGENTS.md`](AGENTS.md) 为准；这份教程只讲操作顺序。
项目契约在 [`PROJECT.yaml`](PROJECT.yaml)（稳定的 what），当前快照在
[`STATE.md`](STATE.md)，历史在 [`DECISIONS.md`](DECISIONS.md)
（append-only）；开工前读，收工前更新。

## 初始化一个新项目

如果手边有 DLEF 仓库，最省事的是单文件脚本：

```bash
python /path/to/DLEF/init_dlef.py
```

它会问目录和项目 id，自动装 core 并执行 `dlef init`；非交互用
`python /path/to/DLEF/init_dlef.py <dir> --project <id>`。

手动 5 步如下，把 `<...>` 换成你机器上的真实路径：

```bash
# 1. 安装 DLEF core（只做一次）
pip install -e <DLEF_ROOT>

# 2. 初始化项目
dlef init <PROJECT_DIR> --project <PROJECT_ID>

# 3. 安装项目
cd <PROJECT_DIR>
pip install -e .

# 4. 指定数据根目录
export DLEF_DATA_ROOT=<DATA_ROOT>
请先按 AGENTS.md 阅读 STATE.md、core/models/v11.py、core/config.py、core/data/datasets/v11_frames.py 与 Stage 0 报告（output/reports/paper_stage0_diag/summary.md）。

任务目标：在 DA-V2 β-only 基座上实现论文的核心架构创新 PED-Net（Physics–Extent Disentangled Network），核心思想是将单一缩放因子 β 解耦为全局相机-深度刻度 β_cam 与局部病灶跨度紧密度 ρ_ext，推理期仅需检测框（Box-Only），无需分割模型。

【架构与配置实现要求】
在 core/config.py（ModelConfig + validate）与 core/models/v11.py 中新增受控开关（默认关闭，确保旧模型 state_dict 与前向位级一致）：
- model.ped_disentangle: bool = False
- model.rho_min: float = 0.35
- model.rho_max: float = 1.25
- loss.ext_distill_weight: float = 0.0   # 仅在训练期有伪掩码时对 ρ_ext 施加弱监督

# 5. 验证模板
make test
```

- `<DLEF_ROOT>`：DLEF 仓库目录，不是项目目录。
- `<PROJECT_DIR>`：新项目目录，例如 `~/code/my-project`。
- `<PROJECT_ID>`：项目 id，会出现在 `output/runs/<project>/...`。
- `<DATA_ROOT>`：数据根目录，里面是 `raw/`、`curated/`、`splits/`，不是某个数据集文件夹。
- 如果你已经在空的 `<PROJECT_DIR>` 里，用 `dlef init . --project <PROJECT_ID>`。
- `make test` 只验证模板接线；真实实验前先填 `PROJECT.yaml`，再跑
  `make audit` / `make check`。

`dlef init` 只复制模板内容、`git init`、写入 project 元数据到
`PROJECT.yaml` / `STATE.md` / `pyproject.toml` / `base.yaml`，不会安装依赖，
也不会替你填研究问题。不要复制整个 DLEF 仓库。

---

## 0. 这是什么框架

DLEF 是一个薄薄的、领域无关的实验操作系统：

- `input/`：声明式输入——config、冻结的 benchmark；
- `core/`：你的项目代码——data / model / loss / optimizer / scheduler / metric；
- `output/`：生成的结果——runs、sweeps、test_access、candidates、claims、reports。

DLEF core 以 `dlef` 包的形式安装，不复制进项目；`adapters/torch` 随 core 一起安装。
一个 run = 一个 resolved config × 一个 seed；manifest 在第一个 step 之前写；
completed run 不可修改；eval 是独立 run；RunStore 是唯一事实源。

---

## 1. 安装与验证

```bash
pip install -e /path/to/DLEF   # dlef + adapters
pip install -e .               # 本项目 core

export DLEF_DATA_ROOT=/path/to/data
python -c "import dlef, torch; print('ok')"
```

数据字节放在 `$DLEF_DATA_ROOT`，不要放进项目。标准布局：

```text
$DLEF_DATA_ROOT/
  raw/<source>/...
  curated/<dataset>/<version>/...
  splits/<dataset>/<version>/<split>/<split_id>.json
```

`core/data/paths.py` 负责解析这些路径；config 只写逻辑名字和版本，不写绝对路径。
split 版本按内容寻址（`split_id = sha256(dataset, dataset_version, split, role ids)`），
用 `core/tools/datasets.py split` 生成，再在 config 里写 `data.split_version`。

---

## 2. 先跑通模板

不要先改代码。先确认模板能跑：

```bash
make test
python core/commands/train.py --config input/configs/base.yaml \
  --set epochs=1 --set experiment=smoke
```

成功时你会看到：

```text
output/runs/<project>/smoke/<run_id>/
  manifest.json
  config.resolved.json
  metrics.jsonl
  logs/train.log
  checkpoints/last.pt
  evals/...
```

模板占位是 synthetic 1-D regression；它只证明接线正确，不是你的实验。
给这个 run 打 `smoke` / `debug` 标签，以后用 `dlef gc` 清理。

跑通后先填项目契约和记忆，再开始真实实验：

- `PROJECT.yaml`：问题/单位/输入输出/主指标/数据契约/split/benchmark；
- `STATE.md`：项目/问题/数据/split/benchmark/当前 baseline/下一步；
- `DECISIONS.md`：读模板条目 D-0001/D-0002，第一个项目决策从 D-0003 开始。

然后先跑数据和初始化门禁：

```bash
make audit    # 数据集卡/权重卡 + 数据量、标签、NaN、重复 id、split/group overlap
make check    # brief + config + benchmark + STATE/DECISIONS + tests
```

`make check` 在 `PROJECT.yaml` / config / benchmark 还有占位符时会失败；
**它不过，不要开始真实 baseline。** `make audit` 缺 `sample_id` /
`group_by` 时会警告；真实项目应把这两个 key 放进 batch。

`make check` 还按 `STATE.md.phase` 做阶段门禁：

- `setup` / `data`：brief、config、数据根、benchmark 元数据；
- `baseline`：至少一个 completed 且带 `baseline` tag 的 run；
- `ablation`：至少一个 completed、非 baseline/debug 的 run；
- `benchmark`：冻结 manifest + `STATE.md` 里的 benchmark id；
- `report`：至少一个 claim + `output/reports/report.md`。

阶段没到就别改 `phase`。

---

## 3. 看 run：先看 status 和 experiment 摘要，再看单个 run

每次开工先看一屏状态：

```bash
make status
# 收工：make handoff
```

实验多了不要一上来列所有 run。先看按 experiment 聚合的摘要：

```bash
make runs
python core/tools/runs.py --limit 20
python core/tools/runs.py --experiment <name>
python core/tools/runs.py --status completed --since 2026-10-01
python core/tools/runs.py --tag baseline
python core/tools/runs.py --json
```

`--experiment` 会自动切到 run 视图；`--all` 看所有 run；`--limit 0` 不限。
摘要列：run 数、最新时间、状态、last/best metric、tags、last config。

然后看一个 run 的详情：

```bash
python core/tools/run_info.py --runs output/runs --run <run_id>
```

关键文件：

| 文件 | 作用 |
|---|---|
| `manifest.json` | 身份证：status、seed、config digest、config source、code version、data versions |
| `config.resolved.json` | 这次实验的完整配置；`--set`/sweep 后的最终值在这里 |
| `metrics.jsonl` | 机器可读的训练/验证指标 |
| `logs/train.log` | 人类可读日志：epoch/step、lr、loss terms、val、checkpoint、早停 |
| `checkpoints/last.pt` | 模型 + optimizer/scheduler/scaler/RNG/policy state |
| `evals/*.json` | eval 记录：split、checkpoint digest、benchmark id、metrics、test access |

`config.resolved.json` 是权威；原始 `input/configs/*.yaml` 在用了 `--set` 或
sweep 后不一定等于最终值。

---

## 4. 换成自己的数据/模型/loss/metric

保持 `core/task.py` 是组合根，只负责：

```python
model = build_model(config.model, device)
loss = build_loss(config.loss)
optimizer_fn = lambda model: build_optimizer(config.optim, model)
scheduler_fn = lambda opt: build_scheduler(config.scheduler, opt, epochs=config.epochs)
metrics = build_metrics(config.metrics)
```

按组件放文件：

| 你要加的东西 | 放哪里 | 还要改 |
|---|---|---|
| 数据集 | `core/data/datasets/<name>.py` | `core/data/build.py` 注册、`DataConfig.validate` |
| split | `core/data/splits.py` | `SPLITTERS`、`DataConfig.split` |
| transform | `core/data/transforms/<name>.py` | `core/data/build.py`、`DataConfig` |
| 模型 | `core/models/<name>.py` | `core/models/build.py`、`ModelConfig` |
| loss | `core/losses/<name>.py` | `core/losses/build.py`、`LossConfig` |
| optimizer / scheduler | 对应目录 | 对应 `build.py` 和 config |
| metric | `core/metrics/<name>.py` | `core/metrics/build.py`、`metrics` 列表 |

规则：

- 数据集 builder 返回 `DataBundle(dataset=..., spec=DataSpec(...))`；
- split 必须是 materialized membership（`role -> indices`），不要在
  `__getitem__` 或 loader 里 `random_split`；
- 每个 loss 返回 `LossOutput(total=..., terms={...})`，每个 term 都要命名；
- 每个 metric 加一个 golden test；
- 每个 dataset/transform 至少验证一个 batch 的 keys、dtypes、shapes；
- 数据/模型/loss 的实现不读 config、不做 I/O、不移动 device、不算 loss。

细节见 [`AGENTS.md`](AGENTS.md) 第 3、4、12 节。

---

## 5. 配置组织

```text
input/configs/
  base.yaml                         # 共享 baseline / smoke
  experiments/<NNNN>-<experiment>/<variant>.yaml
  sweeps/<sweep>.yaml               # 可选参数空间
```

- 一个实验变体一个 config，不按 run、不按 seed 建 config；
- 每个实验在 `input/experiments.yaml` 里有唯一数字 id（#1、#2…），
  `make new-experiment` 自动分配，并把配置写进
  `input/configs/experiments/<NNNN>-<experiment>/`（零填充前缀保证目录顺序
  和实验顺序一致）；老目录用 `core/tools/configs.py rename --apply` 迁移；
  id 永不复用、永不重排，归档只改 `status: archived`。owner 说“实验 3”时，
  agent 用 `python core/tools/experiments.py resolve 3` 锁定全名，再用
  `python core/tools/runs.py --id 3` 看这个实验的所有 run；
- seed 是 run 的维度，3 个 seed = 3 个 run（sweep 参数里加 `seed`）；
- 不要为了每个实验改 `base.yaml`，复制成 variant；
- 正式 run 用 config 文件，不要靠一长串 `--set`；
- `--set` 只适合 smoke / 临时排查；
- 训练数据用 `input/datasets/<name>/<version>.yaml` 的 dataset card 记录：
  manifest 路径、SHA-256、split 行数和 provenance；数据字节仍在
  `$DLEF_DATA_ROOT`，不复制进 repo；`build_dataset` 每次加载都会校验卡片与
  manifest 哈希，不一致直接失败；run 里同时记 `data_versions` 和
  `data_digests`（DataSpec 内容哈希）+ `data_spec.json` 快照。**同一版本
  的数据只读，改数据必须新建版本 + 新卡片**；
- 数据集版本生命周期用 `core/tools/datasets.py`：`create`（扫描 curated 目录
  写 manifest + card）、`verify`、`list`、`diff`、`deprecate`、`split`
  （从 roles JSON 写 split 版本并打印 `split_id`）；
- train/val/test 划分是独立的不可变 split 版本：config 的
  `data.split_version` 写 `sha256:...`；loader 校验 split_id 和
  dataset/version/split，改划分必须写新 split 版本，不能原地改；
- 所有影响行为的选项都进 typed config，unknown key 报错；
- `output_root` 是 **workspace path**（默认 `output`），控制
  runs/sweeps 写到哪里；相对路径相对项目根。它不是实验变量，
  不要用它区分 run；
- `tensorboard` 是可选镜像；事件写 `<run_dir>/tensorboard/`，
  RunStore / `metrics.jsonl` / `logs/train.log` 仍是记录；
- 秘密走环境变量，不进 config/log。

```yaml
output_root: output

tensorboard:
  enabled: true
  subdir: tensorboard
  flush_secs: 10
```

如果改了 `output_root`，`make runs` / `make gc-dry` 用
`OUTPUT=<path>`，工具也可以 export `DLEF_OUTPUT_ROOT=<path>` 或传
`--runs <path>/runs`。

查看/校验配置：

```bash
python core/tools/configs.py list
python core/tools/configs.py list --check
```

---

## 6. 训练 + val

```bash
python core/commands/train.py \
  --config input/configs/experiments/0001-baseline/<variant>.yaml \
  --tag baseline

python core/commands/eval.py \
  --checkpoint output/runs/<project>/<experiment>/<run_id>/checkpoints/last.pt \
  --split val
```

`--tag` 会写进 manifest，`dlef gc --keep-tag` 会保护这些 run。常用 tag：
`baseline`、`reported`、`debug`。

val 用于模型选择。不要用 test 调参。

`train.py` / `eval.py` 在构建数据和模型之前调用
`dlef.seed.seed_everything(config.seed)`；checkpoint 同时保存 Python / NumPy /
Torch / CUDA RNG。新增入口脚本时也要先 seed，再 `build_task`，否则模型初始化
不可复现。

如果训练中断，先看 `logs/train.log` 的 traceback 和 `manifest.json` 的 status；
失败 run 也是记录，不要手工删。

### TensorBoard 可视化

`tensorboard.enabled: true` 时，每个 run 会写：

```text
output/runs/<project>/<experiment>/<run_id>/tensorboard/
```

启动：

```bash
make tensorboard
# 等价于
python -m tensorboard.main --logdir output/runs --port 6006
# 浏览器打开 http://localhost:6006
```

远程机器：

```bash
tensorboard --logdir output/runs --port 6006 --bind_all
# 本地终端：
ssh -L 6006:localhost:6006 user@host
```

会看到：

- `train/loss`、`train/loss/<loss_term>`（每 step）；
- `train/lr`、`train/grad_norm`、`train/step_time_ms`、`train/samples_per_s`；
- `train/epoch/train_loss`、`train/epoch/duration_s`；
- `val/<metric>`、`val/ema/<metric>`（每 epoch）；
- `select/*`：best epoch/score、bad epochs、checkpoint 策略；
- `run/config`、`run/manifest`、HParams（文本/面板）；
- eval run 的 `eval/<split>/<metric>` 和 benchmark/checkpoint 文本。

TensorBoard 只是**镜像**：真正记录仍是 `manifest.json`、
`config.resolved.json`、`metrics.jsonl`、`logs/train.log`。不想用就设
`tensorboard.enabled: false`；想换目录就改 `tensorboard.subdir`。

---

## 7. 冻结 benchmark + test

test 只能通过冻结的 benchmark 访问。benchmark 的组成是：

```text
test membership + labels + eval transform + metric protocol
+ eval transform / metric 实现源码哈希
```

冻结一次并提交小 manifest：

```bash
python core/tools/benchmark.py create \
  --config input/configs/base.yaml \
  --out input/benchmarks/<name>.json

python core/tools/benchmark.py verify \
  --config input/configs/base.yaml \
  --benchmark input/benchmarks/<name>.json
```

最终 test：

```bash
python core/commands/eval.py \
  --checkpoint output/runs/.../checkpoints/last.pt \
  --split test \
  --benchmark input/benchmarks/<name>.json
```

eval run 会自动：挂上 `parent_run_id` 指回训练 run（gc 的血缘闭包因此连带
保护训练 run），并把逐 batch 的预测写进 `predictions/<eval_id>.jsonl`
（`--no-save-predictions` 可关）。想知道“这个数到底是哪个权重跑出来的”，
不需要写脚本全盘 hash：

```bash
python core/tools/digests.py --find <checkpoint-digest-prefix>
```

规则：

- test membership、label version、eval transform、metric protocol、或
  eval transform/metric 实现源码（含项目内被 import 的 helper）任一变化，
  就是新的 benchmark；不要改旧 manifest；`make check` / `make audit` 会比较
  冻结 manifest 里的 `transform_digest` / `metric_digests` 与当前源码并报
  drift，用 `core/tools/benchmark.py create` 重新冻结一个新的 benchmark；
- 只在同一个 `benchmark_id` 内比较数字；
- test 访问次数按 `test_set_id` 计数，重复访问会 `WARN`；
- 不要在 test 上选模型或调参。

---

## 8. Sweep

一个 trial = 一个 run：

```bash
python core/commands/sweep.py --config input/configs/base.yaml
```

参数空间在 `core/commands/sweep.py` 里编辑（或按模板的 sweep spec 写）。
多 seed 示例：

```python
params={
    "optim.lr": Choice((0.02, 0.005)),
    "seed": Choice((1, 2, 3)),
}
```

生成的 trial config 在 `output/sweeps/<sweep_id>/configs/`，不写回
`input/configs/`。真实 GPU 工作用 subprocess sweep；轻量任务才用 in-process。

---

## 9. Candidate + Claim + report

实验多了以后，先用 candidate 把“值得继续看”的 run 抽出来；candidate 用 val
指标比较，不消耗 test access。**candidate/claim 都是 owner 批准制**：工具没有
`--approved-by` 会拒绝执行；agent 只能准备好命令并提问，等 owner 明确点头后
把批准原话记进去：

```bash
python core/tools/candidates.py add \
  --id ranksim-g20 \
  --title "RankSim + log target, 3 seeds" \
  --run <run1> --run <run2> --run <run3> \
  --metric <val-metric> \
  --reason "worst_bin 最好；D 集略差，需要确认" \
  --next "看 per-bin MAE，确认后再跑 test" \
  --approved-by "<owner, date: 批准原话>"

python core/tools/candidates.py            # 只看备选（含批准人）
python core/tools/candidates.py show ranksim-g20
python core/tools/candidates.py reject ranksim-g20 --reason "D 集退化，放弃" \
  --approved-by "<owner, date: 批准原话>"
```

确认后才跑 test eval、建 claim，然后把候选标记为 promoted：

```bash
python core/tools/candidates.py promote ranksim-g20 --claim best-d-worst \
  --approved-by "<owner, date: 批准原话>"
```

一个 claim 引用至少一个 eval id，建议 pin 住 `benchmark_id`，
并且**必须带 owner 的批准**（`approved_by`，agent 只提议、不批准）：

```python
from dlef.claim import Claim, ClaimStore

ClaimStore("output/claims").add(
    Claim(
        claim_id="main-result",
        text="Baseline MAE on frozen test set",
        eval_ids=("eval-id",),
        metric="mae",
        benchmark_id="sha256:...",
        approved_by="<owner, date: 批准原话>",
    )
)
```

生成报告：

```bash
make report
# 或：
python -m dlef.cli report \
  --runs output/runs \
  --claims output/claims \
  --candidates output/candidates \
  --out output/reports/report.md
```

报告先列 shortlist，再列 claims，并带 “generated，用 make report 重建” 的戳。
`make index` 会生成 `output/INDEX.md` 门面：漏斗数字、每实验一行、最近 run、
shortlist、claims 和批准人——索引永远是生成的，不要手写。
临时草稿（probe、导出 JSON、复制的 stdout）一律放 `output/scratch/`，
claims/candidates/INDEX 永远不引用 scratch。
不要手抄数字；让 claim/report 从 eval → checkpoint → run 解析。

---

## 10. 清理

先 dry-run（如果改了 `output_root`，加 `OUTPUT=<path>`）：

```bash
make gc-dry
```

启动时用 `--tag baseline` / `--tag reported` 标记必须保留的 run；
`--keep-tag reported` 会保护它们。确认计划后再 apply：

```bash
python -m dlef.cli gc \
  --runs output/runs --sweeps output/sweeps \
  --candidates output/candidates --claims output/claims \
  --keep-last 3 --keep-best 1 --metric-key <your-metric> \
  --keep-tag reported --keep-tag baseline \
  --sweep-ttl-days 30 --apply
```

不要 `rm -rf output/runs/...`。`reported` / `baseline` tag 的 run 会被保护；
被 sweep 引用、被 active candidate 引用、被 claim 引用的 run 也会被保护。
`rejected` / `archived` candidate 不再保护它的 run。

---

## 11. 把项目交给 coding agent

环境装好之后，第一段话可以只有：

```text
读 AGENTS.md、PROJECT.yaml、STATE.md、DECISIONS.md，按 AGENTS.md 第 0 节执行。
先跑 make status，再给我计划，不要先写代码：
任务 / 数据 / split / benchmark / metric / 要改的文件 / smoke test。
我确认后再实现；先让 make audit / make check 过，结束时更新 STATE.md，
硬决策追加到 DECISIONS.md。
```

`AGENTS.md` 已经写了框架是什么、三层结构、文件放置、配置规则、
run/eval/claim 生命周期和禁止事项；`PROJECT.yaml` 是稳定契约，
`STATE.md` 是当前状态，`DECISIONS.md` 是不可改写的决策日志。
agent 不需要你再解释 DLEF。
如果它问“这个框架怎么用”，让它重新读 `AGENTS.md` 第 0 节。

---

## 12. 常见错误

- 把整个 DLEF 仓库复制进项目：不要；只复制模板内容，core 用 pip 安装。
- 改已安装的 `dlef/` 来适配项目：不要；项目代码放本项目 `core/`。
- 在 `Task.train_step` 里调用 `backward` / `optimizer.step`：不要；走
  `Runner` / `TrainingPolicy`。
- 手写 `output/runs/` 或 `manifest.json`：不要；RunStore 是唯一事实源。
- 手动删 run：不要；用 `dlef gc`。
- 把数据路径写进 config 或提交数据：不要；用 `$DLEF_DATA_ROOT`。
- 每个 seed 建一个 config：不要；seed 是 sweep 维度。
- 每个 smoke test 建一个新 experiment：不要；用一个 `debug`/`smoke`
  experiment，或给 run 打 `--tag debug`，否则 `output/runs` 很快会失控。
- 直接翻 `output/runs` 目录找实验：不要；用 `runs.py` 的 experiment 摘要，
  再 `--experiment` / `run_info.py` 钻取。
- 跳过 `make audit` 直接 baseline：不要；先看数据量/标签/NaN/重复/overlap。
- `PROJECT.yaml` 和 `base.yaml` / benchmark 不一致：不要；`make check` 会挡住。
- 在 test 上调参，或看完 test 结果再改 benchmark：不要。
- 从 `train.log` 手抄数字：不要；用 eval + claim + report。
- 把 `STATE.md` 当日志、一直追加：不要；它是快照，结束时替换过期值。
- 改旧的 `DECISIONS.md` 条目：不要；追加新条目并标 `superseded by`。
- 在 `STATE.md` / `DECISIONS.md` 写绝对数据路径或秘密：不要。
- 在项目根目录加 `utils.py`：不要；逻辑放 `core/`，一次性脚本放 `scripts/`。

---

## 13. 完成标准

1. `PROJECT.yaml` 填完；`make check` 通过；
2. config 通过校验，unknown key 报错；
3. `DataSpec` 存在，train/val/test membership 已 materialize，一个 batch 已验证；
4. `make audit` 已看：样本量、标签、NaN、重复 id、split/group overlap；
5. model/loss/metric 实现契约，loss terms 有名字；
6. smoke test + benchmark identity test 通过；
7. train 产生 manifest + resolved config + metrics + checkpoint；
8. test eval 使用冻结 benchmark，eval 记录绑定 checkpoint digest + benchmark id；
9. sweep（如使用）一个 trial 一个 run，有 sweep 记录；
10. claim（如报告）能解析到 eval → checkpoint → run，并写清 benchmark；
11. `dlef gc` dry-run 只显示预期删除；
12. 没有把项目代码写进已安装的 core；
13. `STATE.md` 已更新，`DECISIONS.md` 有硬决策条目；
14. 项目记忆里没有秘密或绝对数据路径。
