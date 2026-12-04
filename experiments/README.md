# Experiments

Each directory holds a reproducible study from the published posts—primarily [Beyond Discrete vs. Continuous: Input Reliability in Diffusion Language Models](https://patrickpynadath1.github.io/blog/beyond-discrete-vs-continuous/), built on the modular framework introduced in [Some DLM Design Choices](https://patrickpynadath1.github.io/blog/diffusion-lm-design-choices/): the sweep configs, committed evaluation splits, published numbers (`expected.csv`), and the analysis script.

| Study | Question | Sweeps |
| --- | --- | --- |
| [input-reliability](input-reliability/) | How do input reliability, self-conditioning, and hybrids interact across 14 recipes, 3 tasks, and 8–10 tuned samplers? | `+sweep=input_reliability_{discrete,continuous,hybrids}` |

## Running the study

Every sweep follows the same three steps (see [nested tuning](../docs/guides/nested-tuning.md)):

```bash
# 1. Expand a sweep into a plan of cases (no training).
uv run --locked --extra tuning --extra scoring python -m core.sweeps.prepare -m \
  +sweep=input_reliability_discrete \
  preparation.output=$SDDC_STORAGE_ROOT/plans/input-reliability-discrete
uv run --locked --extra tuning --extra scoring python -m core.sweeps.prepare collect \
  $SDDC_STORAGE_ROOT/plans/input-reliability-discrete

# 2. Train each case and tune its samplers on validation; only the winner sees the test split.
uv run --locked --extra tuning --extra scoring python -m core.sweeps.nested_tuning \
  $SDDC_STORAGE_ROOT/plans/input-reliability-discrete/manifest.json \
  --output $SDDC_STORAGE_ROOT/runs/input-reliability-discrete \
  --address auto --case-concurrency 4

# 3. Build result tables and compare against the published numbers in expected.csv.
uv run --locked --extra scoring python experiments/input-reliability/analyze.py \
  $SDDC_STORAGE_ROOT/runs/input-reliability-discrete \
  $SDDC_STORAGE_ROOT/runs/input-reliability-continuous \
  $SDDC_STORAGE_ROOT/runs/input-reliability-hybrids \
  --output $SDDC_STORAGE_ROOT/runs/input-reliability-analysis
```

Prepare the `text8` splits and `tinystories` cohort once with `scripts/prepare_data.py` before running. W&B tracking is off unless `WANDB_ENTITY` is set (with `--extra tracking`).

## What a study directory holds

| File | Contents |
| --- | --- |
| `README.md` | The question, protocol, commands, and diagnostic scripts. |
| `evaluation/<task>.json` | Committed evaluation splits per task: tuning/test indices, score, seeds, and task overrides (`preparation.evaluation_file`). |
| `expected.csv` | Published numbers from the post, one row per cell. |
| `analyze.py` | Reads nested-tuning run trees via `core.analysis`, writes summary JSON, and diffs against `expected.csv`. |

Sweep configs live under `configs/sweep/` because Hydra discovers config groups there. Shared result loaders live in `core/analysis`.
