# Experiments

Each directory is a reproducible sweep built with the framework described in
[Some DLM Design Choices](https://patrickpynadath1.github.io/blog/diffusion-lm-design-choices/)
(see also [Beyond Discrete vs. Continuous: Input Reliability in Diffusion Language Models](https://patrickpynadath1.github.io/blog/beyond-discrete-vs-continuous/)):
the sweep that runs it, the evaluation protocol, reference numbers where available, and
the analysis script. Most cells are a single training seed, so expect seed noise.

| Example | Question | Sweep |
| --- | --- | --- |
| [input-reliability](input-reliability/) | How do input reliability, self-conditioning, and hybrids interact across 14 recipes and 3 tasks? | `+sweep=input_reliability_{discrete,continuous,hybrids}` |
| [sc-vs-depth](sc-vs-depth/) | Is self-conditioning just a deeper network? | `+sweep=sc_vs_depth` |
| [sc-sampler-choice](sc-sampler-choice/) | Does self-conditioning change how the model should be sampled? | analysis of `sc_vs_depth`'s runs |
| [tokenizer-ladder](tokenizer-ladder/) | Does the tokenizer change the picture? | `+sweep=tokenizer_ladder` |
| [continuous-schedules](continuous-schedules/) | How do learned (CDCD) noise schedules spend training? | `+sweep=continuous_schedules` |
| [block-encoder-decoder](block-encoder-decoder/) | Block diffusion: scale the encoder or the decoder? | `+sweep=block_encoder_decoder` |
| [hybrid-sc](hybrid-sc/) | Does a discrete view change what self-conditioning does to continuous paths? | `+sweep=hybrid_sc` |

## Running an example

Every example uses the same three steps (see [nested tuning](../docs/guides/nested-tuning.md)):

```bash
# 1. Expand the sweep into a plan of cases (no training).
uv run --locked --extra tuning --extra scoring python -m core.sweeps.prepare -m \
  +sweep=sc_vs_depth preparation.output=$SDDC_STORAGE_ROOT/plans/sc-vs-depth
uv run --locked --extra tuning --extra scoring python -m core.sweeps.prepare collect \
  $SDDC_STORAGE_ROOT/plans/sc-vs-depth
# 2. Train each case and tune its samplers on validation; only the winner sees the test split.
uv run --locked --extra tuning --extra scoring python -m core.sweeps.nested_tuning \
  $SDDC_STORAGE_ROOT/plans/sc-vs-depth/manifest.json \
  --output $SDDC_STORAGE_ROOT/runs/sc-vs-depth --address auto --case-concurrency 4
# 3. Tables in the post's format, compared with the published numbers.
uv run --locked --extra scoring python experiments/sc-vs-depth/analyze.py \
  $SDDC_STORAGE_ROOT/runs/sc-vs-depth
```

Each README states the example's cost (GPU hours), its protocol, any data preparation
(`scripts/prepare_data.py` rebuilds the TinyStories cohort and the text8 copy some examples
use), and how its numbers can differ from the post's. W&B tracking is off unless
`WANDB_ENTITY` is set (with `--extra tracking`).

## What an example directory holds

| File | Contents |
| --- | --- |
| `README.md` | The question, the protocol, how to run, the cost, the results and caveats. |
| `evaluation/<task>.json` | The committed evaluation spec per task: tuning/test indices, score, seeds, task overrides (`preparation.evaluation_file`). |
| `expected.csv` | The published numbers, one row per cell, with a `note` where the published value came from a different setting. |
| `analyze.py` | Turns a run tree into the post's table (same JSON schema as the website's data) and compares it with `expected.csv`. |

The sweep itself is `configs/sweep/<name>.yaml`; Hydra needs it under `configs/`.
Analysis code shared by the examples is `core/analysis`.

## Rules for each example (also for contributors)

- **One protocol per example.** All of an example's cells share one training and evaluation
  protocol. Where a published number came from a different setting, say so in
  `expected.csv` and the README; do not mix protocols inside an example.
- **Named after the question.** Config groups and files use plain names (`objective=
  masked_elbo`), never campaign, machine or date names.
- **Self-contained.** Splits, tokenizers and settings needed to rerun live in the repo; no
  server paths, accounts or W&B entities.
- **Verified twice:** `analyze.py` reproduces the post's JSON from the stored runs, and a
  CPU smoke test (`core/tests/test_experiment_<name>.py`) prepares the sweep, runs one tiny
  case through nested tuning and analyzes it.
