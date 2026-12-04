# SDDC: Some DLM Design Choices

SDDC is a modular framework for controlled experiments on diffusion language models (DLMs). Every model is a **recipe** of swappable parts—representation, corruption process, noise schedule, parameterization, objective, and sampler—so you can change one axis, keep training fixed, tune every sampler on validation, and evaluate the winner once on test.

Code for:
- [Some DLM Design Choices](https://patrickpynadath1.github.io/blog/diffusion-lm-design-choices/) — modular design space overview.
- [Beyond Discrete vs. Continuous: Input Reliability in Diffusion Language Models](https://patrickpynadath1.github.io/blog/beyond-discrete-vs-continuous/) — coding-theory study ablating self-conditioning and hybrids across 14 recipes, 3 tasks, and 8–10 tuned samplers ([`experiments/input-reliability/`](experiments/input-reliability/README.md)).

## What is in SDDC

| Recipe part | Choices |
| --- | --- |
| [Information path](docs/concepts/information-path.md) | Token, one-hot, 512-dim embedding, simplex, and spherical representations; masked, posterior/plug-in uniform, GIDD, Gaussian, Dirichlet, spherical, vMF, and blurring corruptions; fixed, rank-calibrated, and learned (CDCD) schedules; multi-view hybrids |
| [Denoising task](docs/concepts/denoising-task.md) | `ModularDiT` and causal transformer backbones; posterior, plug-in (with exact Bayes conversion to posterior), score, and Gaussian-prior parameterizations; cross-entropy, ELBO-weighted, and score objectives |
| [Inference settings](docs/concepts/inference-settings.md) | One shared composed loop (`ComposedSampler`) covering native, greedy, forward re-noising, entropy-bounded (with optional churn), [Ψ-samplers](docs/components/psi-sampler.md) (`controller`, `corruption`, `log_snr` clocks), and scheduled random anchoring, plus ODE/score samplers at fixed NFE |
| [Modifiers](docs/concepts/recipe.md#modifiers-across-the-three-parts) | Self-conditioning, block diffusion, encoder-decoder (E2D2), token feedback, insertion/deletion |

More than 25 [paper presets](docs/guides/paper-recipes.md) ship in `configs/experiment/` (MDLM, SEDD, D3PM, DUO, GIDD, CDCD, Plaid/RePlaid, CANDI, BD3-LM, E2D2, LLaDA-style, simplex/spherical/vMF flows, autoregressive). Tasks cover Sudoku (plus hint-ladder diversity), text8, TinyStories (with [MAUVE](docs/tasks/mauve.md) and frozen byte-BPE tokenizers in [`artifacts/tokenizers/`](artifacts/tokenizers/tinystories-bpe/)), N-Queens, mazes, OpenWebText, and TinyGSM. Invalid pairings fail fast with `IncompatibleRecipeError`; see the generated [compatibility matrix](docs/validation/compatibility.md).

## Install

```bash
git clone https://github.com/patrickpynadath1/sddc && cd sddc
uv sync --locked --extra tuning --extra scoring
```

Requires Python 3.10. `uv.lock` pins PyTorch for CUDA 12.1 on Linux `x86_64` (also runs on CPU). On macOS, run GPU jobs on a remote Linux host ([remote execution](docs/guides/remote-execution.md)). Sudoku, N-Queens, and mazes generate on first use; build `text8` and `TinyStories` once with [`scripts/prepare_data.py`](scripts/prepare_data.py).

Verify your install (environment, caches, tokenizers, and a 2-step CPU run):

```bash
uv run --locked --extra tuning --extra scoring python scripts/doctor.py --smoke
```

## Quick start

```bash
# Two CPU training steps of a tiny MDLM on Sudoku.
uv run --locked python main.py +experiment=smoke

# Inspect a composed config without running it.
uv run --locked python main.py +experiment=duo --cfg job

# Train MDLM on text8, then evaluate with a Ψ-sampler or random anchoring.
uv run --locked python main.py +experiment=mdlm task=battery/text8
uv run --locked python main.py mode=evaluate evaluation.checkpoint=/path/to/last.ckpt \
  inference/sampler=psi sampler.transition.schedule=rescale sampler.transition.eta=0.02
```

Without overrides, `main.py` trains MDLM on Sudoku-hard on GPU.

## Reproduce the Input Reliability study

The coding-theory study spans 84 cases across three sweeps (`input_reliability_discrete`, `input_reliability_continuous`, `input_reliability_hybrids`) with two-stage 64/256 Optuna confirmation (GP + multivariate TPE) at 128 NFE and MAUVE on TinyStories. See [`experiments/input-reliability/README.md`](experiments/input-reliability/README.md) for the full grid and Sudoku hint-ladder commands:

```bash
# 1. Expand a sweep into a manifest (no training).
uv run --locked --extra tuning --extra scoring python -m core.sweeps.prepare -m \
  +sweep=input_reliability_discrete \
  preparation.output=$SDDC_STORAGE_ROOT/plans/input-reliability-discrete
uv run --locked --extra tuning --extra scoring python -m core.sweeps.prepare collect \
  $SDDC_STORAGE_ROOT/plans/input-reliability-discrete

# 2. Validate the manifest and print NFE cost.
uv run --locked --extra tuning --extra scoring python -m core.sweeps.nested_tuning \
  $SDDC_STORAGE_ROOT/plans/input-reliability-discrete/manifest.json --check

# 3. Train and tune all cases on Ray.
uv run --locked --extra tuning --extra scoring python -m core.sweeps.nested_tuning \
  $SDDC_STORAGE_ROOT/plans/input-reliability-discrete/manifest.json \
  --output $SDDC_STORAGE_ROOT/runs/input-reliability-discrete \
  --address auto --case-concurrency 4
```

`SDDC_STORAGE_ROOT` (default `~/.cache/sddc`) stores plans, runs, data caches, and MAUVE reference caches. W&B logging stays off unless `WANDB_ENTITY` is set (`--extra tracking`).

## Repository layout

| Path | Contents |
| --- | --- |
| `core/` | Library: `algorithms`, `models`, `processes`, `noise_schedules`, `samplers`, `parameterizations`, `modifiers`, `tasks`, `evaluation`, `training`, `sweeps`, `tests` |
| `configs/` | Hydra groups (`information_path/`, `denoising_task/`, `inference/`, `modifiers/`, `training/`), presets (`experiment/`), and sweeps (`sweep/`); see [configs/README.md](configs/README.md) |
| `experiments/` | Reproducible sweeps, committed evaluation splits, and analysis scripts; see [experiments/README.md](experiments/README.md) |
| `docs/` | Documentation organized by Tutorial, How-to guides, Reference, and Explanation; start at [docs/index.md](docs/index.md) |
| `scripts/` | Data prep (`prepare_data.py`), install check (`doctor.py`), remote execution, Sudoku hint-ladder analysis, and compatibility-table generator |
| `main.py` | CLI entry point for training, evaluation, and sampling |

## Development

```bash
uv sync --locked --extra tuning --extra scoring --extra tracking --extra mazes
uv run --locked pytest -q core/tests
uv run --locked ruff check core main.py scripts experiments
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for ownership boundaries and [AGENTS.md](AGENTS.md) for agent playbooks.

## License

[Apache-2.0](LICENSE).
