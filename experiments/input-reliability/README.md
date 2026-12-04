# Input Reliability Study

Reproducible sweeps for [Beyond Discrete vs. Continuous: Input Reliability in Diffusion Language Models](https://patrickpynadath1.github.io/blog/beyond-discrete-vs-continuous/).

## Study grid (84 cases)

All cases share an 8-block DiT (`hidden_size=512`, `n_heads=8`, `dropout=0.1`), 20,000 steps, batch size 256, AdamW at `3e-4` with 2,500 linear warmup steps, EMA decay `0.9999`, and 90% expected-embedding self-conditioning when enabled. Embedding-space corruptions (`gaussian`, `spherical`, `spherical_vmf`) use 512-dimensional embeddings.

| Sweep | Recipes | Schedule | Samplers (128 NFE) | Cases (×2 SC ×3 tasks) |
| --- | --- | --- | --- | --- |
| `+sweep=input_reliability_discrete` | `masked`, `uniform` (posterior) | Uniform time | 8 (`native`, `native_greedy`, `eb_greedy`, `eb_churn`, `renoising`, `renoising_greedy`, `psi`, `psi_corruption`) | 12 |
| `+sweep=input_reliability_continuous` | `gaussian`, `simplex`, `spherical`, `spherical_vmf` | CDCD | 10 (8 above + `anchor_native`, `anchor_renoising`) | 24 |
| `+sweep=input_reliability_hybrids` | `{masked, uniform}` × `{gaussian, simplex, spherical, spherical_vmf}` | CDCD | 8 (same as discrete) | 48 |

## Evaluation protocol

Committed splits live in `experiments/input-reliability/evaluation/`:

- **Sudoku (`sudoku_hard.json`):** exact-solve accuracy (`accuracy` / `exact`); 976 test puzzles.
- **text8 (`text8.json`):** mean distinct valid words of ≥ 5 letters (`generated/by_min_length/5/aggregate/mean_per_sample/unique_valid`); 2,048 test samples.
- **TinyStories (`tinystories-bpe-10000.json`):** MAUVE on `roneneldan/TinyStories-33M` features (`pool_seeds: true`, `kmeans_seeds: 5`, buckets `13 / 26 / 205` for stage 1 / stage 2 / test), plus reported-only `gpt2-large` MAUVE on test; 2,048 test prompts.

Every case runs two-stage Optuna selection at 128 NFE: Stage 1 screens trials on 64 validation prompts × 2 seeds; Stage 2 confirms each policy's top 3 settings on 256 disjoint validation prompts × 1 fresh seed. `native`, `eb_greedy`, `renoising`, and `eb_churn` use `GPSampler`; `psi`, `psi_corruption`, `anchor_native`, and `anchor_renoising` use multivariate `TPESampler`. Only the overall stage-2 winner is evaluated on the test split.

## Run a sweep

Prepare `text8` and `tinystories` caches once with `scripts/prepare_data.py` before running. Then expand, validate, and execute any arm:

```bash
# 1. Expand cases into a manifest (no training).
uv run --locked --extra tuning --extra scoring python -m core.sweeps.prepare -m \
  +sweep=input_reliability_discrete \
  preparation.output=$SDDC_STORAGE_ROOT/plans/input-reliability-discrete
uv run --locked --extra tuning --extra scoring python -m core.sweeps.prepare collect \
  $SDDC_STORAGE_ROOT/plans/input-reliability-discrete

# 2. Validate the manifest and inspect NFE cost.
uv run --locked --extra tuning --extra scoring python -m core.sweeps.nested_tuning \
  $SDDC_STORAGE_ROOT/plans/input-reliability-discrete/manifest.json --check

# 3. Train and tune on Ray.
uv run --locked --extra tuning --extra scoring python -m core.sweeps.nested_tuning \
  $SDDC_STORAGE_ROOT/plans/input-reliability-discrete/manifest.json \
  --output $SDDC_STORAGE_ROOT/runs/input-reliability-discrete \
  --address auto --case-concurrency 4

# 4. Compare results against the published numbers in expected.csv.
uv run --locked python experiments/input-reliability/analyze.py \
  $SDDC_STORAGE_ROOT/runs/input-reliability-discrete \
  $SDDC_STORAGE_ROOT/runs/input-reliability-continuous \
  $SDDC_STORAGE_ROOT/runs/input-reliability-hybrids \
  --output $SDDC_STORAGE_ROOT/runs/input-reliability-analysis
```

Repeat steps 1–3 with `+sweep=input_reliability_continuous` and `+sweep=input_reliability_hybrids`. Published test scores, stage-2 validation scores, winning policies, untuned native baselines, and pure-continuous anchoring scores for all 84 cells live in [expected.csv](expected.csv).

## Sudoku hint ladder

To evaluate trained Sudoku checkpoints as clues are removed from 100% down to 0% (empty board), use the analysis scripts in `scripts/analysis/`:

```bash
# Peeling-decoder baseline on the 32 weakened validation puzzles:
uv run --locked python scripts/analysis/sudoku_peeling.py

# List, run, and summarize checkpoint evaluations from a spec JSON:
uv run --locked python scripts/analysis/sudoku_hint_ladder.py jobs SPEC.json OUT_DIR
uv run --locked python scripts/analysis/sudoku_hint_ladder.py run SPEC.json OUT_DIR JOB_ID
uv run --locked python scripts/analysis/sudoku_hint_ladder.py summary OUT_DIR
uv run --locked python scripts/analysis/sudoku_ladder_report.py OUT_DIR/summary.json SPEC.json
```

## Learned CDCD clock diagnostics

To inspect the learned CDCD clocks (`t = clock(u)`, loss linearity in `u`, and nearest-codeword corruption along `u`) on trained continuous or hybrid checkpoints, use `scripts/analysis/cdcd_schedule_report.py` (`schedule_case`) and `scripts/analysis/cdcd_corruption_report.py` (`corruption_case`).
