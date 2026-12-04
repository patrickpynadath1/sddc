# MAUVE

Reference for `core/evaluation/mauve.py` (`MauveFeaturizer`, `MauveScorer`), computing MAUVE (Pillutla et al., 2021) between generated continuations and prompt-matched references. Higher is better (`1.0` means identical cluster histograms).

## Estimator

1. **Featurization (`MauveFeaturizer`):** Encodes `prompt + continuation` with a frozen causal LM and takes the final-layer hidden state of the last token (`dtype: float32`, pinned Hugging Face revision). Sequences longer than the LM context are left-truncated so the final token is preserved. For `.bin`-only checkpoints (such as `roneneldan/TinyStories-33M`), weights load via `torch.load(..., weights_only=True)`.
2. **Reference deduplication and caching:** Distinct references are deduplicated by example index (so pooled seeds compare $K \cdot N$ generations against $N$ references) and cached under `cache_dir` (default: `$SDDC_STORAGE_ROOT/mauve_cache`).
3. **Quantization and frontier (`mauve_values`):** Follows `mauve-text` 0.4.0 defaults using `scikit-learn`:
   - Sort rows canonically for order invariance, L2-normalize, fit PCA on the union, and retain components explaining `pca_variance` (`0.9`).
   - Run Lloyd k-means (`num_buckets`, `init="random"`, `kmeans_n_init=5`, `kmeans_max_iter=500`, `tol=0.0`, seed `seed + j + 2`).
   - Compute the 25-point divergence frontier with `scaling_factor=5` and integrate symmetrically.
   - If `kmeans_seeds > 1`, repeat k-means for `seed .. seed + kmeans_seeds - 1` on the same PCA projection and report the mean (`mauve`), per-seed list (`mauve_kmeans_values`), and sample SD (`mauve_kmeans_sd`).
   - `num_buckets: auto` uses `max(2, round(min(n_p, n_q) / 10))`. Fix `num_buckets` explicitly when tuning so trials share the same quantization resolution.

## TinyStories configuration

Enable with `+task/mauve=tinystories_33m task.primary_metric=mauve` (config: `configs/task/mauve/tinystories_33m.yaml`). Set `task.mauve_gpt2_large` for an additional reported-only cross-check on `gpt2-large`.

| Output field | Meaning |
| --- | --- |
| `mauve` | Mean MAUVE across `kmeans_seeds` |
| `mauve_kmeans_values`, `mauve_kmeans_sd` | Per-seed scores and sample standard deviation |
| `mauve_interval` | Paired-prompt percentile bootstrap interval when `bootstrap > 0` |
| `mauve_signature` | Featurizer provenance, estimator settings, `num_buckets_used`, sample counts |
| `mauve_gpt2_large*` | Same fields for `task.mauve_gpt2_large` when configured |

To pool multiple generation seeds into one sample during nested tuning, set `score.pool_seeds: true` in the evaluation spec.

Tests: `core/tests/test_mauve.py`.
