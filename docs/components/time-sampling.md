# Time sampling

Recipe context: [denoising task](../concepts/denoising-task.md).

Training-time sampling chooses which global times to train on. A noise schedule
then maps those times to corruption coefficients. Inference discretization belongs
to samplers; changing a training distribution does not automatically change the
generation grid or introduce an importance correction.

## Implementations

| `time_sampler` | Return / purpose |
| --- | --- |
| `antithetic` | UniformTimeSampler; bounded uniform draws, optionally stratified |
| `discrete` | Wraps a base sampler and rounds onto positive D3PM steps |
| `cdcd` | CDCDTimeSampler; learned monotone piecewise-linear inverse CDF (CDCD Appendix A) |
| `loss_derivative` | Fitted inverse-CDF training-time sampler, used by simplex and compatible view/insertion assemblies |
| `adaptive_allocation` | RePlaid reconstruction/diffusion allocation plus stratified times |
| `piecewise_importance` | Learned piecewise-constant importance density for adaptive-time views (REPLAiD hybrid) |

[UniformTimeSampler](../../core/time_sampling/uniform.py) draws in
`[epsilon,1)`, with `epsilon=1e-3` by default. Antithetic mode spreads draws across
uniform strata. `sample(count, device, ...)` accepts explicit global batch size,
rank/world size, and accumulation index/count. It partitions a global set into
`[world_size, accumulation_steps, local_batch]`; inconsistent divisibility or
partition indices raise. The trainer/algorithm supplies context; the sampler does
not inspect Lightning. Set `time_sampler.antithetic=false` for ordinary uniform
sampling under the same selector.

[DiscreteTimeSampler](../../core/time_sampling/discrete.py) maps a base time to
`min(floor(t*steps)+1,steps)/steps`. The grid contains positive times through one;
the objective and sampler step counts must describe the same D3PM construction.

## Adaptive distributions

[CDCDTimeSampler](../../core/time_sampling/cdcd.py) (`cdcd`, also available as a
per-view time map via `information_path/time_map=cdcd`) fits a monotone
piecewise-linear inverse CDF over time from detached per-example cross-entropy
observations using momentum-smoothed bin updates (CDCD Appendix A.1–A.4). It
defaults to `adaptive=false`; when enabled, observations are gathered across
distributed ranks during training only, and fitted buffers are checkpointed and
reused by inference grids.

[LossDerivativeTimeSampler](../../core/time_sampling/loss_derivative.py) defaults
to `adaptive=false`. When enabled, it collects detached masked losses, gathers
observations across ranks, bins them, interpolates the loss profile, and forms a
CDF from its nonnegative derivative. Warmup, buffer capacity, refit cadence, and
EMA are explicit settings. A flat or insufficiently observed profile leaves the
previous/uniform clock intact. This is a distribution over times, not a learned
corruption formula. It does not automatically importance-correct CE.

The simplex inference helper can use `linear`, `cosine`, or `adaptive` grids.
Adaptive inference requires an enabled, fitted training sampler and errors if it
is unavailable. The helper returns descending times with exact zero/one endpoints.
See [SimplexInferenceGrid](../../core/time_sampling/simplex_grid.py).

[AdaptiveTimeAllocation](../../core/time_sampling/adaptive_allocation.py) returns
`TimeAllocation(time, reconstruction_count)`. It estimates reconstruction and
diffusion standard deviations and allocates a leading reconstruction subset at
time zero. Remaining examples receive stratified diffusion times. The shared loss
accepts such draw objects (anything with `.time`) and passes them to the objective as
`ObjectiveContext.time_draw`; `GaussianELBO` accounts for subset sizes. The sampler
declares `min_batch = 2` (singleton batches are replicated) and observes the
objective's `reconstruction` and `diffusion` terms through `observe_terms`. Its EMA
statistics are checkpointed buffers.

### Learned importance density

[PiecewiseImportanceTimeSampler](../../core/time_sampling/importance.py)
(`piecewise_importance`) learns a piecewise-constant density over a local time,
mixed with a 1% uniform floor. Used with `algorithm.adaptive_time_views`, training
draws stratified float64 uniform times (`uniform`), the detached inverse CDF (the
sampler's call) gives the views' local time, and generation maps its uniform grid
the same way. `proposal_density(u)` reaches the objective as
`ObjectiveContext.time_density`; in training, `adaptation_loss` adds the zero-valued
score-function surrogate on the objective's per-row `estimate`, so the bin logits
learn to reduce the estimator's second moment and receive no loss-value gradient.
Validation adds nothing. The logits are ordinary parameters (optimizer groups, EMA,
DDP).

## Insertion-loss feedback

[Variable-length diffusion](../modifiers/variable-length.md) preserves the
loss-derivative sampler's observation hook. Select it with
`denoising_task/time_sampler=loss_derivative time_sampler.adaptive=true`.

By default, the sampler observes loss averaged over surviving target tokens;
fully deleted examples do not contribute token-only observations. Set
`variable_length.time_sampling_include_aux=true` to instead observe, per example,

```text
(surviving-token loss sum + weighted insertion-count loss
                         + weighted insertion-content loss)
/ original target-token count
```

This retains fully deleted examples, excludes examples without targets, and
uses the insertion objective's existing count/content weights. Feedback is
detached and updated only during training. The option does not change the
optimization objective, does not add importance weighting, and does not change
per-view adaptive noise-schedule feedback. Under block insertion, every block supplies an observation using its own loss
and original target count; all blocks are trained together. Blocks from one
example share the global time sampled for that example.

The insertion sampler still uses a fixed descending inference grid. Fitting a
training-time distribution does not enable adaptive insertion inference or
learn the structural survival schedule. Specialized allocation samplers such
as RePlaid's `adaptive_allocation` are not interchangeable with this tensor-time
interface.

## Extending

Keep sampling, observation updates, and corruption mapping separate. Document
whether the output is times alone or an allocation object and whether an objective
needs correction weights. Register fitted state, suppress observations during
validation/generation, and test distributed partitioning and checkpoint resume.
See [configs](../../configs/denoising_task/time_sampler/) and [objectives](objectives.md).
