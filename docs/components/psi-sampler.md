# Ψ-samplers

Reference for `core/samplers/psi.py` (`PsiTransition`, `KappaSchedule`, `LoopTimeWarp`), implementing Eq. 12 and Suppl. A.4–A.5 of *The Diffusion Duality, Chapter II: Ψ-Samplers and Efficient Curriculum* (arXiv:2602.21185) as a `ComposedSampler` transition policy.

## Transition rule

At step $t \to s$, each generated position independently takes the view's native reverse update with probability $\kappa_t$, and otherwise re-noises the predicted clean token $\hat{x}_\theta$ through `view.process.corrupt_state`:

$$\Psi_{s\mid t} = \kappa_t \cdot (\text{native reverse } z_t \to z_s) + (1 - \kappa_t) \cdot q_s(z_s \mid \hat{x}_\theta)$$

- **Hybrids:** All views share one $\kappa_t$, one $\hat{x}_\theta$ (`clean: sample` or `greedy`), and one per-position branch mask.
- **Exact limits:** $\kappa_t = 1$ (`eta: 0`) matches the native sampler bit-for-bit; $\kappa_t = 0$ (`schedule: constant`, `eta: 1`) matches `ForwardResamplingSampler` bit-for-bit.
- **Constraints:** Requires `commitment=none` and a forward `corrupt_state` kernel in every view.
- **NFE:** One network call per step plus one terminal decode call (`steps_for_nfe` matches the native sampler).

## Schedules (`sampler.transition.schedule`)

$\kappa_t = 1 - \sigma_t / (1 - \alpha_s)$, with $\sigma_t^{\max} = \min\{1, (1 - \alpha_s) / \alpha_t\}$ ($\sigma_t^{\max} = 1$ when $\alpha_t = 0$).

| `schedule` | Rule | Extra parameters |
| --- | --- | --- |
| `rescale` | $\sigma_t = \eta \sigma_t^{\max}$ | `eta` |
| `cap` | $\sigma_t = \min\{\eta, \sigma_t^{\max}\}$ | `eta` |
| `loop` | $\sigma_t = \eta$ on the hold plateau ($\alpha_s = \alpha_t$), $0$ elsewhere | `eta`, `t_on`, `t_off`, `alpha_on` |
| `constant` | $\kappa_t = 1 - \eta$ at every step | `eta` |

With `schedule=loop`, `LoopTimeWarp` reshapes the time grid so $\alpha(t)$ rises linearly from $0$ to `alpha_on` on $(t_{\text{on}}, 1]$, holds at `alpha_on` on $[t_{\text{off}}, t_{\text{on}}]$, and rises linearly to $1$ on $[0, t_{\text{off}})$.

## Clocks (`sampler.transition.clock`)

| `clock` | Definition of $\alpha_t$ | Valid recipes |
| --- | --- | --- |
| `controller` (default) | $1 - t$ on the sampler grid | Any posterior or plug-in uniform diffusion recipe |
| `corruption` | Reference view's own `keep_rate` (first discrete view, else first view) | Any posterior or plug-in uniform diffusion recipe |
| `log_snr` | $\operatorname{sigmoid}(\text{log-SNR}) = \alpha^2 / (\alpha^2 + \sigma^2)$ of the first `GaussianProcess` view | Recipes with a `GaussianProcess` view |

## Configs and CLI

- Sampler configs: `configs/inference/sampler/psi.yaml`, `configs/inference/sampler/uniform_psi.yaml`.
- Tuning policies: `configs/inference/inference_policies/psi.yaml`, `psi_corruption.yaml`, `uniform_psi.yaml`.
- Nucleus filtering uses `algorithm.predictor.top_p`.

```bash
uv run --locked python main.py +experiment=mdlm inference/sampler=psi \
  sampler.transition.schedule=rescale sampler.transition.eta=0.02 algorithm.predictor.top_p=0.9

uv run --locked python main.py +experiment=duo inference/sampler=uniform_psi
```

Tests: `core/tests/test_psi_sampler.py`.
