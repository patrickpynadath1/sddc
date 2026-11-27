"""Ancestral uniform sampling with matched plug-in or posterior transitions."""

import torch
from .discrete import DiscreteSampler
from core.parameterizations.plug_in import PlugInParameterization
from core.processes.uniform import UniformProcess
from core.processes.uniform_posterior import PosteriorUniformProcess
from core.parameterizations.posterior import PosteriorParameterization
from core.parameterizations.constraints import UnconstrainedPosterior
from . import requirements


def _single_process(algo):
    """The recipe's process: its own, or its only view's (one-view recipes)."""
    process = getattr(algo, "process", None)
    views = getattr(algo, "views", None)
    if process is None and views is not None and len(views) == 1:
        process = views[0].process
    return process


def validate_uniform_recipe(algo):
    process = _single_process(algo)
    posterior_process = isinstance(process, PosteriorUniformProcess)
    predictor = getattr(algo, "predictor", None)
    valid_predictor = (
        (
            isinstance(predictor, PosteriorParameterization)
            and isinstance(predictor.constraints, UnconstrainedPosterior)
            and predictor.mask_index is None
        )
        if posterior_process
        else isinstance(predictor, PlugInParameterization)
    )
    requirements.require(
        isinstance(process, UniformProcess) and valid_predictor,
        "uniform samplers require matching posterior/process or plug-in/process semantics",
    )
    return process


def initialize_uniform(algo, prompt_tokens, prompt_mask):
    process = validate_uniform_recipe(algo)
    if (
        prompt_tokens.ndim != 2
        or prompt_mask.shape != prompt_tokens.shape
        or not len(prompt_tokens)
    ):
        raise ValueError("expected matching nonempty [batch, length] prompts and masks")
    state = process.prior(prompt_tokens.shape, prompt_tokens.device)
    return torch.where(prompt_mask.bool(), prompt_tokens, state)


class UniformAncestralUpdate:
    prediction_feedback = True

    def __init__(
        self, steps=1024, epsilon=1e-3, final_denoise="ancestral", use_float64=True
    ):
        if not isinstance(steps, int) or steps <= 0 or not 0 < epsilon < 1:
            raise ValueError("positive steps and epsilon in (0,1) required")
        if final_denoise not in {"ancestral", "greedy", "none"}:
            raise ValueError("invalid final_denoise")
        self.steps, self.epsilon, self.final_denoise = steps, epsilon, final_denoise
        self.use_float64 = use_float64

    def _probabilities(self, prediction):
        return (prediction.double() if self.use_float64 else prediction.float()).exp()

    def initialize(self, algo, prompt_tokens, prompt_mask):
        return initialize_uniform(algo, prompt_tokens, prompt_mask)

    def update(self, algo, state, time, next_time, prompt_tokens, prompt_mask):
        keep, _ = algo.schedule(time.expand(len(state)))
        next_keep, _ = algo.schedule(next_time.expand(len(state)))
        prediction = algo.sampling_prediction(state, keep)
        state = algo.process.reverse(
            state, self._probabilities(prediction), keep, next_keep
        )
        return torch.where(prompt_mask.bool(), prompt_tokens, state), 1

    def finalize(self, algo, state, time, prompt_tokens, prompt_mask):
        if self.final_denoise == "none":
            return state, 0
        keep, _ = algo.schedule(time.expand(len(state)))
        if self.final_denoise == "greedy":
            state = algo.greedy_prediction(state, keep).argmax(-1)
        else:
            prediction = algo.sampling_prediction(state, keep)
            state = algo.process.reverse(
                state, self._probabilities(prediction), keep, torch.ones_like(keep)
            )
        return torch.where(prompt_mask.bool(), prompt_tokens, state), 1


class UniformAncestralSampler(DiscreteSampler):
    def __init__(
        self,
        steps=1024,
        epsilon=1e-3,
        final_denoise="ancestral",
        use_float64=True,
        *,
        update_rule=None,
        time_grid=None,
    ):
        self._custom = update_rule is not None or time_grid is not None
        rule = update_rule or UniformAncestralUpdate(
            steps, epsilon, final_denoise, use_float64
        )
        super().__init__(rule, steps, epsilon, time_grid)
        self.final_denoise, self.use_float64 = final_denoise, use_float64

    def composed(self):
        """The shared-loop preset that is bit-identical to this sampler."""
        return self._composed("float64" if self.use_float64 else "float32")

    def sample(self, algo, prompt_tokens, prompt_mask):
        validate_uniform_recipe(algo)
        # Posterior uniform diffusion runs on the hybrid (view) path.
        if hasattr(algo, "views"):
            return self.composed().sample(algo, prompt_tokens, prompt_mask)
        requirements.process_method(algo, "reverse", "uniform ancestral sampling", "uniform")
        return super().sample(algo, prompt_tokens, prompt_mask)
