"""Ancestral uniform sampling with matched plug-in or posterior transitions."""

import torch

from core.parameterizations.constraints import UnconstrainedPosterior
from core.parameterizations.plug_in import PlugInParameterization
from core.parameterizations.posterior import PosteriorParameterization
from core.processes.uniform import UniformProcess
from core.processes.uniform_posterior import PosteriorUniformProcess
from .composed import ComposedSampler
from .policies import ReverseTransition, TokenSelection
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


class UniformAncestralSampler:
    def __init__(
        self,
        steps=1024,
        epsilon=1e-3,
        final_denoise="ancestral",
        use_float64=True,
    ):
        if not isinstance(steps, int) or isinstance(steps, bool) or steps <= 0 or not 0 < epsilon < 1:
            raise ValueError("positive steps and epsilon in (0,1) required")
        if final_denoise not in {"ancestral", "greedy"}:
            raise ValueError("final_denoise must be ancestral or greedy")
        self.steps, self.epsilon = steps, epsilon
        self.final_denoise, self.use_float64 = final_denoise, use_float64

    def composed(self):
        """The shared-loop preset backing this sampler."""
        ancestral = self.final_denoise == "ancestral"
        return ComposedSampler(
            self.steps,
            self.epsilon,
            tokens=TokenSelection("posterior"),
            transition=ReverseTransition(),
            final_denoise="reverse" if ancestral else "greedy",
            final_prediction="sampling" if ancestral else "greedy",
            precision="float64" if self.use_float64 else "float32",
        )

    def steps_for_nfe(self, nfe):
        return self.composed().steps_for_nfe(nfe)

    def sample(self, algo, prompt_tokens, prompt_mask):
        validate_uniform_recipe(algo)
        requirements.views(algo, "uniform ancestral sampling")
        return self.composed().sample(algo, prompt_tokens, prompt_mask)
