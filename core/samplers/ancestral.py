"""Ancestral absorbing-state sampler backed by ComposedSampler."""

from .composed import ComposedSampler
from .policies import ReverseTransition, TokenSelection
from . import requirements


class AncestralSampler:
    def __init__(
        self,
        steps=180,
        epsilon=1e-5,
        final_denoise="greedy",
        *,
        greedy_clean_estimate=False,
    ):
        if steps <= 0 or not 0 < epsilon < 1:
            raise ValueError("positive steps and epsilon in (0, 1) required")
        if final_denoise not in {"greedy", "ancestral"}:
            raise ValueError("final_denoise must be greedy or ancestral")
        self.steps, self.epsilon, self.final_denoise = steps, epsilon, final_denoise
        self.greedy_clean_estimate = bool(greedy_clean_estimate)

    def composed(self):
        """The shared-loop preset backing this sampler."""
        ancestral = self.final_denoise == "ancestral"
        clean = "greedy" if self.greedy_clean_estimate else "sampling"
        return ComposedSampler(
            self.steps,
            self.epsilon,
            tokens=TokenSelection("posterior"),
            transition=ReverseTransition(),
            final_denoise="reverse" if ancestral else "greedy",
            final_prediction="sampling" if ancestral else "greedy",
            precision="float64",
            transition_prediction=clean,
        )

    def steps_for_nfe(self, nfe):
        return self.composed().steps_for_nfe(nfe)

    def sample(self, algo, prompt_tokens, prompt_mask):
        from core.parameterizations.score import AbsorbingScoreParameterization

        requirements.require(
            not isinstance(
                getattr(algo, "predictor", None), AbsorbingScoreParameterization
            ),
            "ancestral sampling requires a token probability predictor; "
            "SEDD log scores need inference/sampler=analytic",
        )
        requirements.process_method(algo, "reverse", "ancestral sampling", "discrete")
        requirements.views(algo, "ancestral sampling")
        return self.composed().sample(algo, prompt_tokens, prompt_mask)
