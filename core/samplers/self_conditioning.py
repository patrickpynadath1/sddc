"""Apply fresh two-pass self-conditioning to a sampler with trajectory sessions."""
import copy
from contextlib import nullcontext
from dataclasses import replace

import torch
from torch.nn import functional as F

from core.modifiers.self_conditioning.session import PredictionSession
from core.modifiers.self_conditioning.prediction import TrajectoryState


class BootstrapSession(PredictionSession):
    def __init__(self, algorithm, prompt_tokens=None, prompt_mask=None):
        super().__init__(algorithm)
        self.prompt_tokens = prompt_tokens
        self.prompt_mask = prompt_mask
        self.calls = 0

    def _clean_prompt_feedback(self, conditioning):
        mask = self.prompt_mask.bool()
        if not mask.any():
            return conditioning
        tokens = torch.where(mask, self.prompt_tokens, 0)
        if callable(getattr(self.algorithm, "prediction_mean", None)):
            model = getattr(self.algorithm, "model", None)
            width = getattr(model, "output_width", getattr(model, "vocab_size", None))
            if width is not None:
                clean = self.algorithm.prediction_mean(
                    F.one_hot(tokens, width).float()
                )
                return torch.where(mask[..., None], clean.to(conditioning), conditioning)
        clean = self.representation.encode(tokens)
        return torch.where(mask[..., None], clean.to(conditioning), conditioning)

    def _predict(self, method, *args, **kwargs):
        # Every field evaluation bootstraps at its own state, including Heun stages.
        self.state = TrajectoryState()
        call = getattr(self.algorithm, method)
        call(*args, trajectory=self.state, **kwargs)
        self.calls += 1
        if (
            self.prompt_mask is not None
            and self.state.conditioning is not None
            and self.prediction.source == "posterior_mean"
        ):
            self.state.conditioning = self._clean_prompt_feedback(
                self.state.conditioning
            )
        result = call(*args, trajectory=self.state, **kwargs)
        self.calls += 1
        return result

    def sampling_prediction(self, *args, **kwargs):
        return self._predict("sampling_prediction", *args, **kwargs)

    def greedy_prediction(self, *args, **kwargs):
        return self._predict("greedy_prediction", *args, **kwargs)

    def step(self):
        return nullcontext()


class BootstrapSelfConditioningSampler:
    """Wrap a one-call-per-prediction sampler; charge both bootstrap forwards."""
    def __init__(self, sampler, steps=32):
        self.sampler, self.steps = sampler, steps

    def steps_for_nfe(self, nfe):
        from .requirements import integer_nfe
        budget = integer_nfe(nfe) // 2
        if budget < 3:
            raise ValueError("bootstrap sampling requires at least six NFE")
        return getattr(self.sampler, "steps_for_nfe", lambda n: n - 1)(budget)

    def sample(self, algo, prompt_tokens, prompt_mask):
        from core.contracts import IncompatibleRecipeValueError

        if not getattr(getattr(algo, "prediction", None), "enabled", False):
            raise IncompatibleRecipeValueError("bootstrap requires a trained self-conditioning input")
        # Never wrap the native sampler's own two-pass mode.
        if getattr(self.sampler, "self_conditioning_mode", "previous") == "bootstrap":
            raise IncompatibleRecipeValueError("nested bootstrap sampling would double-count calls")
        session = BootstrapSession(algo, prompt_tokens, prompt_mask)
        sampler = copy.copy(self.sampler)
        sampler.steps = self.steps
        from .loop import LinearTimeGrid
        if isinstance(getattr(sampler, "time_grid", None), LinearTimeGrid):
            sampler.time_grid = replace(sampler.time_grid, steps=self.steps)
        tokens, info = sampler.sample(session, prompt_tokens, prompt_mask)
        if session.calls == 0 and info.get("nfe", 0) > 0:
            raise TypeError(
                f"{type(self.sampler).__name__} did not route predictions through BootstrapSession"
            )
        info = dict(info)
        inner_nfe = info.get("nfe", 0)
        info["nfe"] = session.calls
        if "nfe_per_sample" in info:
            scale = (session.calls / inner_nfe) if inner_nfe else 1
            info["nfe_per_sample"] = [int(round(scale * value)) for value in info["nfe_per_sample"]]
        info["self_conditioning_mode"] = "bootstrap"
        return tokens, info
