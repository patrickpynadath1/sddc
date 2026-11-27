"""Shared token-diffusion training lifecycle, without sampling mathematics."""

from core.objectives.cross_entropy import CrossEntropy
from core.objectives.weighting import ObjectiveContext

from .adaptive import validate_adaptive_feedback
# reduce_token_loss is re-exported for existing importers.
from .training_loss import finish_training_loss, reduce_token_loss  # noqa: F401

import torch
from torch import nn


def keep_rate_objective(objective, prediction, state, tokens, time, keep, derivative):
    """Per-token loss on a keep-rate path.

    Cross-entropy reads the path from an ObjectiveContext (sigma = -log keep);
    every other discrete objective takes the state, keep rate and its derivative.
    """
    if isinstance(objective, CrossEntropy):
        context = ObjectiveContext(time=time, alpha=keep, sigma=-keep.clamp_min(1e-30).log())
        return objective(prediction, tokens, context=context)
    return objective(prediction, state, tokens, keep[:, None], derivative[:, None])


class DiscreteDiffusion(nn.Module):
    def __init__(
        self,
        model,
        predictor,
        process,
        schedule,
        time_sampler,
        objective,
        length=180,
        prediction=None,
    ):
        super().__init__()
        self.model, self.predictor, self.process = model, predictor, process
        self.schedule, self.time_sampler, self.objective = (
            schedule,
            time_sampler,
            objective,
        )
        self.length = length
        self.prediction = prediction
        if (
            prediction is None
            and getattr(model, "conditioning_adapter", None) is not None
        ):
            raise ValueError(
                "self-conditioning prediction is not yet integrated for this algorithm"
            )
        validate_adaptive_feedback(schedule, predictor)
        if getattr(schedule, "output_kind", None) != "keep_rate":
            raise TypeError("discrete diffusion requires a keep-rate noise schedule")
        if not model.adaLN:
            raise ValueError(
                "this discrete method requires a time-conditioned model (adaLN=true)"
            )

    def model_logits(self, state, keep):
        return self.model(state, -keep.clamp_min(torch.finfo(keep.dtype).tiny).log())

    def loss(
        self,
        tokens,
        loss_mask,
        corruption_mask=None,
        *,
        step=0,
        training=False,
        time_sampler=None,
        objective=None,
        pure_noise=False,
        **time_context,
    ):
        time_sampler = self.time_sampler if time_sampler is None else time_sampler
        objective = self.objective if objective is None else objective
        if corruption_mask is None:
            corruption_mask = loss_mask
        times = time_sampler.sample(len(tokens), tokens.device, **time_context)
        keep, derivative = self.schedule(times)
        if pure_noise:
            if not isinstance(objective, CrossEntropy):
                raise ValueError("pure-noise discrete training requires a CE objective")
            keep = torch.zeros_like(keep)
        state = self.process.corrupt(tokens, keep, corruption_mask)
        prediction = self.training_prediction(state, keep)
        per_token = keep_rate_objective(objective, prediction, state, tokens, times, keep, derivative)
        return finish_training_loss(
            per_token,
            loss_mask,
            tokens=tokens,
            prediction=prediction,
            step=step,
            training=training,
            time_sampler=time_sampler,
            sampler_time=times,
            schedule=self.schedule,
            schedule_time=times,
        )

    @torch.no_grad()
    def generate(self, sampler, prompt_tokens, prompt_mask):
        was_training = self.training
        self.eval()
        try:
            return sampler.sample(self, prompt_tokens, prompt_mask)
        finally:
            self.train(was_training)


def validate_discrete_recipe(model, predictor, schedule, prediction):
    """``DiscreteDiffusion``'s constructor checks, for its view-path recipes."""
    from core.contracts import IncompatibleRecipeError, IncompatibleRecipeValueError

    if prediction is None and getattr(model, "conditioning_adapter", None) is not None:
        raise IncompatibleRecipeValueError(
            "self-conditioning prediction is not yet integrated for this algorithm"
        )
    validate_adaptive_feedback(schedule, predictor)
    if getattr(schedule, "output_kind", None) != "keep_rate":
        raise IncompatibleRecipeError("discrete diffusion requires a keep-rate noise schedule")
    if not model.adaLN:
        raise IncompatibleRecipeValueError(
            "this discrete method requires a time-conditioned model (adaLN=true)"
        )


def absorbing_token_network(model, process, schedule, update):
    """One absorbing token view bound to ``model``'s embedding table, conditioned
    on ``-log(keep)`` (keep clamped at the dtype's smallest normal)."""
    from core.modifiers.hybrid.views import DiffusionView
    from core.representations.noisy_inputs import TokenRepresentation

    table = model.token_table
    representation = TokenRepresentation(*table.shape, embedding=table)
    view = DiffusionView(process, schedule, representation, update)
    model.time.coordinate = "negative_log_keep_exact"
    return model.bind_views([view])
