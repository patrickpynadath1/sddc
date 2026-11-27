"""Shared token-diffusion helpers, without sampling mathematics."""

from core.contracts import IncompatibleRecipeError, IncompatibleRecipeValueError
from core.objectives.cross_entropy import CrossEntropy
from core.objectives.weighting import ObjectiveContext

from .adaptive import validate_adaptive_feedback

# reduce_token_loss is re-exported for existing importers.
from .training_loss import reduce_token_loss  # noqa: F401


def keep_rate_objective(objective, prediction, state, tokens, time, keep, derivative):
    """Per-token loss on a keep-rate path.

    Cross-entropy reads the path from an ObjectiveContext (sigma = -log keep);
    every other discrete objective takes the state, keep rate and its derivative.
    """
    if isinstance(objective, CrossEntropy):
        context = ObjectiveContext(
            time=time, alpha=keep, sigma=-keep.clamp_min(1e-30).log()
        )
        return objective(prediction, tokens, context=context)
    return objective(prediction, state, tokens, keep[:, None], derivative[:, None])


def validate_discrete_recipe(model, predictor, schedule, prediction):
    """Shared constructor checks for discrete view-path recipes."""
    if prediction is None and getattr(model, "conditioning_adapter", None) is not None:
        raise IncompatibleRecipeValueError(
            "self-conditioning prediction is not yet integrated for this algorithm"
        )
    validate_adaptive_feedback(schedule, predictor)
    if getattr(schedule, "output_kind", None) != "keep_rate":
        raise IncompatibleRecipeError(
            "discrete diffusion requires a keep-rate noise schedule"
        )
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
    model.time.coordinate = "negative_log_keep"
    model.time.epsilon = None
    return model.bind_views([view])
