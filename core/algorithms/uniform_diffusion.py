"""Uniform diffusion with normalized plug-in estimates of clean token weights.

One uniform view owned by the algorithm over a TokenInput network, with the
parameterization's plug-in pathway. The network reads -log(keep) (or zero time).
"""

from core.algorithms.adaptive import validate_adaptive_feedback
from core.algorithms.diffusion import DiffusionAlgorithm
from core.algorithms.discrete import keep_rate_objective
from core.algorithms.one_view import OneViewAlgorithm
from core.algorithms.views import DiffusionView
from core.modifiers.self_conditioning.prediction import PredictionCoordinator
from core.objectives.uniform import UniformDiffusionObjective
from core.parameterizations.plug_in import PlugInParameterization
from core.processes.uniform import UniformProcess
from core.representations.tokens import TokenRepresentation
from core.samplers.hybrid_updates import DiscretePosteriorUpdate


class UniformDiffusion(OneViewAlgorithm, DiffusionAlgorithm):
    prediction_pathway = "plugin"
    prediction_kind = "plug_in"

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
        time_conditioning=True,
    ):
        prediction = prediction if prediction is not None else PredictionCoordinator()
        validate_adaptive_feedback(schedule, predictor)
        if getattr(schedule, "output_kind", None) != "keep_rate":
            raise TypeError("discrete diffusion requires a keep-rate noise schedule")
        if not model.adaLN:
            raise ValueError(
                "this discrete method requires a time-conditioned model (adaLN=true)"
            )
        prediction.validate(model, predictor, training_pathway="training_plugin")
        if not isinstance(predictor, PlugInParameterization):
            raise TypeError("UniformDiffusion requires PlugInParameterization")
        if not isinstance(process, UniformProcess) or not isinstance(
            objective, UniformDiffusionObjective
        ):
            raise TypeError("UniformDiffusion requires a uniform process and objective")
        if (
            process.vocab_size != model.output_layer.linear.out_features
            or objective.vocab_size != process.vocab_size
        ):
            raise ValueError(
                "uniform model, process and objective vocabulary sizes must agree"
            )
        view = DiffusionView(
            process, schedule, TokenRepresentation(model.vocab_size), DiscretePosteriorUpdate()
        )
        model.time.coordinate = "negative_log_keep" if time_conditioning else "zero"
        if time_conditioning:
            model.time.epsilon = None
        super().__init__(
            model,
            predictor,
            time_sampler,
            objective,
            length=length,
            prediction=prediction,
            views=[view],
        )
        self.time_conditioning = time_conditioning

    def _objective(self, objective, prediction, tokens, step_context):
        snapshot = step_context.views[0]
        keep, derivative = snapshot.coefficients  # per-call CE: block-size mixtures
        return keep_rate_objective(
            objective, prediction, snapshot.state, tokens, step_context.time, keep, derivative
        )
