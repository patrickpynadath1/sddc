"""Uniform diffusion with normalized plug-in estimates of clean token weights.

One uniform view bound to the configured token network's embedding table, with the
parameterization's plug-in pathway. The network reads -log(keep) (or zero time).
"""


from core.algorithms.adaptive import validate_adaptive_feedback
from core.algorithms.discrete import keep_rate_objective
from core.modifiers.hybrid.one_view import OneViewAlgorithm
from core.modifiers.hybrid.training import HybridDiffusion
from core.modifiers.hybrid.views import DiffusionView
from core.modifiers.self_conditioning.prediction import PredictionCoordinator
from core.objectives.uniform import UniformDiffusionObjective
from core.parameterizations.plug_in import PlugInParameterization
from core.processes.uniform import UniformProcess
from core.representations.noisy_inputs import TokenRepresentation
from core.samplers.hybrid_updates import DiscretePosteriorUpdate


class UniformDiffusion(OneViewAlgorithm, HybridDiffusion):
    prediction_pathway = "plugin"
    prediction_kind = "plug_in"
    # The token view's input map; Duo swaps in one that also embeds soft states.
    representation_type = TokenRepresentation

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
        table = model.token_table
        representation = self.representation_type(*table.shape, embedding=table)
        view = DiffusionView(process, schedule, representation, DiscretePosteriorUpdate())
        model.time.coordinate = "negative_log_keep" if time_conditioning else "zero"
        if time_conditioning:
            model.time.epsilon = None
        network = model.bind_views([view], fp32_clean_embedding=True)
        super().__init__(
            network, predictor, time_sampler, objective, length=length, prediction=prediction
        )
        self.time_conditioning = time_conditioning

    def _objective(self, objective, prediction, tokens, step_context):
        snapshot = step_context.views[0]
        keep, derivative = snapshot.coefficients  # per-call CE: block-size mixtures
        return keep_rate_objective(
            objective, prediction, snapshot.state, tokens, step_context.time, keep, derivative
        )
