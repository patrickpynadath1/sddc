"""MDLM: absorbing (masked) diffusion trained as clean-token posterior prediction.

One absorbing view owned by the algorithm over a TokenInput network. With
``time_conditioning`` the network reads -log(keep) (keep clamped at the dtype's
smallest normal); otherwise a zero time input, keeping any AdaLN modulation.
"""

from core.algorithms.diffusion import DiffusionAlgorithm
from core.algorithms.one_view import OneViewAlgorithm
from core.algorithms.views import DiffusionView
from core.representations.tokens import TokenRepresentation
from core.samplers.hybrid_updates import DiscretePosteriorUpdate


class MDLM(OneViewAlgorithm, DiffusionAlgorithm):
    def __init__(
        self,
        model,
        predictor,
        process,
        schedule,
        time_sampler,
        objective,
        length=180,
        time_conditioning=False,
        prediction=None,
    ):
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
