"""Unit-embedding Gaussian likelihood correction before posterior normalization."""

import torch
from core.contracts import IncompatibleRecipeError
from .posterior import PosteriorParameterization


class GaussianPriorPosterior(PosteriorParameterization):
    """Adds ``alpha / sigma^2 * z^T e_v`` to the logits of every prediction.

    ``prior_view`` names the Gaussian view whose state, coefficients and codebook
    the algorithm supplies via ``adjust_logits``; the predictor never reaches
    into the model directly.
    """

    def __init__(self, output_prior=True, prior_view=0, **kwargs):
        super().__init__(**kwargs)
        self.output_prior = output_prior
        self.prior_view = prior_view

    def validate_views(self, views):
        if not self.output_prior:
            return
        if not 0 <= self.prior_view < len(views):
            raise IncompatibleRecipeError(
                f"GaussianPriorPosterior prior_view={self.prior_view} out of range "
                f"for {len(views)} views"
            )
        rep = views[self.prior_view].representation
        if not callable(getattr(rep, "codebook", None)):
            raise IncompatibleRecipeError(
                "GaussianPriorPosterior requires a view representation exposing codebook()"
            )
        spec = getattr(rep, "spec", None)
        if spec is not None and not spec.unit_normalized:
            raise IncompatibleRecipeError(
                "GaussianPriorPosterior requires a unit-normalized embedding representation"
            )

    def adjust_logits(self, logits, snapshots, detached_rows=None):
        if not self.output_prior:
            return logits.float()
        snapshot = snapshots[self.prior_view]
        path = snapshot.coefficients
        return self.corrected_logits(
            logits,
            snapshot.state,
            path.alpha,
            path.sigma,
            snapshot.representation.codebook(),
            detached_rows,
        )

    def _constrain(self, values, observed):
        # The Gaussian prior can yield large logits near the clean endpoint.
        # Fused log_softmax avoids cancellation in x - logsumexp(x).
        return self.constraints.condition(torch.log_softmax(values, dim=-1), observed)

    def corrected_logits(
        self, logits, state, alpha, sigma, embedding_table, detach_rows=None
    ):
        logits = logits.float()
        if not self.output_prior:
            return logits
        with torch.autocast(state.device.type, enabled=False):
            prior = state.float() @ embedding_table.float().T
            if detach_rows is not None:
                detached = state.float() @ embedding_table.detach().float().T
                prior = torch.where(detach_rows[:, None, None], detached, prior)
            scale = alpha.float() / sigma.float().square().clamp_min(1e-12)
            return logits + scale[:, None, None] * prior
