"""Model input slot: a continuous view plus the clean context its token view reveals.

Select it as ``denoising_task/model/input@model.input: revealed_context``. The
algorithm owns the two views (a continuous content view, then an absorbing token
view) and extracts the revealed clean context via ``prepare_states(states, views)``;
this slot owns only the neural input projection and clean-context projection.
"""

import torch
from torch import nn


class RevealedContextInput(nn.Module):
    state_kind = "views"

    def __init__(self, continuous, hidden_size, state_dim, context_scale=1.0):
        super().__init__()
        from .inputs import _build_slot

        if state_dim is None:
            raise ValueError("revealed context requires state_dim")
        self.state_dim = int(state_dim)
        self.continuous = _build_slot(
            continuous, state_dim=self.state_dim, hidden_size=hidden_size
        )
        self.context_projection = nn.Linear(self.state_dim, hidden_size, bias=False)
        self.context_scale = (
            self.state_dim**0.5
            if context_scale == "unit_embedding"
            else float(context_scale)
        )

    def validate_views(self, views):
        if len(views) != 2:
            raise ValueError("revealed context needs a continuous view and a token view")
        if not callable(getattr(views[1].process, "observed_tokens", None)):
            raise TypeError("the second view must reveal tokens (an absorbing process)")
        dimension = views[0].representation.spec.dimension
        if dimension != self.state_dim:
            raise ValueError(
                "model state_dim must match the continuous view's dimension"
            )

    @staticmethod
    def prepare_states(states, views):
        """Extract clean embeddings at positions revealed by the absorbing view."""
        tokens, known = views[1].process.observed_tokens(states[1])
        clean = views[0].representation.encode(torch.where(known, tokens, 0))
        context = torch.where(known[..., None], clean, 0.0)
        return (states[0], context)

    def forward(self, states, points):
        continuous_state, context = states
        return self.continuous(continuous_state, points[0]) + self.context_projection(
            context * self.context_scale
        )
