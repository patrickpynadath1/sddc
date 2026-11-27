"""Pure neural input slots for ModularDiT (no DiffusionView ownership).

Each slot maps corrupted states (and path points) to hidden vectors of size
``hidden_size`` and maps clean token posteriors to clean hidden vectors given
the corresponding view's representation.
"""

from collections.abc import Mapping

import torch
from torch import nn
from torch.nn import functional as F

from .gaussian_conditioning import INPUT_PRECONDITIONING, resolve_choice
from .layers import EmbeddingLayer


def _path(point):
    """(alpha, sigma) of a Gaussian-style point, as float32 vectors."""
    coefficients = point.coefficients
    return coefficients.alpha.float(), coefficients.sigma.float()


def _build_slot(factory, **dims):
    """Call a Hydra partial (or class) with the dimensions it accepts."""
    import inspect

    if isinstance(factory, nn.Module):
        return factory
    target = getattr(factory, "func", factory)
    accepted = inspect.signature(target).parameters
    given = getattr(factory, "keywords", {})
    return factory(**{k: v for k, v in dims.items() if k in accepted and k not in given})


class TokenInput(nn.Module):
    """Token ids (or a [B, L, V] logit state, via softmax) -> embeddings."""

    state_kind = "tokens"

    def __init__(self, vocab_size, hidden_size, scale=1.0, normalize=False):
        super().__init__()
        self.embedding = EmbeddingLayer(hidden_size, vocab_size)
        self.scale = float(scale)
        self.normalize = bool(normalize)

    @property
    def table(self):
        return self.embedding.embedding

    def _table(self):
        return F.normalize(self.table, dim=-1) if self.normalize else self.table

    def forward(self, state, point):
        del point
        if not self.normalize and self.scale == 1.0:
            return self.embedding(state)
        table = self._table()
        if state.ndim == 2:
            return F.embedding(state, table) * self.scale
        assert state.ndim == 3
        return (
            torch.einsum(
                "blv,ve->ble",
                F.softmax(state, dim=-1).float(),
                table.float(),
            ).to(state.dtype)
            * self.scale
        )

    def clean_embedding(self, probabilities, representation=None):
        del representation
        table = self._table()
        if probabilities.shape[-1] > len(table):
            raise ValueError("posterior vocabulary exceeds token table vocabulary")
        with torch.autocast(probabilities.device.type, enabled=False):
            return (
                probabilities.float() @ table[: probabilities.shape[-1]].float()
            ) * self.scale


class SimplexInput(TokenInput):
    """Simplex log-states: expected embedding, or the argmax token's."""

    state_kind = "simplex"

    def __init__(
        self,
        vocab_size,
        hidden_size,
        mode="expectation",
        precision="legacy",
        chunk_size=0,
        scale=1.0,
        normalize=False,
    ):
        super().__init__(vocab_size, hidden_size, scale=scale, normalize=normalize)
        if mode not in {"expectation", "argmax"}:
            raise ValueError("simplex input mode must be expectation or argmax")
        self.mode, self.precision, self.chunk_size = mode, precision, chunk_size

    def forward(self, state, point):
        del point
        table = self._table()
        if self.mode == "argmax":
            return (
                F.embedding(state.argmax(-1), table).masked_fill(
                    ~torch.isfinite(state).any(-1)[..., None], 0
                )
                * self.scale
            )
        from .simplex_projection import simplex_projection

        return (
            simplex_projection(state, table, self.precision, self.chunk_size)
            * self.scale
        )


class LinearInput(nn.Module):
    """Continuous state -> optional path preconditioning -> linear projection."""

    state_kind = "continuous"

    def __init__(
        self, state_dim, hidden_size, bias=True, preconditioning="none", scale=1.0
    ):
        super().__init__()
        resolve_choice(INPUT_PRECONDITIONING, preconditioning, "preconditioning")
        self.state_dim = int(state_dim)
        self.preconditioning = preconditioning
        self.scale = float(scale)
        self.projection = nn.Linear(self.state_dim, hidden_size, bias=bool(bias))

    def precondition(self, hidden, point):
        if self.preconditioning == "none" or not hasattr(point.coefficients, "sigma"):
            return hidden
        alpha, sigma = _path(point)
        return INPUT_PRECONDITIONING[self.preconditioning](hidden, alpha, sigma)

    def forward(self, state, point):
        value = self.precondition(state.float(), point)
        return self.projection(value.to(self.projection.weight)) * self.scale

    def clean_embedding(self, probabilities, representation=None):
        if representation is None:
            raise ValueError("LinearInput.clean_embedding requires a representation")
        mean = representation.posterior_mean(probabilities)
        return self.projection(mean.to(self.projection.weight)) * self.scale


class EmbeddedProjectionInput(LinearInput):
    """State @ normalized learned embedding -> preconditioning -> projection."""

    def __init__(
        self,
        state_dim,
        hidden_size,
        input_dim=None,
        preconditioning="gaussian",
        bias=True,
        scale=1.0,
    ):
        nn.Module.__init__(self)
        resolve_choice(INPUT_PRECONDITIONING, preconditioning, "preconditioning")
        input_dim = input_dim or hidden_size
        self.state_dim = int(state_dim)
        self.preconditioning = preconditioning
        self.scale = float(scale)
        self.embedding = nn.Parameter(torch.empty(self.state_dim, input_dim))
        nn.init.normal_(self.embedding, std=input_dim**-0.5)
        with torch.no_grad():
            for _ in range(64):
                self.embedding.sub_(self.embedding.mean(0, keepdim=True))
                self.embedding.div_(
                    self.embedding.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                )
            self.embedding.sub_(self.embedding.mean(0, keepdim=True))
        self.projection = nn.Linear(input_dim, hidden_size, bias=bool(bias))

    def _embed(self, value):
        return value.float() @ F.normalize(self.embedding.float(), dim=-1)

    def forward(self, state, point):
        hidden = self._embed(state)
        value = self.precondition(hidden, point)
        return self.projection(value.to(self.projection.weight)) * self.scale

    def clean_embedding(self, probabilities, representation=None):
        if representation is None:
            raise ValueError(
                "EmbeddedProjectionInput.clean_embedding requires a representation"
            )
        mean = representation.posterior_mean(probabilities)
        hidden = self._embed(mean)
        return self.projection(hidden.to(self.projection.weight)) * self.scale


class CANDIContinuousInput(nn.Module):
    """One-hot continuous branch tied to a companion token slot's embedding table."""

    state_kind = "continuous"

    def __init__(self, state_dim, scale=0.5):
        super().__init__()
        self.state_dim = int(state_dim)
        self.scale = float(scale)
        # Non-owning lookup so the shared table is registered once on the token slot.
        self._table_provider = None

    def bind_embedding(self, embedding):
        if callable(embedding):
            self._table_provider = embedding
        else:
            self._table_provider = lambda: embedding

    def _table(self):
        table = None if self._table_provider is None else self._table_provider()
        if table is None:
            raise RuntimeError("CANDIContinuousInput is not bound to a token table")
        return table[: self.state_dim]

    def forward(self, state, point):
        table = F.normalize(self._table().float(), p=2, dim=-1)
        continuous = (state.float() @ table).to(state.dtype)
        scale = 1 / (1 + point.coefficients.sigma.float().square()).sqrt()
        return self.scale * continuous * scale[:, None, None]

    def clean_embedding(self, probabilities, representation=None):
        del representation
        table = F.normalize(self._table().float(), p=2, dim=-1)
        return (probabilities.float() @ table) * self.scale


class MultiViewInput(nn.Module):
    """Embed and fuse several corrupted views using pure neural input slots."""

    state_kind = "views"

    def __init__(self, inputs, vocab_size, hidden_size, fusion=None):
        super().__init__()
        if isinstance(inputs, Mapping):
            self.input_names = tuple(inputs.keys())
            slots = list(inputs.values())
        else:
            self.input_names = None
            slots = list(inputs)
        if not slots:
            raise ValueError("a multi-view input requires at least one branch input")
        self.vocab_size = int(vocab_size)
        self.hidden_size = int(hidden_size)
        dims = dict(vocab_size=vocab_size, hidden_size=hidden_size)
        self.inputs = nn.ModuleList([_build_slot(slot, **dims) for slot in slots])
        self.fusion = fusion
        token_index = next(
            (
                index
                for index, slot in enumerate(self.inputs)
                if getattr(slot, "table", None) is not None
            ),
            None,
        )
        self._token_input = token_index
        for slot in self.inputs:
            bind = getattr(slot, "bind_embedding", None)
            if callable(bind):
                bind(lambda: self.token_table)

    @property
    def token_table(self):
        if self._token_input is None:
            return None
        return self.inputs[self._token_input].table

    @property
    def table(self):
        table = self.token_table
        if table is None or len(table) != self.vocab_size:
            return None
        return table

    def validate_views(self, views):
        if len(views) != len(self.inputs):
            raise ValueError(
                f"multi-view input has {len(self.inputs)} branches, got {len(views)} views"
            )
        for index, (slot, view) in enumerate(zip(self.inputs, views)):
            if hasattr(slot, "state_dim"):
                spec = getattr(view.representation, "spec", None)
                if spec is not None and spec.dimension != slot.state_dim:
                    raise ValueError(
                        f"view {index} state_dim ({slot.state_dim}) must match "
                        f"representation dimension ({spec.dimension})"
                    )

    def forward(self, states, points):
        if len(states) != len(self.inputs) or len(points) != len(self.inputs):
            raise ValueError("one state and local point are required per view")
        embeddings = [
            slot(state, point)
            for slot, state, point in zip(self.inputs, states, points)
        ]
        if self.fusion is not None:
            return self.fusion(states, points, embeddings)
        return torch.stack(embeddings).sum(0)

    def clean_embedding(self, probabilities, representations=None):
        if representations is None:
            representations = [None] * len(self.inputs)
        if len(representations) != len(self.inputs):
            raise ValueError("one representation is required per view branch")
        return torch.stack(
            [
                slot.clean_embedding(probabilities, representation)
                for slot, representation in zip(self.inputs, representations)
            ]
        ).sum(0)
