"""One DiT assembled from configurable slots (see docs/components/models.md).

Slots own their learned weights. The network builds each slot with the
dimensions it needs, in the legacy construction order (input, time embedder,
blocks, output, time input projection, self-conditioning), so the legacy model
classes are presets of this one with identical initialization.

All slots run outside autocast, as the legacy input preparation did.
"""

import torch
from torch import nn
from torch.nn import functional as F

from .components import LayerOutput, TemperatureOutput
from .gaussian_conditioning import TIME_CONDITIONING
from .inputs import (
    CANDIContinuousInput,
    EmbeddedProjectionInput,
    LinearInput,
    MultiViewInput,
    SimplexInput,
    TokenInput,
    _build_slot as _build,
    _path,
)
from .layers import DDiTBlock, DDiTFinalLayer, Rotary, TimestepEmbedder
from .prediction import make_conditioning
from .text_dit import TextDiT

__all__ = [
    "AdaLNHead",
    "CANDIContinuousInput",
    "EmbeddedProjectionInput",
    "EmbeddingHead",
    "LinearInput",
    "ModularDiT",
    "MultiViewInput",
    "SelfConditioning",
    "SimplexInput",
    "TIME_COORDINATES",
    "TimeConditioning",
    "TokenInput",
]


# Time -----------------------------------------------------------------------


def _keep(point):
    keep = point.coefficients
    return keep[0] if isinstance(keep, tuple) else keep


def _negative_log_keep(time, point, epsilon):
    del time
    keep = _keep(point)
    if epsilon is None:
        return -keep.clamp_min(torch.finfo(keep.dtype).tiny).log()
    return -keep.float().clamp_min(epsilon).log()


TIME_COORDINATES = {
    "time": lambda time, point, epsilon: time.float(),
    "zero": lambda time, point, epsilon: torch.zeros_like(time.float()),
    "negative_log_keep": _negative_log_keep,
    **{
        name: (
            lambda function: lambda time, point, epsilon: function(
                time.float(), _path(point)[1], _path(point)[0], epsilon
            )
        )(function)
        for name, function in TIME_CONDITIONING.items()
        if name != "time"
    },
}


class TimeConditioning(nn.Module):
    """Global time (or a path coefficient) -> AdaLN conditioning vector."""

    def __init__(
        self, cond_dim, coordinate="time", adaLN=True, epsilon=1e-6, input_projection=False, time_source="global"
    ):
        super().__init__()
        if coordinate not in TIME_COORDINATES:
            raise ValueError(f"time coordinate must be one of {sorted(TIME_COORDINATES)}")
        if time_source not in {"global", "point"}:
            raise ValueError("time_source must be global or point")
        if epsilon is not None and not 0 < epsilon < 1:
            raise ValueError("time epsilon must be between zero and one")
        self.coordinate, self.adaLN, self.epsilon = coordinate, bool(adaLN), epsilon
        # "point": the first view's local time (in training, after the
        # schedule's training_time map), not the global time.
        self.time_source = time_source
        self.wants_input_projection = bool(input_projection)
        self.embedder = TimestepEmbedder(cond_dim) if self.adaLN else None
        self.input_projection = None

    def build_input_projection(self, cond_dim, hidden_size):
        if self.wants_input_projection:
            self.input_projection = nn.Linear(cond_dim, hidden_size, bias=False)

    def forward(self, time, point):
        if not self.adaLN:
            return None
        if self.time_source == "point":
            time = point.time
        coordinate = TIME_COORDINATES[self.coordinate](time, point, self.epsilon)
        return F.silu(self.embedder(coordinate))

    def clean_condition(self, batch, device):
        """Condition for an already-clean stream: the embedder at raw zero."""
        if not self.adaLN:
            return None
        return F.silu(self.embedder(torch.zeros(batch, device=device)))

    def add_to_input(self, hidden, condition):
        if self.input_projection is None:
            return hidden
        return hidden + self.input_projection(condition)[:, None, :]


# Self-conditioning ----------------------------------------------------------


class SelfConditioning(nn.Module):
    """Add a projection of the previous prediction to the input hidden vectors."""

    def __init__(self, hidden_size, state_dim=None, source="posterior_mean", space="hidden", initialization="zero", scale=1.0):
        super().__init__()
        if space not in {"hidden", "state"}:
            raise ValueError("self-conditioning space must be hidden or state")
        if space == "state" and state_dim is None:
            raise ValueError("state-space self-conditioning needs the state dimension")
        if scale == "unit_embedding":  # sqrt(state_dim), the unit-embedding scale
            scale = state_dim**0.5
        self.space, self.scale = space, float(scale)
        self.adapter = make_conditioning(
            source, state_dim if space == "state" else hidden_size, hidden_size, initialization
        )

    def forward(self, hidden, self_condition):
        if self_condition is not None and self.scale != 1.0:
            self_condition = self_condition * self.scale
        return self.adapter(hidden, self_condition)


# Outputs --------------------------------------------------------------------


class AdaLNHead(nn.Module):
    """Final AdaLN layer; optionally a learned per-token temperature column."""

    def __init__(self, hidden_size, vocab_size, cond_dim, adaLN=True, temperature=False):
        super().__init__()
        self.temperature = bool(temperature)
        self.layer = DDiTFinalLayer(hidden_size, vocab_size + int(self.temperature), cond_dim, adaLN)
        self.apply_output = TemperatureOutput() if self.temperature else LayerOutput()

    def tie(self, table):
        self.layer.linear.weight = table

    def forward(self, hidden, condition):
        return self.apply_output(hidden, condition, layer=self.layer)


class EmbeddingHead(nn.Module):
    """Projection, then a dot product with a learned output embedding plus bias."""

    def __init__(self, hidden_size, vocab_size, output_dim=None):
        super().__init__()
        output_dim = output_dim or hidden_size
        self.projection = nn.Linear(hidden_size, output_dim, bias=False)
        self.embedding = nn.Parameter(torch.empty(vocab_size, output_dim))
        nn.init.normal_(self.embedding, std=output_dim**-0.5)
        self.bias = nn.Parameter(torch.zeros(vocab_size))

    def forward(self, hidden, condition):
        return self.projection(hidden) @ self.embedding.t() + self.bias


# Network --------------------------------------------------------------------


class ModularDiT(TextDiT):
    """A DiT whose input, time, self-conditioning and output are pure neural slots."""

    def __init__(
        self,
        vocab_size,
        time,
        output,
        input,
        hidden_size=512,
        cond_dim=128,
        n_blocks=8,
        n_heads=8,
        dropout=0.1,
        state_dim=None,
        self_conditioning=None,
        block_adaLN=True,
        tie_word_embeddings=False,
        sublayer_factory=None,
        mlp_hidden_size=None,
        block_execution=None,
        autocast_cache=True,
        output_vocab_size=None,
    ):
        super().__init__(autocast_cache=autocast_cache)
        self.output_vocab_size = output_vocab_size
        if input is None:
            raise ValueError("ModularDiT requires an input slot")
        if hidden_size % n_heads or (hidden_size // n_heads) % 2:
            raise ValueError("hidden_size must give an even integral head dimension")
        dims = dict(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            cond_dim=cond_dim,
            state_dim=state_dim,
        )
        self.vocab_size, self.state_dim = vocab_size, state_dim
        self.input = _build(input, **dims)
        self.time = _build(time, **dims)
        self.rotary_emb = Rotary(hidden_size // n_heads)
        self.blocks = nn.ModuleList(
            [
                DDiTBlock(
                    hidden_size,
                    n_heads,
                    block_adaLN,
                    cond_dim,
                    dropout=dropout,
                    sublayer_factory=sublayer_factory,
                    mlp_hidden_size=mlp_hidden_size,
                )
                for _ in range(n_blocks)
            ]
        )
        self.output = _build(output, **dims)
        if tie_word_embeddings:
            self.output.tie(self.input.table)
        self.time.build_input_projection(cond_dim, hidden_size)
        # A slot may be listed with enabled=false so configs can toggle it.
        enabled = getattr(self_conditioning, "keywords", {}).get("enabled", True)
        if self_conditioning is not None and enabled:
            from functools import partial

            keywords = dict(self_conditioning.keywords)
            keywords.pop("enabled", None)
            self_conditioning = partial(
                self_conditioning.func, *self_conditioning.args, **keywords
            )
        self.self_conditioning = (
            _build(self_conditioning, **dims)
            if self_conditioning is not None and enabled
            else None
        )
        if block_execution is not None:
            self.block_execution = block_execution

    @property
    def adaLN(self):
        return self.time.adaLN

    @property
    def token_table(self):
        """The token embedding table (token input or a multi-view token branch), if any."""
        if getattr(self.input, "state_kind", None) == "views":
            return getattr(self.input, "token_table", None)
        return getattr(self.input, "table", None)

    @property
    def output_layer(self):
        """The final AdaLN layer (the DiT name), when the head has one."""
        layer = getattr(self.output, "layer", None)
        if layer is None:
            raise AttributeError("this output head has no final AdaLN layer")
        return layer

    @property
    def conditioning_adapter(self):
        """The self-conditioning slot, under the name the coordinator checks."""
        return self.self_conditioning

    @property
    def output_width(self):
        """Logit width after any output-vocabulary slicing."""
        layer = getattr(self.output, "layer", None)
        width = (
            layer.linear.out_features
            if layer is not None
            else len(self.output.embedding)
        )
        return self.output_vocab_size or width

    def prepare(
        self,
        states,
        points,
        global_time,
        *,
        self_condition=None,
        apply_conditioning=True,
    ):
        """Noisy inputs -> (hidden, AdaLN condition), outside autocast."""
        with torch.autocast(states[0].device.type, enabled=False):
            if getattr(self.input, "state_kind", None) == "views":
                hidden = self.input(states, points)
            elif len(states) != 1 or len(points) != 1:
                raise ValueError("this input slot drives exactly one view")
            else:
                hidden = self.input(states[0], points[0])
            if self.self_conditioning is not None and apply_conditioning:
                hidden = self.self_conditioning(hidden, self_condition)
            elif self_condition is not None:
                raise ValueError("model does not enable self-conditioning")
            condition = self.time(global_time, points[0])
            hidden = self.time.add_to_input(hidden, condition)
        return hidden, condition

    def clean_embedding(self, probabilities, representations=None):
        if getattr(self.input, "state_kind", None) == "views":
            return self.input.clean_embedding(probabilities, representations)
        representation = representations[0] if representations else None
        return self.input.clean_embedding(probabilities, representation)

    def clean_hidden(self, probabilities, representations=None):
        """Inputs for an already-clean stream (block diffusion's prefix)."""
        hidden = self.clean_embedding(probabilities, representations)
        return hidden, self.time.clean_condition(len(hidden), hidden.device)

    def clean_token_hidden(self, tokens, encode=None, representations=None):
        """Clean-stream inputs from token ids.

        Multi-view inputs embed one-hot posteriors across branches using
        ``representations``. Single-state token tables embed ids directly;
        continuous slots run the encoded clean state at time 0, sigma 0, alpha 1
        without self-conditioning.
        """
        if getattr(self.input, "state_kind", None) == "views":
            width = self.output_width
            return self.clean_hidden(
                F.one_hot(tokens, width).float(), representations=representations
            )
        if isinstance(self.input, TokenInput):
            with torch.autocast(tokens.device.type, enabled=False):
                hidden = self.input.embedding(tokens)
            return hidden, self.time.clean_condition(len(tokens), tokens.device)
        from core.algorithms.views import ViewPoint
        from core.noise_schedules.gaussian_path import GaussianPath

        state = encode(tokens) if encode is not None else tokens
        zeros = torch.zeros(len(state), device=state.device)
        ones = torch.ones_like(zeros)
        point = ViewPoint(zeros, GaussianPath(ones, zeros, zeros, zeros))
        return self.prepare((state,), (point,), zeros, apply_conditioning=False)

    def forward(
        self,
        states,
        points,
        global_time,
        *,
        self_condition=None,
        return_features=False,
        attention_mask=None,
        position_ids=None,
        hidden_only=False,
    ):
        hidden, condition = self.prepare(
            states, points, global_time, self_condition=self_condition
        )
        return self.forward_hidden(
            hidden,
            condition,
            return_features=return_features,
            attention_mask=attention_mask,
            position_ids=position_ids,
            hidden_only=hidden_only,
        )

    def project_hidden(self, hidden, condition):
        logits = self.output(hidden, condition)
        return (
            logits
            if self.output_vocab_size is None
            else logits[..., : self.output_vocab_size]
        )

    def feedback_embedding_table(self):
        if hasattr(self, "feedback_table_adapter"):
            return self.feedback_table_adapter()
        return getattr(self.input, "table", None)
