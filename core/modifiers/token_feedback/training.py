"""Algorithm-level auxiliary clean-token objective for token feedback."""

import torch
from torch import nn
from torch.nn import functional as F
import weakref

from core.models.components import DiffusionBlocks
from .model import TokenFeedbackBlocks


def _backbone(model):
    while hasattr(model, "model"):
        model = model.model
    return getattr(model, "backbone", model)


class RepresentationFeedback(nn.Module):
    """Map clean representation codewords through the model's existing input map."""

    def __init__(self, representation, projection, embedding=None):
        super().__init__()
        self.representation = representation
        self.projection = projection
        self.embedding = embedding

    def forward(self):
        table = self.representation.encode(
            torch.arange(
                self.representation.spec.vocab_size,
                device=self.projection.weight.device,
            )
        )
        with torch.autocast(table.device.type, enabled=False):
            table = table.float()
            if self.embedding is not None:
                table = table @ F.normalize(self.embedding.float(), dim=-1)
            return self.projection(table)


class MultiViewFeedback(nn.Module):
    """Expose a multi-view branch's clean-token inputs to shared token feedback."""

    def __init__(self, slot, representation, vocab_size):
        super().__init__()
        # Store non-owning references so weights stay registered only on their owners.
        object.__setattr__(self, "_slot", slot)
        object.__setattr__(self, "_representation", representation)
        self.register_buffer("probabilities", torch.eye(vocab_size), persistent=False)

    def forward(self):
        return self._slot.clean_embedding(self.probabilities, self._representation)


class TokenFeedback(nn.Module):
    def __init__(
        self, algorithm, *, depth, loss_weight=1.0, detach=False
    ):
        super().__init__()
        from core.contracts import IncompatibleRecipeError, IncompatibleRecipeValueError

        if loss_weight < 0:
            raise ValueError("token feedback loss weight must be nonnegative")
        if getattr(algorithm, "supports_variable_length", False):
            raise IncompatibleRecipeError(
                "token feedback auxiliary loss requires compacted target alignment for variable-length sequences"
            )
        passes = getattr(algorithm, "training_passes", 1)
        if passes != 1:
            raise IncompatibleRecipeError(
                f"token feedback needs one network pass per training loss; "
                f"{type(algorithm).__name__} makes {passes}"
            )
        prediction = getattr(algorithm, "prediction", None)
        if (
            getattr(prediction, "enabled", False)
            and getattr(prediction, "gradient_mode", "detached") != "detached"
        ):
            raise IncompatibleRecipeError(
                "token feedback requires detached self-conditioning gradient_mode"
            )
        from core.modifiers.encoder_decoder import EncoderDecoderModel

        cursor = getattr(algorithm, "model", None)
        while cursor is not None:
            if isinstance(cursor, EncoderDecoderModel):
                raise IncompatibleRecipeError("token feedback is not supported with EncoderDecoderModel")
            cursor = getattr(cursor, "model", None)
        self.algorithm = algorithm
        model = _backbone(algorithm.model)
        blocks = getattr(model, "blocks", None)
        table = (
            model.feedback_embedding_table()
            if hasattr(model, "feedback_embedding_table")
            else None
        )
        representation = getattr(algorithm, "representation", None)
        if representation is None and hasattr(algorithm, "views"):
            representation = getattr(algorithm.views[0], "representation", None)
        from core.models.inputs import MultiViewInput
        from core.models.revealed_context import RevealedContextInput

        input_slot = getattr(model, "input", None)
        if table is None and isinstance(input_slot, MultiViewInput):
            source_index = (
                0 if input_slot._token_input is None else input_slot._token_input
            )
            model.feedback_table_adapter = MultiViewFeedback(
                input_slot.inputs[source_index],
                algorithm.views[source_index].representation,
                model.vocab_size,
            )
            table = model.feedback_embedding_table()
        if table is None and isinstance(input_slot, RevealedContextInput):
            model.feedback_table_adapter = RepresentationFeedback(
                algorithm.views[0].representation,
                input_slot.continuous.projection,
                getattr(input_slot.continuous, "embedding", None),
            )
            table = model.feedback_embedding_table()
        input_projection = getattr(model, "input_projection", None) or getattr(
            input_slot, "projection", None
        )
        input_embedding = getattr(model, "input_embedding", None) or getattr(
            input_slot, "embedding", None
        )
        if table is None and representation is not None and input_projection is not None:
            model.feedback_table_adapter = RepresentationFeedback(
                representation,
                input_projection,
                input_embedding,
            )
            table = model.feedback_embedding_table()
        if blocks is None or not blocks or table is None:
            raise IncompatibleRecipeError(
                "token feedback requires a transformer with a compatible token embedding table"
            )
        if not 0 <= depth < len(blocks):
            raise ValueError(f"token feedback depth must be in [0, {len(blocks) - 1}]")
        if type(model.block_execution) is not DiffusionBlocks:
            # Replacing another policy (e.g. depth mixing) would silently drop it.
            raise IncompatibleRecipeValueError(
                "token feedback requires the standard block policy, not "
                f"{type(model.block_execution).__name__}"
            )
        hidden_size = table.shape[1]
        block_dim = blocks[depth].attn_qkv.in_features
        if hidden_size != block_dim:
            raise IncompatibleRecipeError(
                f"token feedback table width ({hidden_size}) must match backbone hidden size ({block_dim})"
            )
        model.block_execution = TokenFeedbackBlocks(
            blocks[depth], depth, hidden_size, detach=detach
        )
        self._feedback_ref = weakref.ref(model.block_execution)
        self.loss_weight = float(loss_weight)

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.algorithm, name)

    @property
    def model(self):
        return self.algorithm.model

    @property
    def feedback(self):
        return self._feedback_ref()

    def loss(self, tokens, loss_mask, *args, **kwargs):
        training = bool(kwargs.get("training", False))
        if not training or self.loss_weight == 0:
            return self.algorithm.loss(tokens, loss_mask, *args, **kwargs)
        with self.feedback.capture() as captured:
            result = self.algorithm.loss(tokens, loss_mask, *args, **kwargs)
        if len(captured) != 1:
            raise RuntimeError(
                "token feedback training expected exactly one gradient-enabled model pass"
            )
        logits = captured[0]
        if logits.shape[1] != tokens.shape[1]:
            logits = logits[:, -tokens.shape[1] :]
        weights = loss_mask.to(logits)
        count = weights.sum()
        if count <= 0:
            raise ValueError("loss mask must include at least one target")
        per_token = F.cross_entropy(logits.transpose(1, 2), tokens, reduction="none")
        auxiliary_sum = (per_token * weights).sum()
        auxiliary_loss = auxiliary_sum / count
        result["main_loss"] = result["loss"]
        result["token_feedback_loss"] = auxiliary_loss
        result["loss"] = result["loss"] + self.loss_weight * auxiliary_loss
        result["loss_sum"] = result["loss"].detach() * result["num_tokens"]
        return result
