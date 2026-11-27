"""Intermediate token prediction and hidden-space feedback execution."""

from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy

import torch
from torch import nn

from core.models.components import BlockExecutionOutput
from core.models.prediction import ConditioningProjection


class TokenFeedbackBlocks(nn.Module):
    """Run one auxiliary extractor at a fixed depth, then continue the backbone."""

    uses_intermediate_feedback = True

    def __init__(self, template, depth, hidden_size, *, detach=False, activation_checkpointing=False):
        super().__init__()
        self.extractor = deepcopy(template)
        self.depth = int(depth)
        self.detach = bool(detach)
        self.activation_checkpointing = bool(activation_checkpointing)
        self.conditioning = ConditioningProjection(hidden_size, hidden_size)
        self._capture = ContextVar("token_feedback_capture", default=None)

    @contextmanager
    def capture(self):
        values = []
        token = self._capture.set(values)
        try:
            yield values
        finally:
            self._capture.reset(token)

    def forward(
        self,
        hidden,
        blocks,
        rotary,
        *,
        condition=None,
        attention_mask=None,
        project=None,
        feedback_embedding=None,
    ):
        if not 0 <= self.depth < len(blocks):
            raise ValueError(
                f"token feedback depth {self.depth} must be in [0, {len(blocks) - 1}]"
            )
        from core.contracts import IncompatibleRecipeError

        if project is None or feedback_embedding is None:
            raise IncompatibleRecipeError(
                "token feedback requires an explicit token output head and token embedding table"
            )
        auxiliary_logits = None
        for index, block in enumerate(blocks):
            if self.activation_checkpointing and torch.is_grad_enabled():
                from contextlib import nullcontext
                from torch.utils.checkpoint import checkpoint, set_checkpoint_early_stop

                context = (
                    nullcontext()
                    if torch.compiler.is_compiling()
                    else set_checkpoint_early_stop(False)
                )
                with context:
                    hidden = checkpoint(
                        block,
                        hidden,
                        rotary,
                        condition,
                        attention_mask,
                        use_reentrant=False,
                    )
            else:
                hidden = block(hidden, rotary, condition, attention_mask)
            if index == self.depth:
                extracted = self.extractor(hidden, rotary, condition, attention_mask)
                auxiliary_logits = project(extracted, condition)
                if auxiliary_logits.shape[-1] != feedback_embedding.shape[0]:
                    raise IncompatibleRecipeError(
                        "token feedback output vocabulary must match the token embedding table; "
                        "score/velocity outputs need an explicit token readout"
                    )
                weights = auxiliary_logits.float().softmax(-1)
                if self.detach:
                    weights = weights.detach()
                feedback = weights @ feedback_embedding.float()
                hidden = self.conditioning(hidden, feedback)
        capture = self._capture.get()
        if capture is not None and torch.is_grad_enabled():
            capture.append(auxiliary_logits)
        return BlockExecutionOutput(hidden, auxiliary_logits)
