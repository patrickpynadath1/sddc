"""Every algorithm reduces the same way and feeds the sampler that drew its times."""

from hydra.utils import instantiate
import pytest
import torch
from torch import nn

from core.algorithms.training_loss import reduce_token_loss
from core.modifiers.token_feedback import TokenFeedback
from core.sweeps.configuration import compose


class RecordingSampler:
    def __init__(self):
        self.observed = []

    def sample(self, count, device, **context):
        return torch.full((count,), 0.5, device=device)

    def observe(self, times, token_loss, mask, step):
        self.observed.append(times.clone())


def mdlm():
    return instantiate(compose("smoke", ["algorithm.length=7"]).algorithm)


def test_reduce_token_loss_masks_and_requires_target():
    per_token = torch.tensor([[1.0, 3.0], [5.0, 7.0]])
    mask = torch.tensor([[True, False], [True, True]])
    result = reduce_token_loss(per_token, mask)
    assert result["loss"] == 13 / 3 and result["num_tokens"] == 3
    with pytest.raises(ValueError, match="at least one target"):
        reduce_token_loss(per_token, torch.zeros_like(mask))


def test_mdlm_feeds_the_per_call_sampler_not_the_default():
    algorithm = mdlm()
    default, override = RecordingSampler(), RecordingSampler()
    algorithm.time_sampler = default
    tokens = torch.randint(0, 10, (2, 7))
    mask = torch.ones_like(tokens, dtype=torch.bool)
    algorithm.loss(tokens, mask, training=True, time_sampler=override)
    assert len(override.observed) == 1 and not default.observed


def test_token_feedback_refuses_to_replace_another_block_policy():
    algorithm = mdlm()

    class OtherPolicy(nn.Module):
        def forward(self, *args, **kwargs):
            raise AssertionError("unused")

    algorithm.model.block_execution = OtherPolicy()
    with pytest.raises(ValueError, match="standard block policy"):
        TokenFeedback(algorithm, depth=0)
