"""Execution optimizations preserve gradients, checkpoint keys, and feedback."""

import copy
import pytest
import torch

from core.tests.view_inputs import view_prediction
from core.tests.test_self_conditioning import algorithm, inputs
from core.models.components import DiffusionBlocks


@pytest.mark.parametrize("optimization", ["compile", "checkpoint", "hidden_only"])
def test_execution_preserves_outputs_gradients_and_checkpoint_keys(optimization):
    torch.manual_seed(17)
    original = algorithm("hidden", "model.dropout=0")
    optimized = copy.deepcopy(original)
    if optimization == "compile":
        optimized.model.compile(backend="aot_eager", dynamic=True)
    elif optimization == "checkpoint":
        assert isinstance(optimized.model.block_execution, DiffusionBlocks)
        optimized.model.block_execution.activation_checkpointing = True
    else:
        optimized.model.hidden_only_bootstrap = True
    tokens, keep = inputs(original)
    expected = view_prediction(original.training_prediction, tokens, keep)
    actual = view_prediction(optimized.training_prediction, tokens, keep)
    torch.testing.assert_close(actual, expected)
    expected[..., 0].sum().backward()
    actual[..., 0].sum().backward()
    for (name, left), (other_name, right) in zip(
        original.named_parameters(), optimized.named_parameters()
    ):
        assert name == other_name
        assert (left.grad is None) == (right.grad is None)
        if left.grad is not None:
            torch.testing.assert_close(right.grad, left.grad, rtol=1e-4, atol=1e-5)
    assert original.state_dict().keys() == optimized.state_dict().keys()
    original.load_state_dict(optimized.state_dict(), strict=True)


def test_hidden_only_bootstrap_skips_unused_vocabulary_projection():
    model = algorithm("hidden", "model.dropout=0")
    model.model.hidden_only_bootstrap = True
    seen = []
    handle = model.model.output_layer.register_forward_hook(
        lambda *args: seen.append(1)
    )
    view_prediction(model.training_prediction, *inputs(model))
    handle.remove()
    assert len(seen) == 1  # Only the differentiable pass needs vocabulary logits.


def test_compiled_uniform_objective_matches_values_and_gradients():
    from core.objectives.uniform import UniformDiffusionObjective

    torch.manual_seed(11)
    eager = UniformDiffusionObjective(5)
    compiled = UniformDiffusionObjective(5)
    compiled.compile(backend="aot_eager", fullgraph=True)
    left = torch.randn(2, 7, 5, requires_grad=True)
    right = left.detach().clone().requires_grad_()
    tokens = torch.randint(0, 5, (2, 7))
    noisy = torch.randint(0, 5, (2, 7))
    keep = torch.tensor([[0.2], [0.8]])
    args = noisy, tokens, keep, -torch.ones_like(keep)
    expected = eager(left.log_softmax(-1), *args)
    actual = compiled(right.log_softmax(-1), *args)
    torch.testing.assert_close(actual, expected)
    expected.sum().backward()
    actual.sum().backward()
    torch.testing.assert_close(right.grad, left.grad)


ADAPTIVE = ["denoising_task/time_sampler=cdcd", "time_sampler.adaptive=true", "+algorithm.adaptive_time_views=[0]"]


@pytest.mark.parametrize(
    "experiment, overrides",
    [
        ("simplex", ["denoising_task/time_sampler=cdcd", "time_sampler.adaptive=true"]),
        ("uniform_diffusion", []),
        ("hybrid", ADAPTIVE),
        ("hybrid", [
            *ADAPTIVE,
            "information_path/hybrid_view@algorithm.views.second=uniform",
            "denoising_task/model/view_input@model.input.inputs.second=uniform",
        ]),
    ],
    ids=["simplex", "uniform", "gaussian-masked", "gaussian-uniform"],
)
def test_self_conditioned_variants_compile_and_preserve_checkpoint_layout(experiment, overrides):
    from core.sweeps.configuration import compose
    from core.training.module import TrainingModule
    from core.training.performance import configure_performance

    cfg = compose(experiment, [*overrides, "self_conditioning.enabled=true", "self_conditioning.source=hidden"])
    cfg.task = {
        "_target_": "core.tests.test_entrypoint.TinyTask",
        "vocab_size": 32,
        "length": 8,
    }
    backbone = cfg.model.get("backbone", cfg.model)
    backbone.hidden_size = 32
    backbone.cond_dim = 16
    backbone.n_heads = 4
    backbone.n_blocks = 1
    backbone.dropout = 0
    cfg.self_conditioning.probability = 1
    cfg.training.performance = {
        "hidden_only_bootstrap": True,
        "compile": {
            "enabled": True,
            "backend": "aot_eager",
            "dynamic": True,
            "objective": True,
        },
    }
    module = TrainingModule(cfg)
    keys = list(module.state_dict())
    configure_performance(module)
    tokens = torch.randint(0, 31, (2, 8))
    mask = torch.ones_like(tokens, dtype=torch.bool)
    result = module.algorithm.loss(tokens, mask, training=True)
    assert torch.isfinite(result["loss"])
    result["loss"].backward()
    assert list(module.state_dict()) == keys


def test_fused_bf16_gradient_clipping_keeps_norm_limit():
    from core.tests.test_self_conditioning import config
    from core.training.module import TrainingModule

    cfg = config("hidden")
    cfg.optimizer.fused = True
    cfg.trainer.precision = "bf16-mixed"
    module = TrainingModule(cfg)
    parameter = next(module.parameters())
    optimizer = torch.optim.AdamW([parameter], fused=True)
    parameter.grad = torch.ones_like(parameter)
    module.configure_gradient_clipping(optimizer, 0.5, "norm")
    torch.testing.assert_close(parameter.grad.norm(), torch.tensor(0.5))


def test_resume_retains_explicit_fused_optimizer_execution():
    from core.tests.test_self_conditioning import config
    from core.training.module import TrainingModule

    cfg = config("hidden")
    cfg.optimizer.fused = False
    eager = TrainingModule(cfg).configure_optimizers()["optimizer"]
    saved = eager.state_dict()
    cfg.optimizer.fused = True
    fused = TrainingModule(cfg).configure_optimizers()["optimizer"]
    fused.load_state_dict(saved)
    assert all(
        group["fused"] is True and group["foreach"] is None
        for group in fused.param_groups
    )


def test_ddp_partition_workaround_keeps_model_compilation(monkeypatch):
    from types import SimpleNamespace
    from torch._dynamo import config as dynamo_config
    from core.training.performance import configure_performance
    from core.tests import networks

    monkeypatch.setattr(dynamo_config, 'optimize_ddp', True)
    model = networks.token(5, 16, 8, 1, 2)
    calls = []
    monkeypatch.setattr(model, 'compile', lambda **kwargs: calls.append(kwargs))
    module = SimpleNamespace(
        algorithm=model,
        config=SimpleNamespace(training={'performance': {'compile': {
            'enabled': True, 'backend': 'inductor', 'optimize_ddp': False}}}),
    )
    configure_performance(module)
    assert dynamo_config.optimize_ddp is False
    assert len(calls) == 1 and calls[0]['backend'] == 'inductor'


def test_activation_checkpointing_with_compile_disables_optimize_ddp_by_default(monkeypatch):
    from types import SimpleNamespace
    from torch._dynamo import config as dynamo_config
    from core.training.performance import configure_performance
    from core.tests import networks

    monkeypatch.setattr(dynamo_config, "optimize_ddp", True)
    model = networks.token(5, 16, 8, 1, 2)
    monkeypatch.setattr(model, "compile", lambda **kwargs: None)
    module = SimpleNamespace(
        algorithm=model,
        config=SimpleNamespace(
            training={
                "performance": {
                    "activation_checkpointing": True,
                    "compile": {"enabled": True, "backend": "inductor"},
                }
            }
        ),
    )
    configure_performance(module)
    assert dynamo_config.optimize_ddp is False

    # Explicit compile.optimize_ddp overrides the default.
    monkeypatch.setattr(dynamo_config, "optimize_ddp", False)
    module.config.training["performance"]["compile"]["optimize_ddp"] = True
    configure_performance(module)
    assert dynamo_config.optimize_ddp is True


def test_encoder_decoder_compilation_does_not_double_compile_inner_backbone(monkeypatch):
    from types import SimpleNamespace
    from core.modifiers.encoder_decoder import EncoderDecoderModel
    from core.training.performance import configure_performance
    from core.tests import networks

    inner = networks.token(5, 16, 8, 1, 2, adaLN=True)
    wrapper = EncoderDecoderModel(inner, encoder_layers=1)
    inner_compiled = []
    monkeypatch.setattr(inner, "compile", lambda **kwargs: inner_compiled.append(kwargs))
    compiled_fns = []
    monkeypatch.setattr(
        torch, "compile", lambda fn, **kwargs: (compiled_fns.append(fn), fn)[1]
    )
    module = SimpleNamespace(
        algorithm=wrapper,
        config=SimpleNamespace(
            training={
                "performance": {
                    "compile": {"enabled": True, "backend": "aot_eager"}
                }
            }
        ),
    )
    configure_performance(module)
    assert inner_compiled == []
    assert len(compiled_fns) == 1


def test_token_feedback_and_depth_mixing_support_activation_checkpointing():
    from core.models.depth_mixing.execution import DepthMixingBlocks
    from core.models.depth_mixing.mudd import MUDDDepthMixer
    from core.modifiers.token_feedback.model import TokenFeedbackBlocks
    from core.tests import networks

    model_tf = networks.token(8, 16, 8, 2, 2, adaLN=True)
    model_tf.block_execution = TokenFeedbackBlocks(
        model_tf.blocks[0], depth=0, hidden_size=16, activation_checkpointing=True
    )
    hidden = torch.randn(2, 4, 16, requires_grad=True)
    cond = torch.randn(2, 8)
    out = model_tf.forward_hidden(hidden, cond, return_features=True)
    (out.logits.sum() + out.auxiliary_logits.sum()).backward()
    assert hidden.grad is not None and torch.isfinite(hidden.grad).all()

    model_dm = networks.token(8, 16, 8, 2, 2, adaLN=True)
    model_dm.block_execution = DepthMixingBlocks(
        16, 2, MUDDDepthMixer, history="states", activation_checkpointing=True
    )
    hidden2 = torch.randn(2, 4, 16, requires_grad=True)
    out2 = model_dm.forward_hidden(hidden2, cond)
    out2.sum().backward()
    assert hidden2.grad is not None and torch.isfinite(hidden2.grad).all()
