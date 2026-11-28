"""Opt-in execution optimizations which preserve model/checkpoint parameter names."""

from core.models.components import DiffusionBlocks
from core.models.depth_mixing.execution import DepthMixingBlocks
from core.modifiers.encoder_decoder import EncoderDecoderModel
from core.modifiers.block_diffusion.model import BlockDiffusionModel
from core.modifiers.token_feedback.model import TokenFeedbackBlocks
from core.models.modular import ModularDiT
from core.objectives.uniform import UniformDiffusionObjective
import torch


def restore_optimizer_execution(optimizer, *, fused):
    """Keep explicit execution options when resuming older AdamW state."""
    for group in optimizer.param_groups:
        group["fused"] = fused
        if fused:
            group["foreach"] = None
            for parameter in group["params"]:
                state = optimizer.state.get(parameter, {})
                if torch.is_tensor(state.get("step")):
                    state["step"] = state["step"].to(parameter.device)


def configure_performance(module):
    settings = module.config.training.get("performance", {})
    if settings.get("hidden_only_bootstrap", False):
        for model in module.algorithm.modules():
            if isinstance(model, ModularDiT):
                model.hidden_only_bootstrap = True
    checkpoint = settings.get("activation_checkpointing", False)
    if checkpoint:
        blocks = [
            m
            for m in module.algorithm.modules()
            if isinstance(
                m,
                (
                    DiffusionBlocks,
                    EncoderDecoderModel,
                    TokenFeedbackBlocks,
                    DepthMixingBlocks,
                ),
            )
        ]
        if not blocks:
            raise ValueError("activation checkpointing requires supported block execution")
        for block in blocks:
            block.activation_checkpointing = True
    compilation = settings.get("compile", {})
    if compilation.get("enabled", False):
        if "optimize_ddp" in compilation:
            from torch._dynamo import config as dynamo_config

            # PyTorch 2.5's DDP graph partitioner cannot split custom autograd
            # operations such as the chunked simplex projection. Disable only
            # that partitioner when requested; Inductor and DDP stay enabled.
            optimize_ddp = compilation["optimize_ddp"]
            if not isinstance(optimize_ddp, bool):
                raise ValueError("compile.optimize_ddp must be a boolean")
            dynamo_config.optimize_ddp = optimize_ddp
        elif checkpoint:
            from torch._dynamo import config as dynamo_config

            # PyTorch 2.5's DDPOptimizer rejects higher-order ops such as
            # torch.utils.checkpoint.checkpoint (activation_checkpointing).
            dynamo_config.optimize_ddp = False
        # Compile the backbone in place: replacing it with OptimizedModule would
        # introduce _orig_mod in checkpoints and optimizer parameter patterns.
        # Exclude inner backbones wrapped by EncoderDecoderModel so they are not
        # double-compiled alongside forward_uncached.
        wrapped_by_ed = {
            id(m.model)
            for m in module.algorithm.modules()
            if isinstance(m, EncoderDecoderModel)
        }
        models = [
            m
            for m in module.algorithm.modules()
            if hasattr(m, "block_execution")
            # Context managers, layouts, and mutable caches stay outside graphs.
            and not isinstance(m, BlockDiffusionModel)
            and id(m) not in wrapped_by_ed
        ]
        if not models:
            raise ValueError("backbone compilation requires a transformer backbone")
        block_backbones = {
            id(m.model)
            for m in module.algorithm.modules()
            if isinstance(m, BlockDiffusionModel)
            and not isinstance(m.model, EncoderDecoderModel)
        }
        for model in models:
            options = dict(
                backend=compilation.get("backend", "inductor"),
                mode=compilation.get("mode", "default"),
                dynamic=compilation.get("dynamic", True),
                fullgraph=compilation.get("fullgraph", False),
            )
            if isinstance(model, EncoderDecoderModel):
                # Compile training math, not mutable incremental cache handling.
                model.forward_uncached = torch.compile(
                    model.forward_uncached, **options
                )
            elif id(model) in block_backbones:
                # Block execution calls this method directly and bypasses
                # the network's __call__, including during generation.
                model.forward_hidden = torch.compile(model.forward_hidden, **options)
            else:
                model.compile(**options)
        if compilation.get("objective", False):
            for objective in module.algorithm.modules():
                if isinstance(objective, UniformDiffusionObjective):
                    objective.compile(
                        backend=compilation.get("backend", "inductor"),
                        dynamic=True,
                        fullgraph=True,
                    )
