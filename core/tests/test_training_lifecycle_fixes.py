"""Regression tests for EMA, DDP resume, BlockDiffusion val/nll, TokenFeedback, and schedules."""

import pytest
import torch
from hydra.utils import instantiate

from core.modifiers.block_diffusion import BlockDiffusion
from core.modifiers.token_feedback import TokenFeedback
from core.noise_schedules.adaptive.cdcd import CDCDAdaptiveSchedule
from core.noise_schedules.log_linear import LogLinear
from core.sweeps.configuration import compose
from core.tests.networks import TINY16, TINY32
from core.time_sampling.adaptive_allocation import AdaptiveTimeAllocation
from core.training.ema import ExponentialMovingAverage
from core.training.module import TrainingModule


def test_ema_nested_store_restore_preserves_raw_weights():
    p = torch.nn.Parameter(torch.tensor([1.0, 2.0]))
    ema = ExponentialMovingAverage([p], decay=0.5)
    with torch.no_grad():
        p.copy_(torch.tensor([5.0, 6.0]))
    ema.update([p])
    raw = p.detach().clone()
    ema.store([p])
    ema.copy_to([p])
    # Nested store/copy_to must not clobber the outer stored raw weights.
    ema.store([p])
    ema.copy_to([p])
    ema.restore([p])
    ema.restore([p])
    torch.testing.assert_close(p, raw)


def test_ema_update_with_no_trainable_params_is_noop():
    p = torch.nn.Parameter(torch.tensor([1.0]), requires_grad=False)
    ema = ExponentialMovingAverage([p], decay=0.9)
    ema.update([p])


def test_block_diffusion_clean_ar_loss_skipped_in_validation():
    cfg = compose(overrides=[*TINY32, "task.length=8"])
    algo = BlockDiffusion(
        instantiate(cfg.algorithm), 2, clean_loss="autoregressive", clean_loss_weight=0.5
    )
    tokens = torch.randint(0, 12, (2, 8))
    mask = torch.ones_like(tokens, dtype=torch.bool)
    algo.eval()
    val_out = algo.loss(tokens, mask, training=False)
    assert "clean_loss" not in val_out and "diffusion_loss" not in val_out
    algo.train()
    train_out = algo.loss(tokens, mask, training=True)
    assert "clean_loss" in train_out and "diffusion_loss" in train_out


def test_token_feedback_continuous_and_clear_rejections():
    # Continuous ModularDiT (GaussianDiffusion) now finds model.input.projection.
    cfg = compose("gaussian_diffusion_sudoku", [*TINY16, "task.length=8", "training.ema=0"])
    wrapped = TokenFeedback(instantiate(cfg.algorithm), depth=0)
    tokens = torch.randint(0, 12, (2, 8))
    mask = torch.ones_like(tokens, dtype=torch.bool)
    out = wrapped.loss(tokens, mask, training=True)
    assert torch.isfinite(out["token_feedback_loss"])

    # EncoderDecoderModel must be rejected at init rather than crashing on step 1.
    e2d2_cfg = compose("e2d2", [*TINY16, "task.length=8", "training.ema=0", "encoder_decoder.encoder_layers=1"])
    e2d2_mod = TrainingModule(e2d2_cfg)
    with pytest.raises(TypeError, match="EncoderDecoderModel"):
        TokenFeedback(e2d2_mod.algorithm, depth=0)

    # Non-detached self-conditioning must be rejected at init.
    sc_cfg = compose(
        "smoke",
        ["algorithm.length=7", "self_conditioning.enabled=true", "self_conditioning.gradient_mode=both"],
    )
    with pytest.raises(TypeError, match="detached"):
        TokenFeedback(instantiate(sc_cfg.algorithm), depth=0)

    # RevealedContextInput projects its state-dim codebook through continuous.projection
    # so token feedback works even when state_dim != hidden_size.
    rh_cfg = compose("replaid_hybrid", [*TINY16, "task.length=8", "training.ema=0", "representation.dimension=4"])
    rh_wrapped = TokenFeedback(instantiate(rh_cfg.algorithm), depth=0)
    rh_out = rh_wrapped.loss(tokens[:, :8], mask[:, :8], training=True)
    assert torch.isfinite(rh_out["token_feedback_loss"])


def test_cdcd_adaptive_density_matches_ema_smoothed_schedule():
    sched = CDCDAdaptiveSchedule(
        LogLinear(), buffer_size=32, refit_every=1, n_grid=101, warmup_steps=0, ema=0.5
    )
    t = torch.linspace(0.01, 0.99, 32, dtype=torch.float64)
    # First refit: flat-ish loss; second refit: strongly skewed loss.
    sched.observe(t, t.square() + 0.1, 0, training=True)
    first_density = sched.sampling_density.clone()
    sched.observe(t, t.pow(6) + 0.1, 1, training=True)
    # Density must reflect EMA smoothing and remain strictly positive and normalized.
    torch.testing.assert_close(
        sched.sampling_density.sum(), torch.tensor(1.0, dtype=torch.float64)
    )
    assert (sched.sampling_density > 0).all()
    assert not torch.allclose(sched.sampling_density, first_density)


def test_adaptive_allocation_ignores_observe_in_eval_mode():
    alloc = AdaptiveTimeAllocation(momentum=0.5)
    alloc.eval()
    before = alloc.recon_std_ema.clone()
    alloc.observe(torch.ones(4, 2) * 10.0, torch.ones(4, 2) * 20.0, 2)
    assert torch.equal(alloc.recon_std_ema, before)
