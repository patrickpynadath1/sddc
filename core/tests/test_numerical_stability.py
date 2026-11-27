"""Regression tests for numerical stability and NaN-gradient edge cases."""

import torch

from core.noise_schedules.gaussian_path import GaussianPath
from core.noise_schedules.learned_log_snr import LinearLogSNRSchedule, PlaidGammaSchedule
from core.objectives.gaussian_elbo import GaussianELBO
from core.objectives.insertion import GapCountLoss
from core.objectives.score_entropy import AbsorbingScoreEntropy
from core.objectives.uniform import UniformDiffusionObjective
from core.objectives.weighting import ObjectiveContext
from core.parameterizations.plug_in import PlugInParameterization
from core.parameterizations.score import AbsorbingScoreParameterization
from core.representations.embedding import EmbeddingRepresentation
from core.time_sampling.adaptive_allocation import TimeAllocation
from core.time_sampling.importance import PiecewiseImportanceTimeSampler
from core.time_sampling.loss_derivative import LossDerivativeTimeSampler


def test_gaussian_elbo_zero_sigma_reconstruction_row_has_finite_grad():
    rep = EmbeddingRepresentation(4, 3)
    schedule = LinearLogSNRSchedule(-4.0, 4.0)
    raw = torch.randn(2, 3, 4, requires_grad=True)
    log_probs = raw.log_softmax(-1)
    tokens = torch.tensor([[0, 1, 2], [2, 3, 0]])
    # Row 0 is a t=0 reconstruction row with exact sigma == 0.
    path = GaussianPath(
        alpha=torch.tensor([1.0, 0.6]),
        sigma=torch.tensor([0.0, 0.8]),
        dalpha_dt=torch.tensor([-1.0, -1.0]),
        dsigma_dt=torch.tensor([1.0, 1.0]),
    )
    ctx = ObjectiveContext(
        time=torch.tensor([0.0, 0.5]),
        representations=(rep,),
        coefficients=(path,),
        schedules=(schedule,),
        time_draw=TimeAllocation(torch.tensor([0.0, 0.5]), reconstruction_count=1),
    )
    out = GaussianELBO()(log_probs, tokens, context=ctx)
    assert torch.isfinite(out.total).all()
    out.total.sum().backward()
    assert torch.isfinite(raw.grad).all()


def test_gap_count_loss_zero_expected_and_masked_positions_are_finite():
    expected = torch.tensor([[0.0, 1.5, 0.0]], requires_grad=True)
    counts = torch.tensor([[0.0, 2.0, 5.0]])
    mask = torch.tensor([[True, True, False]])
    loss = GapCountLoss()(expected, counts, mask, torch.tensor([1.0]))
    assert torch.isfinite(loss).all()
    loss.sum().backward()
    assert torch.isfinite(expected.grad).all()
    assert expected.grad[0, 2].item() == 0.0


def test_score_entropy_float64_alpha_and_large_sigma_parameterization():
    score_param = AbsorbingScoreParameterization()
    logits = torch.randn(2, 4, 5, requires_grad=True)
    state = torch.tensor([[4, 0, 4, 1], [4, 4, 2, 4]])
    scores = score_param(logits, state, torch.tensor([100.0, 200.0]))
    assert torch.isfinite(scores).all()
    scores.sum().backward()
    assert torch.isfinite(logits.grad).all()

    obj = AbsorbingScoreEntropy(mask_index=4, vocab_size=5)
    alpha = torch.tensor([[0.5], [0.8]], dtype=torch.float64)
    dalpha = torch.tensor([[-1.0], [-1.0]], dtype=torch.float64)
    out = obj(scores.detach(), state, torch.zeros_like(state), alpha, dalpha)
    assert torch.isfinite(out).all()


def test_uniform_plugin_bf16_and_clean_endpoint_are_finite():
    predictor = PlugInParameterization()
    logits = torch.randn(2, 4, 6, dtype=torch.bfloat16, requires_grad=True)
    log_p = predictor.training_plugin(logits)
    assert log_p.dtype == torch.float32
    obj = UniformDiffusionObjective(6)
    tokens = torch.randint(0, 6, (2, 4))
    # alpha_t == 1 with xt == x0 (clean endpoint) must stay finite.
    loss = obj(log_p, tokens, tokens, torch.ones(2, 1), -torch.ones(2, 1))
    assert torch.isfinite(loss).all()


def test_plaid_gamma_schedule_saturated_bias_and_inverted_endpoints():
    sched = PlaidGammaSchedule(-5.0, 5.0, hidden_dim=8)
    with torch.no_grad():
        sched.bias.fill_(50.0)
        sched.gamma_min.fill_(3.0)
        sched.gamma_max.fill_(1.0)
    t = torch.tensor([0.0, 0.5, 1.0], dtype=torch.float64)
    path = sched(t)
    assert torch.isfinite(path.alpha).all() and torch.isfinite(path.sigma).all()
    lo, hi = sched.bounds()
    assert hi > lo


def test_loss_derivative_and_importance_density_edge_cases():
    sampler = LossDerivativeTimeSampler(adaptive=True, buffer_size=8, warmup=0, refit_every=10)
    token_loss = torch.tensor([[1.0, float("nan")], [2.0, 3.0]])
    mask = torch.tensor([[1.0, 0.0], [1.0, 1.0]])
    sampler.observe(torch.tensor([0.2, 0.8]), token_loss, mask, step=1)
    assert int(sampler.count) == 2

    imp = PiecewiseImportanceTimeSampler(bins=4, uniform_mix=0.2)
    with torch.no_grad():
        imp.clock_logits.copy_(torch.tensor([3.0, 0.0, 0.0, -3.0]))
    # Negative values clamp to bin 0 rather than wrapping to the last bin.
    torch.testing.assert_close(
        imp.proposal_density(torch.tensor([-0.1], dtype=torch.float64)),
        imp.proposal_density(torch.tensor([0.0], dtype=torch.float64)),
    )
