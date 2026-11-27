from types import SimpleNamespace
import torch
import pytest
from core.modifiers.self_conditioning.session import prediction_session
from core.samplers.self_conditioning import BootstrapSession, BootstrapSelfConditioningSampler
from core.samplers.heun import HeunSampler

class FakeAlgorithm:
    prediction = SimpleNamespace(enabled=True, source='hidden')
    def __init__(self):
        self.seen = []
    def sampling_prediction(self, value, trajectory):
        self.seen.append(trajectory.conditioning)
        trajectory.update(value)
        return value
    greedy_prediction = sampling_prediction

def test_bootstrap_refreshes_at_every_solver_stage():
    algo = FakeAlgorithm()
    session = BootstrapSession(algo)
    session.prompt_mask = None
    assert prediction_session(session) is session
    with session.step():
        session.sampling_prediction(2)
        session.sampling_prediction(7)
    assert algo.seen == [None, 2, None, 7]

def test_bootstrap_heun_budget():
    sampler = BootstrapSelfConditioningSampler(HeunSampler())
    assert sampler.steps_for_nfe(66) == 16
    assert sampler.steps_for_nfe(258) == 64
    with pytest.raises(ValueError):
        sampler.steps_for_nfe(4)

def test_bootstrap_reports_actual_network_calls():
    class Inner:
        def sample(self, algo, tokens, mask):
            algo = prediction_session(algo)
            for i in range(self.steps + 1):
                algo.sampling_prediction(i)
            return tokens, {'nfe': self.steps + 1, 'nfe_per_sample':[self.steps + 1]}
    algo = FakeAlgorithm()
    wrapper = BootstrapSelfConditioningSampler(Inner(), steps=3)
    _, info = wrapper.sample(algo, torch.zeros(1,2), torch.zeros(1,2))
    assert len(algo.seen) == info['nfe'] == 8
    assert info['nfe_per_sample'] == [8]

@pytest.mark.parametrize("kind", ["euler", "heun"])
def test_bootstrap_updates_cached_solver_grid_without_mutating_inner(kind):
    from core.samplers.euler import EulerSampler
    inner = (EulerSampler if kind == "euler" else HeunSampler)(steps=32)
    seen_steps = []
    class GridProbe(type(inner)):
        def sample(self, algo, tokens, mask):
            seen_steps.append(self.time_grid.steps)
            calls = (len(self.time_grid(tokens.device)) - 1) * (2 if kind == "heun" else 1) + 1
            for i in range(calls):
                algo.sampling_prediction(i)
            return tokens, {"nfe": calls, "nfe_per_sample": [calls]}
    inner.__class__ = GridProbe
    wrapper = BootstrapSelfConditioningSampler(inner)
    wrapper.steps = wrapper.steps_for_nfe(10)
    _, info = wrapper.sample(FakeAlgorithm(), torch.zeros(1, 2), torch.zeros(1, 2))
    assert info["nfe"] == 10
    assert seen_steps == [wrapper.steps]
    # Wrapped sampler must not be mutated across calls.
    assert inner.steps == 32
    assert inner.time_grid.steps == 32


def test_bootstrap_works_on_discrete_mdlm_with_posterior_mean_sc():
    from unittest.mock import patch
    from hydra.utils import instantiate
    from core.samplers.ancestral import AncestralSampler
    from core.sweeps.configuration import compose
    from core.tests.networks import TINY16

    cfg = compose(
        "sudoku_hard",
        [*TINY16, "self_conditioning.enabled=true", "self_conditioning.source=posterior_mean", "training.ema=0"],
    )
    algo = instantiate(cfg.algorithm).eval()
    tokens = torch.randint(0, 12, (2, 10))
    prompt = torch.zeros_like(tokens, dtype=torch.bool)
    prompt[:, :2] = True
    inner = AncestralSampler(steps=3)
    sampler = BootstrapSelfConditioningSampler(inner, steps=3)
    with patch.object(algo.model, "forward", wraps=algo.model.forward) as calls:
        out, info = algo.generate(sampler, tokens, prompt)
    assert out.shape == tokens.shape
    assert torch.equal(out[prompt], tokens[prompt])
    assert info["nfe"] == calls.call_count == 8
    assert info["nfe_per_sample"] == [8, 8]


def test_prediction_session_posterior_mean_works_on_gaussian_view_algo():
    from hydra.utils import instantiate
    from core.sweeps.configuration import compose
    from core.tests.networks import TINY16

    cfg = compose(
        "gaussian_diffusion_sudoku",
        [*TINY16, "self_conditioning.enabled=true", "self_conditioning.source=posterior_mean", "training.ema=0"],
    )
    algo = instantiate(cfg.algorithm).eval()
    session = prediction_session(algo)
    tokens = torch.randint(0, 12, (2, 8))
    time = torch.full((2,), 0.5)
    path = algo.schedule(time)
    state = algo.representation.encode(tokens)
    mean = session.posterior_mean(state, time, path)
    assert mean.shape == state.shape and torch.isfinite(mean).all()
