"""Causal cache equivalence and absorbing D3PM objective/lifecycle checks."""

from contextlib import nullcontext
import pytest
import torch
from hydra.utils import instantiate
from core.models.causal import CausalDiT
from core.objectives.d3pm import D3PMAbsorbingObjective
from core.samplers.autoregressive import AutoregressiveSampler
from core.sweeps.configuration import compose
from core.training.module import TrainingModule
from core.tests.networks import TINY32_2BLOCKS


def config(method, *extra):
    args = [
        *TINY32_2BLOCKS,
        "algorithm.length=10",
        "data.cache_dir=/tmp/core_ar_d3pm",
        "output_dir=/tmp/core_ar_d3pm",
        "training.warmup_steps=0",
    ]
    if method == "d3pm_absorb":
        args += ["model.cond_dim=16", "time_sampler.steps=10", "sampler.steps=4"]
    return compose(method, args + list(extra))


def model(device="cpu"):
    net = (
        CausalDiT(13, hidden_size=32, n_heads=4, n_blocks=2, dropout=0)
        .to(device)
        .eval()
    )
    with torch.no_grad():
        # A zero output head would hide attention/cache mistakes.
        net.output_layer.linear.weight.normal_(std=0.2)
    return net


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("mixed", [False, True])
def test_cached_chunks_match_full_logits_and_are_causal(device, mixed):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    net = model(device)
    tokens = torch.randint(0, 13, (2, 9), device=device)
    amp = torch.autocast(device, dtype=torch.bfloat16) if mixed else nullcontext()
    with torch.no_grad(), amp:
        expected = net(tokens)
        cache = net.allocate_kv_cache(2, 9)
        parts = [
            net(tokens[:, :4], cache),
            net(tokens[:, 4:5], cache),
            net(tokens[:, 5:8], cache),
            net(tokens[:, 8:], cache),
        ]
        tolerance = 0.04 if mixed else 2e-6
        torch.testing.assert_close(
            torch.cat(parts, 1), expected, atol=tolerance, rtol=tolerance
        )
        assert cache.length == 9
        with pytest.raises(ValueError, match="capacity"):
            net(tokens[:, :1], cache)
        altered = tokens.clone()
        altered[:, 5:] = (altered[:, 5:] + 1) % 13
        torch.testing.assert_close(net(altered)[:, :5], expected[:, :5], atol=0, rtol=0)
        other = net.allocate_kv_cache(2, 9)
        assert other.layers[0].keys.data_ptr() != cache.layers[0].keys.data_ptr()
        torch.testing.assert_close(
            net(tokens[:, :3], other), expected[:, :3], atol=tolerance, rtol=tolerance
        )


def test_ar_cache_prefill_single_token_steps_and_ragged_prefixes():
    algo = instantiate(
        config("autoregressive", "parameterization.commitment=greedy").algorithm
    )
    with torch.no_grad():
        algo.model.output_layer.linear.weight.normal_(std=0.2)
    tokens = torch.randint(0, 12, (3, 10))
    mask = torch.zeros_like(tokens, dtype=torch.bool)
    mask[0, :3] = True
    mask[1, :5] = True
    mask[2, :3] = True
    lengths = []
    hook = algo.model.blocks[0].attn_qkv.register_forward_pre_hook(
        lambda module, args: lengths.append(args[0].shape[1])
    )
    cached, metadata = algo.generate(AutoregressiveSampler(), tokens, mask)
    hook.remove()
    uncached, reference = algo.generate(
        AutoregressiveSampler(use_cache=False), tokens, mask
    )
    assert torch.equal(cached, uncached)
    assert torch.equal(cached[mask], tokens[mask])
    assert lengths == [3] + [1] * 6 + [5] + [1] * 4
    assert metadata["tokens_processed"] < reference["tokens_processed"]
    assert metadata["nfe_per_sample"] == [7, 5, 7]
    with pytest.raises(ValueError, match="contiguous"):
        algo.generate(AutoregressiveSampler(), tokens, ~mask)


def test_ar_unconditional_bos_eos_and_shifted_training():
    algo = instantiate(config("ar").algorithm)
    tokens = torch.randint(0, 12, (2, 10))
    mask = torch.ones_like(tokens)
    loss = algo.loss(tokens, mask)["loss"]
    assert algo.loss(tokens, mask)["num_tokens"] == 18
    logits = algo.model(tokens[:, :-1])
    expected = torch.nn.functional.cross_entropy(logits.transpose(1, 2), tokens[:, 1:])
    torch.testing.assert_close(loss, expected)
    loss.backward()
    sampler = AutoregressiveSampler(bos_token_id=1, eos_token_id=2, pad_token_id=3)
    algo.predictor.commitment = "greedy"  # Sampling is forced by top-k independently.
    algo.predictor.top_k = 1
    with torch.no_grad():
        algo.model.output_layer.linear.bias[2] = 10
    result, stats = algo.generate(sampler, tokens, torch.zeros_like(tokens))
    assert result.tolist() == [[1, 2] + [3] * 8] * 2 and stats["nfe_per_sample"] == [
        1,
        1,
    ]
    with pytest.raises(ValueError, match="bos_token"):
        algo.generate(AutoregressiveSampler(), tokens, torch.zeros_like(tokens))


def test_d3pm_matches_exact_categorical_kl_and_is_nonnegative():
    torch.manual_seed(0)
    raw = torch.randn(2, 4, 5, requires_grad=True)
    prediction = raw.log_softmax(-1)
    reconstruction = torch.randn(2, 4, 5).log_softmax(-1)
    state = torch.tensor([[4, 0, 4, 1], [4, 4, 2, 4]])
    targets = torch.randint(0, 4, (2, 4))
    keep = torch.tensor([0.7, 0.3])
    T = 10
    dt = 1 / T
    time = (1 - keep[:, None]).clamp(0, 1 - 1e-4)
    # Brute-force discrete KL(q(x_s | x_t=M, x_0) || p_theta(x_s | x_t=M))
    # from the unnormalized D3PM parameterization over all V+1 classes.
    probs = prediction.exp()
    p_mask = probs[..., 4:5]
    p_data = probs[..., :4]
    u_data = dt * p_data
    u_mask = (time - dt)[..., None] * (1 - p_mask) + p_mask
    u_all = torch.cat([u_data, u_mask], dim=-1)
    p_rev = u_all / u_all.sum(-1, keepdim=True)
    q_rev = torch.zeros_like(p_rev)
    q_rev.scatter_(-1, targets[..., None], (dt / time)[..., None].expand_as(targets[..., None]))
    q_rev[..., 4] = (1 - dt / time).expand_as(targets)
    kl = (q_rev * (q_rev.clamp_min(1e-30).log() - p_rev.clamp_min(1e-30).log())).sum(-1)
    expected = -reconstruction.gather(-1, targets[..., None]).squeeze(-1) + T * kl * state.eq(4)

    objective = D3PMAbsorbingObjective(4, T)
    actual = objective(prediction, state, targets, keep, reconstruction)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), raw, retain_graph=True)[0],
        torch.autograd.grad(expected.sum(), raw, retain_graph=True)[0],
        atol=1e-5,
        rtol=1e-5,
    )
    # First step (t == dt) must be finite forward and backward.
    first = objective(prediction, state, targets, torch.full((2,), 0.9), reconstruction)
    assert torch.isfinite(first).all()
    first_grad = torch.autograd.grad(first.sum(), raw)[0]
    assert torch.isfinite(first_grad).all()
    # Gibbs' inequality: KL term must stay >= 0 even when model puts ~100% mass on [MASK].
    adversarial = torch.full((1, 4, 5), -12.0)
    adversarial[..., 4] = 0.0
    adversarial = adversarial.log_softmax(-1)
    zero_recon = torch.zeros_like(adversarial)
    kl_only = objective(
        adversarial,
        torch.full((1, 4), 4),
        torch.zeros((1, 4), dtype=torch.long),
        torch.tensor([0.1]),
        zero_recon,
    )
    assert (kl_only >= -1e-5).all()


@pytest.mark.parametrize("method", ["autoregressive", "d3pm_absorb"])
def test_configs_optimizer_checkpoint_and_generation(method):
    cfg = config(method)
    module = TrainingModule(cfg)
    algo = module.algorithm
    tokens = torch.randint(0, 12, (2, 10))
    mask = torch.ones_like(tokens)
    mask[:, :3] = 0
    optimizer = module.configure_optimizers()["optimizer"]
    loss = algo.loss(tokens, mask, training=True)["loss"]
    assert torch.isfinite(loss)
    loss.backward()
    assert all(
        torch.isfinite(p.grad).all() for p in algo.parameters() if p.grad is not None
    )
    optimizer.step()
    restored = TrainingModule(cfg)
    restored.load_state_dict(module.state_dict())
    algo.eval()
    restored.algorithm.eval()
    torch.manual_seed(3)
    expected = algo.loss(tokens, mask)["loss"]
    torch.manual_seed(3)
    actual = restored.algorithm.loss(tokens, mask)["loss"]
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    result, stats = algo.generate(instantiate(cfg.sampler), tokens, ~mask.bool())
    assert torch.equal(result[:, :3], tokens[:, :3]) and result.shape == tokens.shape
    if method == "d3pm_absorb":
        assert not result.eq(algo.process.mask_index).any()
        times = algo.time_sampler.sample(20, "cpu")
        torch.testing.assert_close(times * 10, (times * 10).round())
        assert times.min() > 0 and times.max() <= 1
        # Unconstrained prediction must still learn reconstruction at clean inputs.
        clean = torch.zeros(2)
        reconstruction = algo.training_prediction(
            (tokens,), algo.points(clean, training=True), clean
        )
        assert (reconstruction.exp().gather(-1, tokens[..., None]) < 1).all()
    else:
        assert stats["cache_used"]


def test_ar_text8_token_space_excludes_native_mask_without_synthetic_class():
    cfg = config("autoregressive", "task=text8")
    algo = instantiate(cfg.algorithm)
    assert algo.model.vocab_size == 35
    output = algo.predictor.training_posterior(torch.zeros(1, 2, 35), None)
    assert output[..., 4].isneginf().all()
