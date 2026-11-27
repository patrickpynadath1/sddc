"""Evaluation must not silently pair weights with a different parameter-free recipe."""

from types import SimpleNamespace

from omegaconf import OmegaConf
import pytest

from core.training.checkpoints import check_recipe, recipe_mismatches


def recipe(**changes):
    algorithm = {
        "_target_": "core.algorithms.mdlm.MDLM",
        "schedule": {"_target_": "LogLinear", "epsilon": 1e-3},
        "predictor": {"temperature": 1.0, "top_k": 0, "mask_index": 11},
        "time_sampler": {"antithetic": True},
        "time_conditioning": False,
    }
    config = OmegaConf.create(algorithm)
    for key, value in changes.items():
        OmegaConf.update(config, key, value)
    return {"algorithm": OmegaConf.to_container(config), "sampler": {"steps": 8}}


def test_inference_knobs_may_differ():
    saved = recipe()
    current = recipe(**{"predictor.temperature": 0.5, "time_sampler.antithetic": False})
    current["sampler"] = {"steps": 64}
    assert recipe_mismatches(saved, current) == []


def test_parameter_free_recipe_changes_are_reported():
    saved = recipe()
    current = recipe(**{"schedule.epsilon": 0.0, "time_conditioning": True})
    assert recipe_mismatches(saved, current) == [
        "algorithm.schedule.epsilon",
        "algorithm.time_conditioning",
    ]
    module = SimpleNamespace(config=OmegaConf.create(current))
    checkpoint = {"hyper_parameters": {"config": saved}}
    with pytest.raises(ValueError, match="different recipe"):
        check_recipe(module, checkpoint)
    assert check_recipe(module, checkpoint, allow_mismatch=True)
    assert check_recipe(module, {}) == []


def test_ema_name_keyed_validation_and_decay_preservation():
    import torch
    from torch import nn
    from core.training.ema import ExponentialMovingAverage

    model = nn.Sequential(nn.Linear(4, 3), nn.Linear(3, 2))
    ema = ExponentialMovingAverage(model.named_parameters(), decay=0.95)
    saved = ema.state_dict()
    assert isinstance(saved["shadow_params"], dict)
    assert set(saved["shadow_params"]) == {n for n, _ in model.named_parameters()}

    # Loading into an EMA with a different decay preserves the new decay.
    ema_new = ExponentialMovingAverage(model.named_parameters(), decay=0.8)
    ema_new.load_state_dict(saved)
    assert ema_new.decay == 0.8

    # Renamed or wrong-shape shadow parameters fail explicitly.
    bad_names = {**saved, "shadow_params": {"wrong": torch.zeros(1)}}
    with pytest.raises(ValueError, match="name mismatch"):
        ema_new.load_state_dict(bad_names)
    bad_shape = {
        **saved,
        "shadow_params": {**saved["shadow_params"], "0.weight": torch.zeros(1, 1)},
    }
    with pytest.raises(ValueError, match="shape mismatch"):
        ema_new.load_state_dict(bad_shape)
    # Positional legacy lists are rejected explicitly.
    with pytest.raises(ValueError, match="name-keyed mapping"):
        ema_new.load_state_dict({**saved, "shadow_params": list(saved["shadow_params"].values())})


def test_load_weights_checks_recipe_before_mutating_module(tmp_path):
    import torch
    from core.sweeps import compose
    from core.training.checkpoints import load_weights
    from core.training.module import TrainingModule

    cfg_a = compose("smoke", ["algorithm.time_conditioning=false"])
    cfg_b = compose("smoke", ["algorithm.time_conditioning=true"])
    mod_a = TrainingModule(cfg_a)
    mod_b = TrainingModule(cfg_b)
    with torch.no_grad():
        for p in mod_a.parameters():
            p.fill_(1.25)
        for p in mod_b.parameters():
            p.fill_(-0.5)
    before = {k: v.clone() for k, v in mod_b.state_dict().items()}
    ckpt = {
        "core_format_version": 1,
        "global_step": 3,
        "state_dict": mod_a.state_dict(),
        "hyper_parameters": {"config": OmegaConf.to_container(mod_a.config, resolve=True)},
    }
    mod_a.on_save_checkpoint(ckpt)
    path = tmp_path / "mismatch.ckpt"
    torch.save(ckpt, path)
    with pytest.raises(ValueError, match="different recipe"):
        load_weights(mod_b, path)
    for key, value in before.items():
        assert torch.equal(mod_b.state_dict()[key], value), key


def test_spherical_posterior_velocity_handles_antipodes_and_matches_log_map():
    import torch
    from core.processes.spherical import log_map, posterior_velocity, sphere_normalize

    torch.manual_seed(0)
    state = sphere_normalize(torch.tensor([[[1.0, 0.0, 0.0, 0.0]]], dtype=torch.float64))
    embeddings = sphere_normalize(
        torch.tensor(
            [
                [1.0, 0.0, 0.0, 0.0],   # coincident (angle = 0)
                [-1.0, 0.0, 0.0, 0.0],  # antipodal (angle = pi)
                [0.0, 1.0, 0.0, 0.0],   # orthogonal (angle = pi/2)
                [0.3, -0.4, 0.5, 0.7],  # generic
            ],
            dtype=torch.float64,
        )
    )
    probs = torch.tensor([[[0.15, 0.25, 0.35, 0.25]]], dtype=torch.float64)
    actual = posterior_velocity(state, embeddings, probs, mode="exact", eps=1e-6)
    expected = sum(
        probs[0, 0, i] * log_map(state, embeddings[i : i + 1].unsqueeze(0), eps=1e-6)
        for i in range(len(embeddings))
    )
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
