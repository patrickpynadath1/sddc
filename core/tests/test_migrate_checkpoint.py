"""Tests for offline pre-refactor checkpoint migration (scripts/migrate_checkpoint.py)."""

from collections import OrderedDict
import copy
import json

from omegaconf import OmegaConf
import pytest
import torch

from core.sweeps.configuration import compose
from core.tests.networks import TINY16_MAP
from core.training.checkpoints import load_weights
from core.training.module import TrainingModule
from scripts.migrate_checkpoint import (
    migrate_checkpoint_dict,
    migrate_config_dict,
    migrate_file,
    rename_state_key,
    verify_migrated,
)


def _legacy_hybrid_config(preset, extra=None):
    """Build a synthetic pre-refactor resolved config with views under model.views."""
    overrides = {**TINY16_MAP, "task.length": 8, "training.ema": 0.9, **(extra or {})}
    cfg = OmegaConf.to_container(compose(preset, overrides), resolve=True)
    # Invert unified config back into pre-refactor layout (model.views + noisy_inputs).
    alg = cfg["algorithm"]
    model = cfg["model"]
    views = alg.pop("views")
    model_input = model.pop("input")
    inputs = model_input["inputs"]
    if isinstance(views, dict):
        legacy_views = {}
        for key in views:
            legacy_views[key] = _make_legacy_view(views[key], inputs[key], model["hidden_size"])
    else:
        legacy_views = [
            _make_legacy_view(v, inp, model["hidden_size"])
            for v, inp in zip(views, inputs)
        ]
    model["views"] = legacy_views
    model["fusion"] = model_input.get("fusion")
    alg["_target_"] = "core.modifiers.hybrid.training.HybridDiffusion"
    alg["model"] = copy.deepcopy(model)
    cfg["compile"] = True
    return cfg


def _make_legacy_view(view_cfg, slot_cfg, hidden_size):
    legacy = copy.deepcopy(view_cfg)
    legacy["_target_"] = "core.modifiers.hybrid.views.DiffusionView"
    slot_target = slot_cfg["_target_"]
    if slot_target.endswith(".TokenInput"):
        legacy["representation"] = {
            "_target_": "core.representations.noisy_inputs.TokenRepresentation",
            "vocab_size": slot_cfg["vocab_size"],
            "hidden_size": hidden_size,
            "scale": slot_cfg.get("scale", 1.0),
            "normalize": slot_cfg.get("normalize", False),
        }
    elif slot_target.endswith(".SimplexInput"):
        legacy["representation"] = {
            "_target_": "core.representations.noisy_inputs.SimplexRepresentation",
            "vocab_size": slot_cfg["vocab_size"],
            "hidden_size": hidden_size,
            "scale": slot_cfg.get("scale", 1.0),
            "normalize": slot_cfg.get("normalize", False),
            "state_precision": view_cfg["representation"].get("state_precision", "float32"),
            "projection_precision": slot_cfg.get("precision", "legacy"),
            "projection_chunk_size": slot_cfg.get("chunk_size", 0),
        }
    elif slot_target.endswith(".EmbeddedProjectionInput"):
        legacy["representation"] = {
            "_target_": "core.representations.noisy_inputs.ProjectedRepresentation",
            "state_dim": slot_cfg["state_dim"],
            "hidden_size": hidden_size,
            "scale": slot_cfg.get("scale", 1.0),
            "precondition": slot_cfg.get("preconditioning", "gaussian") != "none",
            "bias": slot_cfg.get("bias", True),
            "embedding_projection": True,
            "state_representation": copy.deepcopy(view_cfg["representation"]),
        }
    elif slot_target.endswith(".LinearInput"):
        legacy["representation"] = {
            "_target_": "core.representations.noisy_inputs.ProjectedRepresentation",
            "state_dim": slot_cfg["state_dim"],
            "hidden_size": hidden_size,
            "scale": slot_cfg.get("scale", 1.0),
            "precondition": slot_cfg.get("preconditioning", "none") != "none",
            "bias": slot_cfg.get("bias", True),
            "embedding_projection": False,
            "state_representation": copy.deepcopy(view_cfg["representation"]),
        }
    elif slot_target.endswith(".CANDIContinuousInput"):
        legacy["representation"] = {
            "_target_": "core.representations.noisy_inputs.CANDIRepresentation",
            "state_dim": slot_cfg["state_dim"],
            "scale": slot_cfg.get("scale", 0.5),
        }
    return legacy


def _build_legacy_hybrid_checkpoint(preset, extra=None):
    """Create a realistic pre-refactor checkpoint dict with positional EMA and old keys."""
    legacy_cfg = _legacy_hybrid_config(preset, extra)
    migrated_cfg = migrate_config_dict(legacy_cfg)
    torch.manual_seed(7)
    module = TrainingModule(OmegaConf.create(migrated_cfg))
    with torch.no_grad():
        for p in module.algorithm.parameters():
            p.normal_()
    sd = module.state_dict()

    # Reconstruct pre-refactor state_dict ordering: model.input.views.* comes FIRST
    # (before model.time.*), followed by optional duplicate feedback_table.*, then rest.
    view_entries = OrderedDict()
    rest_entries = OrderedDict()
    for key, tensor in sd.items():
        if key.startswith("algorithm.model.input.inputs."):
            rest = key[len("algorithm.model.input.inputs.") :]
            idx, suffix = rest.split(".", 1)
            if suffix == "embedding.embedding":
                old_key = f"algorithm.model.input.views.{idx}.representation.embedding"
            elif suffix == "embedding":
                old_key = f"algorithm.model.input.views.{idx}.representation.input_embedding"
            elif suffix.startswith("projection."):
                old_key = f"algorithm.model.input.views.{idx}.representation.{suffix}"
            else:
                raise AssertionError(key)
            view_entries[old_key] = tensor.clone()
        elif key.startswith("algorithm.views."):
            rest = key[len("algorithm.views.") :]
            idx, suffix = rest.split(".", 1)
            if suffix.startswith("representation."):
                rep_suffix = suffix[len("representation.") :]
                old_key = (
                    f"algorithm.model.input.views.{idx}.representation.state_representation.{rep_suffix}"
                )
            else:
                old_key = f"algorithm.model.input.views.{idx}.{suffix}"
            view_entries[old_key] = tensor.clone()
        else:
            rest_entries[key] = tensor.clone()

    old_sd = OrderedDict()
    # Order view keys by view index, mimicking old ViewsInput.views ModuleList order.
    for k in sorted(view_entries, key=lambda s: int(s.split(".")[4])):
        old_sd[k] = view_entries[k]
    # Add a duplicate feedback_table alias to verify it is dropped cleanly.
    first_view_key = next(iter(old_sd))
    old_sd["algorithm.model.input.feedback_table." + first_view_key.split(".", 5)[-1]] = old_sd[
        first_view_key
    ].clone()
    old_sd.update(rest_entries)

    # Positional EMA shadow list matching old trainable parameter order.
    trainable_names = {
        name for name, p in module.algorithm.named_parameters() if p.requires_grad
    }
    shadows_by_name = {}
    positional_shadows = []
    seen = set()
    for old_key, tensor in old_sd.items():
        new_key = rename_state_key(old_key, migrated_cfg)
        if new_key is None:
            continue
        alg_key = new_key.removeprefix("algorithm.")
        if alg_key in trainable_names and alg_key not in seen:
            seen.add(alg_key)
            shadow = tensor.clone() + 0.25
            shadows_by_name[alg_key] = shadow
            positional_shadows.append(shadow)

    ckpt = {
        "core_format_version": 1,
        "global_step": 42,
        "state_dict": old_sd,
        "hyper_parameters": {"config": legacy_cfg},
        "ema": {"decay": 0.9, "num_updates": 42, "shadow_params": positional_shadows},
    }
    return ckpt, module, shadows_by_name


@pytest.mark.parametrize(
    "preset,extra",
    [
        ("hybrid", {"self_conditioning.enabled": True}),
        ("corruption_factorial", {"self_conditioning.enabled": True}),
        ("candi_hybrid", {}),
        ("uniform_simplex_hybrid", {}),
    ],
)
def test_migrate_pre_refactor_hybrid_checkpoints_strictly_loads_and_matches(
    preset, extra, tmp_path
):
    ckpt, expected_module, expected_shadows = _build_legacy_hybrid_checkpoint(preset, extra)
    src = tmp_path / f"{preset}.ckpt"
    dst = tmp_path / f"{preset}_migrated.ckpt"
    torch.save(ckpt, src)

    summary = migrate_file(src, dst, verify=True)
    assert summary["changed"] is True
    assert summary["ema_converted"] is True
    assert summary["renamed_keys"] > 0

    loaded_ckpt = torch.load(dst, map_location="cpu", weights_only=False)
    target = TrainingModule(OmegaConf.create(loaded_ckpt["hyper_parameters"]["config"]))
    assert load_weights(target, str(dst), allow_config_mismatch=False) == 42
    for name, expected in expected_module.algorithm.state_dict().items():
        torch.testing.assert_close(target.algorithm.state_dict()[name], expected, msg=name)
    assert set(target.ema.shadow_params) == set(expected_shadows)
    for name, expected in expected_shadows.items():
        torch.testing.assert_close(target.ema.shadow_params[name], expected, msg=name)

    # Idempotency: migrating the already-migrated checkpoint is a clean no-op.
    second_migrated, second_summary, _ = migrate_checkpoint_dict(loaded_ckpt)
    assert second_summary["changed"] is False
    assert second_summary["renamed_keys"] == 0
    assert second_summary["dropped_keys"] == 0
    assert second_summary["ema_converted"] is False


def test_migrate_legacy_mdlm_bind_views_and_block_wrapper(tmp_path):
    cfg = OmegaConf.to_container(
        compose(
            "e2d2",
            {
                **TINY16_MAP,
                "task.length": 8,
                "block_diffusion.block_size": 4,
                "encoder_decoder.encoder_layers": 1,
                "training.ema": 0.9,
            },
        ),
        resolve=True,
    )
    torch.manual_seed(3)
    source = TrainingModule(OmegaConf.create(cfg))
    old_sd = OrderedDict()
    for key, tensor in source.state_dict().items():
        old_key = key.replace(
            "input.embedding.embedding", "input.views.0.representation.embedding"
        )
        old_sd[old_key] = tensor.clone()
    positional_ema = [
        p.detach().clone() + 0.1
        for _, p in source.algorithm.named_parameters()
        if p.requires_grad
    ]
    ckpt = {
        "core_format_version": 1,
        "global_step": 10,
        "state_dict": old_sd,
        "hyper_parameters": {"config": {**cfg, "compile": True}},
        "ema": {"decay": 0.9, "num_updates": 10, "shadow_params": positional_ema},
    }
    src = tmp_path / "e2d2.ckpt"
    dst = tmp_path / "e2d2_new.ckpt"
    torch.save(ckpt, src)

    summary = migrate_file(src, dst, verify=True)
    assert summary["renamed_keys"] == 1
    assert summary["ema_converted"] is True
    assert verify_migrated(dst, migrate_config_dict(cfg)) == 10


def test_migrate_legacy_own_views_and_replaid_hybrid_keys():
    rh_cfg = OmegaConf.to_container(compose("replaid_hybrid", TINY16_MAP), resolve=True)
    assert (
        rename_state_key("algorithm.own_views.0.schedule.gamma_min", rh_cfg)
        == "algorithm.views.0.schedule.gamma_min"
    )
    assert (
        rename_state_key("algorithm.model.input.views.0.representation.table", rh_cfg)
        == "algorithm.views.0.representation.table"
    )
    assert (
        rename_state_key("algorithm.model.input.views.1.schedule.clock.width_raw", rh_cfg)
        is None
    )
    assert (
        rename_state_key("algorithm.model.input.views.0.schedule.clock.width_raw", rh_cfg)
        == "algorithm.views.0.schedule.gamma_delta_raw"
    )
    assert (
        rename_state_key("algorithm.time_map.ema_logits", rh_cfg)
        == "algorithm.time_sampler.ema_logits"
    )


def test_migrate_legacy_cdcd_time_map_to_cdcd_time_sampler():
    legacy_cfg = _legacy_hybrid_config("corruption_factorial")
    legacy_cfg["algorithm"]["time_map"] = {
        "_target_": "core.noise_schedules.learned_time_maps.CDCDTimeMap",
        "adaptive": True,
        "bins": 100,
        "min_bin_size": 1e-4,
        "learning_rate": 1e-3,
        "momentum": 0.99,
        "warmup": 1000,
        "refit_every": 1,
        "epsilon": 1e-3,
    }
    migrated = migrate_config_dict(legacy_cfg)
    assert "time_map" not in migrated["algorithm"]
    assert (
        migrated["algorithm"]["time_sampler"]["_target_"]
        == "core.time_sampling.cdcd.CDCDTimeSampler"
    )
    assert (
        migrated["time_sampler"]["_target_"]
        == "core.time_sampling.cdcd.CDCDTimeSampler"
    )
    assert migrated["algorithm"]["time_sampler"]["antithetic"] is True


def test_migrate_directory_updates_metadata_and_sha256_fingerprint(tmp_path):
    ckpt, _, _ = _build_legacy_hybrid_checkpoint("corruption_factorial")
    cand = tmp_path / "candidates" / "abc"
    ckpt_dir = cand / "training" / "checkpoints"
    ckpt_dir.mkdir(parents=True)
    ckpt_path = ckpt_dir / "best.ckpt"
    torch.save(ckpt, ckpt_path)
    eval_cfg_path = cand / "training" / "evaluation-config.yaml"
    eval_cfg_path.write_text(OmegaConf.to_yaml(OmegaConf.create(ckpt["hyper_parameters"]["config"])))
    trained_path = cand / "trained.json"
    trained_path.write_text(
        json.dumps(
            {
                "checkpoint": str(ckpt_path),
                "fingerprint": {"mtime_ns": 123, "size": 456},
            }
        )
    )

    migrate_file(ckpt_path, in_place=True, verify=True)
    from scripts.migrate_checkpoint import _migrate_yaml_file, _update_trained_json

    assert _migrate_yaml_file(eval_cfg_path) is True
    assert _update_trained_json(trained_path, ckpt_path) is True
    updated = json.loads(trained_path.read_text())
    assert "sha256" in updated["fingerprint"]
    assert updated["fingerprint"]["size"] == ckpt_path.stat().st_size
