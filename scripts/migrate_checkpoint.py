"""Offline migration tool for pre-refactor SDDC checkpoints and run directories.

Converts historical checkpoints saved before the unified ``algorithm.views`` +
pure neural ``model.input`` + name-keyed EMA refactor so they load strictly via
``core.training.checkpoints.load_weights(..., allow_config_mismatch=False)``
without any runtime compatibility shims.

Usage:
    # Dry-run inspect a single checkpoint
    uv run --locked python scripts/migrate_checkpoint.py path/to/best.ckpt --dry-run

    # Migrate a single checkpoint to a new file and verify strict load + forward pass
    uv run --locked python scripts/migrate_checkpoint.py path/to/best.ckpt --output migrated.ckpt --verify

    # Migrate a run/candidate directory in place (checkpoints + configs + trained.json)
    uv run --locked python scripts/migrate_checkpoint.py path/to/run_dir --in-place --update-metadata --verify
"""

import argparse
from collections import OrderedDict
import copy
import json
from pathlib import Path
import re
import sys

from omegaconf import OmegaConf
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.data.cache import file_sha256  # noqa: E402
from core.training.checkpoints import load_weights  # noqa: E402
from core.training.legacy_checkpoints import (  # noqa: E402
    legacy_recipe,
    migrate_legacy_config_dict,
    rename_replaid_key,
)
from core.training.module import TrainingModule  # noqa: E402

_VIEW_PREFIX_RE = re.compile(
    r"^(?P<alg>(?:algorithm\.)+)(?P<mod>(?:model\.)+)input\.views\.(?P<idx>\d+)\.(?P<rest>.+)$"
)
_FEEDBACK_RE = re.compile(
    r"^(?P<alg>(?:algorithm\.)+)(?P<mod>(?:model\.)+)input\.feedback_table\."
)
_OWN_VIEWS_RE = re.compile(r"^(?P<alg>(?:algorithm\.)+)own_views\.(?P<rest>.+)$")
_TIME_MAP_RE = re.compile(r"^(?P<alg>(?:algorithm\.)+)time_map\.(?P<rest>.+)$")
_TIME_EMBEDDER_RE = re.compile(
    r"^(?P<alg>(?:algorithm\.)+)(?P<mod>(?:model\.)+)time\.embedder\."
)


def _split_noisy_view(view_cfg):
    """Split a pre-refactor hybrid view into (pure DiffusionView, pure neural input slot)."""
    view = copy.deepcopy(view_cfg)
    if view.get("_target_") == "core.modifiers.hybrid.views.DiffusionView":
        view["_target_"] = "core.algorithms.views.DiffusionView"
    rep = view.get("representation") or {}
    target = rep.get("_target_", "")

    if target == "core.representations.noisy_inputs.TokenRepresentation":
        pure_rep = {
            "_target_": "core.representations.tokens.TokenRepresentation",
            "vocab_size": rep["vocab_size"],
        }
        slot = {
            "_target_": "core.models.inputs.TokenInput",
            "_partial_": True,
            "vocab_size": rep["vocab_size"],
            "scale": rep.get("scale", 1.0),
            "normalize": rep.get("normalize", False),
        }
    elif target == "core.representations.noisy_inputs.SimplexRepresentation":
        pure_rep = {
            "_target_": "core.representations.simplex_state.SimplexStateRepresentation",
            "vocab_size": rep["vocab_size"],
            "state_precision": rep.get("state_precision", "float32"),
        }
        slot = {
            "_target_": "core.models.inputs.SimplexInput",
            "_partial_": True,
            "vocab_size": rep["vocab_size"],
            "precision": rep.get("projection_precision", "legacy"),
            "chunk_size": rep.get("projection_chunk_size", 0),
            "scale": rep.get("scale", 1.0),
            "normalize": rep.get("normalize", False),
        }
    elif target == "core.representations.noisy_inputs.ProjectedRepresentation":
        pure_rep = copy.deepcopy(rep["state_representation"])
        precond = "gaussian" if rep.get("precondition", True) else "none"
        if rep.get("embedding_projection", False):
            slot = {
                "_target_": "core.models.inputs.EmbeddedProjectionInput",
                "_partial_": True,
                "state_dim": rep["state_dim"],
                "preconditioning": precond,
                "bias": rep.get("bias", True),
                "scale": rep.get("scale", 1.0),
            }
        else:
            slot = {
                "_target_": "core.models.inputs.LinearInput",
                "_partial_": True,
                "state_dim": rep["state_dim"],
                "preconditioning": precond,
                "bias": rep.get("bias", True),
                "scale": rep.get("scale", 1.0),
            }
    elif target == "core.representations.noisy_inputs.CANDIRepresentation":
        pure_rep = {
            "_target_": "core.representations.one_hot.OneHotRepresentation",
            "vocab_size": rep["state_dim"],
        }
        slot = {
            "_target_": "core.models.inputs.CANDIContinuousInput",
            "state_dim": rep["state_dim"],
            "scale": rep.get("scale", 0.5),
        }
    else:
        return view, None

    view["representation"] = pure_rep
    return view, slot


def _migrate_views_container(views_container):
    """Split a dict or list of pre-refactor hybrid views into (pure_views, branch_inputs)."""
    if isinstance(views_container, dict):
        pure_views = {}
        branch_inputs = {}
        for key, view_cfg in views_container.items():
            pure, slot = _split_noisy_view(view_cfg)
            pure_views[key] = pure
            if slot is not None:
                branch_inputs[key] = slot
        return pure_views, branch_inputs
    if isinstance(views_container, list):
        pure_views = []
        branch_inputs = []
        for view_cfg in views_container:
            pure, slot = _split_noisy_view(view_cfg)
            pure_views.append(pure)
            if slot is not None:
                branch_inputs.append(slot)
        return pure_views, branch_inputs
    raise TypeError(f"Unsupported views container type: {type(views_container).__name__}")


def _rewrite_optimizer_patterns(cfg):
    optimizer = cfg.get("optimizer")
    if not isinstance(optimizer, dict):
        return
    groups = optimizer.get("groups")
    if not isinstance(groups, list):
        return
    for group in groups:
        if not isinstance(group, dict) or not isinstance(group.get("patterns"), list):
            continue
        rewritten = []
        for pattern in group["patterns"]:
            if isinstance(pattern, str):
                pattern = pattern.replace("model.input.views.", "views.")
                pattern = pattern.replace("own_views.", "views.")
            rewritten.append(pattern)
        group["patterns"] = rewritten


def _migrate_model_and_algorithm(model_cfg, algorithm_cfg):
    """Migrate one (model, algorithm) pair in place; return True if modified."""
    changed = False
    if algorithm_cfg.get("_target_") == "core.modifiers.hybrid.training.HybridDiffusion":
        algorithm_cfg["_target_"] = "core.algorithms.diffusion.DiffusionAlgorithm"
        changed = True

    time_map = algorithm_cfg.get("time_map")
    if (
        isinstance(time_map, dict)
        and time_map.get("_target_")
        == "core.noise_schedules.learned_time_maps.CDCDTimeMap"
    ):
        old_ts = algorithm_cfg.get("time_sampler") or {}
        cdcd_ts = {
            "_target_": "core.time_sampling.cdcd.CDCDTimeSampler",
            **{k: v for k, v in time_map.items() if k != "_target_"},
            "antithetic": old_ts.get("antithetic", True),
        }
        algorithm_cfg.pop("time_map")
        algorithm_cfg["time_sampler"] = cdcd_ts
        changed = True

    if isinstance(model_cfg, dict) and "views" in model_cfg and model_cfg["views"]:
        old_views = model_cfg.pop("views")
        fusion = model_cfg.pop("fusion", None)
        pure_views, branch_inputs = _migrate_views_container(old_views)
        model_cfg["input"] = {
            "_target_": "core.models.inputs.MultiViewInput",
            "_partial_": True,
            "inputs": branch_inputs,
            "fusion": fusion,
        }
        algorithm_cfg["views"] = pure_views
        changed = True

    model_input = model_cfg.get("input") if isinstance(model_cfg, dict) else None
    if isinstance(model_input, dict) and "views" in model_input and model_input["views"]:
        old_views = model_input.pop("views")
        pure_views, _ = _migrate_views_container(old_views)
        algorithm_cfg["views"] = pure_views
        changed = True

    if isinstance(algorithm_cfg.get("views"), (dict, list)):
        views = algorithm_cfg["views"]
        items = views.values() if isinstance(views, dict) else views
        for view in items:
            if (
                isinstance(view, dict)
                and view.get("_target_") == "core.modifiers.hybrid.views.DiffusionView"
            ):
                view["_target_"] = "core.algorithms.views.DiffusionView"
                changed = True

    return changed


def migrate_config_dict(raw_config):
    """Translate a pre-refactor resolved or unresolved config dict to the unified schema."""
    if raw_config is None:
        return None
    if legacy_recipe(raw_config) is not None:
        return migrate_legacy_config_dict(raw_config)

    cfg = copy.deepcopy(raw_config)
    if "compile" in cfg:
        compile_flag = cfg.pop("compile")
        training = cfg.get("training")
        if isinstance(training, dict):
            perf = training.setdefault("performance", {})
            if isinstance(perf, dict):
                comp = perf.setdefault("compile", {})
                if isinstance(comp, dict) and "enabled" not in comp:
                    comp["enabled"] = bool(compile_flag)

    algorithm = cfg.get("algorithm")
    model = cfg.get("model")
    if isinstance(algorithm, dict):
        # Resolved checkpoints inline algorithm["model"] as a copy of top-level model.
        inner_model = algorithm.get("model")
        if isinstance(inner_model, dict):
            _migrate_model_and_algorithm(inner_model, algorithm)
        if isinstance(model, dict):
            if "views" in model and model["views"]:
                _migrate_model_and_algorithm(model, algorithm)
            elif isinstance(model.get("input"), dict) and "views" in model["input"]:
                _migrate_model_and_algorithm(model, algorithm)
        # Keep top-level model synchronized with resolved algorithm.model when present.
        if isinstance(inner_model, dict) and isinstance(model, dict):
            if "input" in inner_model and "views" not in inner_model:
                model["input"] = copy.deepcopy(inner_model["input"])
                model.pop("views", None)
                model.pop("fusion", None)
        # Keep top-level time_sampler synchronized if CDCDTimeMap was folded in.
        alg_ts = algorithm.get("time_sampler")
        if (
            isinstance(alg_ts, dict)
            and alg_ts.get("_target_") == "core.time_sampling.cdcd.CDCDTimeSampler"
            and isinstance(cfg.get("time_sampler"), dict)
            and cfg["time_sampler"].get("_target_")
            != "core.time_sampling.cdcd.CDCDTimeSampler"
        ):
            cfg["time_sampler"] = copy.deepcopy(alg_ts)

    _rewrite_optimizer_patterns(cfg)
    return cfg


def _is_multi_view_config(migrated_config):
    if not isinstance(migrated_config, dict):
        return False
    model = (migrated_config.get("algorithm") or {}).get("model") or migrated_config.get(
        "model"
    )
    if not isinstance(model, dict):
        return False
    model_input = model.get("input") or {}
    return model_input.get("_target_") == "core.models.inputs.MultiViewInput"


def _is_revealed_context_config(migrated_config):
    if not isinstance(migrated_config, dict):
        return False
    model = (migrated_config.get("algorithm") or {}).get("model") or migrated_config.get(
        "model"
    )
    if not isinstance(model, dict):
        return False
    model_input = model.get("input") or {}
    return model_input.get("_target_") == "core.models.revealed_context.RevealedContextInput"


def _is_candi_branch(migrated_config, idx):
    if not isinstance(migrated_config, dict):
        return False
    model = (migrated_config.get("algorithm") or {}).get("model") or migrated_config.get(
        "model"
    )
    inputs = ((model or {}).get("input") or {}).get("inputs")
    if isinstance(inputs, dict):
        slots = list(inputs.values())
    elif isinstance(inputs, list):
        slots = inputs
    else:
        return False
    if 0 <= idx < len(slots) and isinstance(slots[idx], dict):
        return slots[idx].get("_target_") == "core.models.inputs.CANDIContinuousInput"
    return False


def _drop_time_embedder(migrated_config):
    if not isinstance(migrated_config, dict):
        return False
    model = (migrated_config.get("algorithm") or {}).get("model") or migrated_config.get(
        "model"
    )
    time_cfg = (model or {}).get("time")
    if isinstance(time_cfg, dict) and time_cfg.get("adaLN") is False:
        return True
    return False


def rename_state_key(key, migrated_config):
    """Map one pre-refactor Lightning state_dict key to its unified key (or None to drop)."""
    if ".schedule.clock." in key:
        if ".views.1.schedule.clock." in key:
            return None
        return rename_replaid_key(key)

    if _FEEDBACK_RE.match(key):
        return None

    if _drop_time_embedder(migrated_config) and _TIME_EMBEDDER_RE.match(key):
        return None

    own = _OWN_VIEWS_RE.match(key)
    if own:
        return f"{own.group('alg')}views.{own.group('rest')}"

    time_map = _TIME_MAP_RE.match(key)
    if time_map:
        return f"{time_map.group('alg')}time_sampler.{time_map.group('rest')}"

    match = _VIEW_PREFIX_RE.match(key)
    if not match:
        return key

    alg = match.group("alg")
    mod = match.group("mod")
    idx = int(match.group("idx"))
    rest = match.group("rest")

    if _is_revealed_context_config(migrated_config):
        return f"{alg}views.{idx}.{rest}"

    if not _is_multi_view_config(migrated_config):
        # Single-view non-MultiViewInput (MDLM, Uniform, DUO, SEDD, D3PM, etc.):
        # legacy bind_views stored the TokenInput embedding at input.views.0.representation.embedding.
        if idx == 0 and rest == "representation.embedding":
            return f"{alg}{mod}input.embedding.embedding"
        return f"{alg}views.{idx}.{rest}"

    # MultiViewInput hybrid (single_view, hybrid, hybrid_candi, hybrid_uniform_simplex).
    if rest == "representation.embedding":
        if _is_candi_branch(migrated_config, idx):
            return None  # Shared alias of the discrete branch's token table.
        return f"{alg}{mod}input.inputs.{idx}.embedding.embedding"
    if rest == "representation.input_embedding":
        return f"{alg}{mod}input.inputs.{idx}.embedding"
    if rest.startswith("representation.projection."):
        suffix = rest[len("representation.projection.") :]
        return f"{alg}{mod}input.inputs.{idx}.projection.{suffix}"
    if rest.startswith("representation.state_representation."):
        suffix = rest[len("representation.state_representation.") :]
        return f"{alg}views.{idx}.representation.{suffix}"
    return f"{alg}views.{idx}.{rest}"


def _build_target_module(migrated_config):
    cfg = copy.deepcopy(migrated_config)
    if isinstance(cfg.get("training"), dict):
        perf = cfg["training"].get("performance")
        if isinstance(perf, dict) and isinstance(perf.get("compile"), dict):
            perf["compile"]["enabled"] = False
    return TrainingModule(OmegaConf.create(cfg))


def _remap_optimizer_states(checkpoint, old_order, target_module):
    """Permute optimizer_states indices to match the new parameter order."""
    opt_states = checkpoint.get("optimizer_states")
    if not opt_states:
        return opt_states
    ids = {id(p): name for name, p in target_module.algorithm.named_parameters()}
    groups = list(target_module.optimizer_parameters(target_module.config.optimizer))
    if groups and not isinstance(groups[0], dict):
        groups = [{"params": groups}]
    group_names = [[ids[id(p)] for p in group["params"]] for group in groups]
    rank = {name: i for i, name in enumerate(old_order)}
    if any(name not in rank for group in group_names for name in group):
        return opt_states
    before = [name for group in group_names for name in sorted(group, key=rank.get)]
    after = {
        name: i for i, name in enumerate(name for group in group_names for name in group)
    }
    remapped = []
    for state in opt_states:
        if not isinstance(state, dict) or not isinstance(state.get("state"), dict):
            remapped.append(state)
            continue
        new_state_map = {}
        for idx, value in state["state"].items():
            if isinstance(idx, int) and 0 <= idx < len(before):
                new_state_map[after[before[idx]]] = value
            else:
                new_state_map[idx] = value
        remapped.append({**state, "state": new_state_map})
    return remapped


def migrate_checkpoint_dict(checkpoint, *, drop_optimizer=False):
    """Migrate an in-memory Lightning checkpoint dict; return (migrated, summary)."""
    if checkpoint.get("core_format_version") != 1:
        raise ValueError(
            f"Unsupported core_format_version={checkpoint.get('core_format_version')!r}; expected 1"
        )

    old_sd = checkpoint["state_dict"]
    hp = checkpoint.get("hyper_parameters") or {}
    old_cfg = hp.get("config")
    if old_cfg is None:
        raise ValueError("Checkpoint is missing hyper_parameters['config']")

    migrated_cfg = migrate_config_dict(old_cfg)
    target_module = _build_target_module(migrated_cfg)
    target_trainable = OrderedDict(
        (name, param)
        for name, param in target_module.algorithm.named_parameters()
        if param.requires_grad
    )

    new_sd = OrderedDict()
    renamed = 0
    dropped = []
    old_trainable_order = []
    seen_trainable = set()

    for old_key, tensor in old_sd.items():
        new_key = rename_state_key(old_key, migrated_cfg)
        if new_key is None:
            dropped.append(old_key)
            continue
        if new_key != old_key:
            renamed += 1
        if new_key in new_sd:
            # Duplicate shared alias (e.g. second view's clock) - verify equality.
            if not torch.equal(new_sd[new_key], tensor):
                raise ValueError(
                    f"Conflicting tensors mapped to {new_key!r} (from {old_key!r})"
                )
            dropped.append(old_key)
            continue
        new_sd[new_key] = tensor
        alg_key = new_key.removeprefix("algorithm.")
        if alg_key in target_trainable and alg_key not in seen_trainable:
            old_trainable_order.append(alg_key)
            seen_trainable.add(alg_key)

    migrated = dict(checkpoint)
    migrated["state_dict"] = new_sd
    migrated["hyper_parameters"] = {**hp, "config": migrated_cfg}

    ema = checkpoint.get("ema")
    ema_converted = False
    if ema is not None:
        shadows = ema.get("shadow_params")
        if isinstance(shadows, list):
            if len(shadows) != len(old_trainable_order):
                raise ValueError(
                    f"Positional EMA length ({len(shadows)}) does not match old trainable "
                    f"parameter count ({len(old_trainable_order)})"
                )
            shadow_dict = OrderedDict()
            for name, shadow in zip(old_trainable_order, shadows):
                expected_shape = tuple(target_trainable[name].shape)
                if tuple(shadow.shape) != expected_shape:
                    raise ValueError(
                        f"EMA shape mismatch for {name!r}: checkpoint {tuple(shadow.shape)}, "
                        f"target {expected_shape}"
                    )
                shadow_dict[name] = shadow
            migrated["ema"] = {**ema, "shadow_params": dict(shadow_dict)}
            ema_converted = True
        elif isinstance(shadows, dict):
            renamed_shadows = {}
            for old_name, shadow in shadows.items():
                mapped = rename_state_key("algorithm." + old_name, migrated_cfg)
                if mapped is None:
                    continue
                new_name = mapped.removeprefix("algorithm.")
                if new_name != old_name:
                    ema_converted = True
                renamed_shadows[new_name] = shadow
            migrated["ema"] = {**ema, "shadow_params": renamed_shadows}

    if drop_optimizer:
        migrated.pop("optimizer_states", None)
    elif old_trainable_order != list(target_trainable.keys()):
        migrated["optimizer_states"] = _remap_optimizer_states(
            migrated, old_trainable_order, target_module
        )

    summary = {
        "renamed_keys": renamed,
        "dropped_keys": len(dropped),
        "ema_converted": ema_converted,
        "changed": (
            renamed > 0
            or len(dropped) > 0
            or ema_converted
            or migrated_cfg != old_cfg
            or drop_optimizer
        ),
    }
    return migrated, summary, target_module


def verify_migrated(ckpt_path, migrated_config, *, run_forward=True):
    """Strictly load a saved migrated checkpoint and optionally run a forward check."""
    module = _build_target_module(migrated_config)
    step = load_weights(module, str(ckpt_path), allow_config_mismatch=False)
    if run_forward:
        alg = module.algorithm
        alg.eval()
        inner = getattr(alg, "algorithm", alg)
        backbone = inner.model
        while hasattr(backbone, "model"):
            backbone = backbone.model
        mask_indices = [
            getattr(v.process, "mask_index", None)
            for v in getattr(inner, "views", ())
            if getattr(v.process, "mask_index", None) is not None
        ]
        width = getattr(backbone, "output_width", backbone.vocab_size)
        vocab = min(mask_indices) if mask_indices else int(width)
        vocab = max(2, min(int(vocab), int(width)))
        length = int(getattr(inner, "length", 16))
        batch = max(1, getattr(getattr(inner, "time_sampler", None), "min_batch", 1))
        tokens = torch.randint(0, vocab, (batch, length))
        mask = torch.ones_like(tokens, dtype=torch.bool)
        with torch.no_grad(), module.evaluation_weights(bool(module.ema)):
            out = alg.loss(tokens, mask, training=False)
        if not torch.isfinite(out["loss"]):
            raise ValueError(f"Non-finite verification loss: {out['loss']}")
    return step


def _migrate_yaml_file(path, *, dry_run=False):
    raw = OmegaConf.to_container(OmegaConf.load(path), resolve=False)
    migrated = migrate_config_dict(raw)
    changed = migrated != raw
    if changed and not dry_run:
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(OmegaConf.to_yaml(OmegaConf.create(migrated)))
        tmp.replace(path)
    return changed


def _update_trained_json(trained_path, ckpt_path, *, dry_run=False):
    data = json.loads(trained_path.read_text())
    new_fp = {"sha256": file_sha256(ckpt_path), "size": ckpt_path.stat().st_size}
    changed = data.get("fingerprint") != new_fp
    if changed and not dry_run:
        data["fingerprint"] = new_fp
        tmp = trained_path.with_suffix(trained_path.suffix + ".tmp")
        tmp.write_text(json.dumps(data, indent=2, sort_keys=True))
        tmp.replace(trained_path)
    return changed


def migrate_file(
    src,
    dst=None,
    *,
    in_place=False,
    dry_run=False,
    verify=False,
    drop_optimizer=False,
):
    src = Path(src)
    if dst is None:
        if not in_place and not dry_run:
            raise ValueError("Specify --output PATH, --in-place, or --dry-run")
        dst = src
    else:
        dst = Path(dst)

    checkpoint = torch.load(src, map_location="cpu", weights_only=False)
    migrated, summary, _ = migrate_checkpoint_dict(
        checkpoint, drop_optimizer=drop_optimizer
    )
    if dry_run:
        return summary

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".migrate.tmp")
    torch.save(migrated, tmp)
    tmp.replace(dst)

    if verify:
        verify_migrated(dst, migrated["hyper_parameters"]["config"])
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("target", type=Path, help="Checkpoint file (.ckpt) or run directory")
    parser.add_argument("--output", type=Path, default=None, help="Output .ckpt path (single file)")
    parser.add_argument("--in-place", action="store_true", help="Overwrite checkpoint(s) atomically")
    parser.add_argument("--dry-run", action="store_true", help="Inspect without writing files")
    parser.add_argument("--verify", action="store_true", help="Strictly reload and run 1 forward check")
    parser.add_argument("--drop-optimizer", action="store_true", help="Strip optimizer_states for eval-only checkpoints")
    parser.add_argument(
        "--update-metadata",
        action="store_true",
        help="When migrating a directory, also migrate sibling evaluation-config.yaml/config.yaml and trained.json fingerprints",
    )
    args = parser.parse_args()

    target = args.target
    if target.is_file():
        summary = migrate_file(
            target,
            args.output,
            in_place=args.in_place,
            dry_run=args.dry_run,
            verify=args.verify,
            drop_optimizer=args.drop_optimizer,
        )
        print(f"{target}: {json.dumps(summary)}")
        return

    if not target.is_dir():
        raise FileNotFoundError(f"Path not found: {target}")
    if args.output is not None:
        raise ValueError("--output applies to a single checkpoint file, not a directory")

    ckpts = sorted(target.rglob("*.ckpt"))
    print(f"Found {len(ckpts)} checkpoint(s) under {target}")
    for ckpt in ckpts:
        summary = migrate_file(
            ckpt,
            in_place=args.in_place,
            dry_run=args.dry_run,
            verify=args.verify,
            drop_optimizer=args.drop_optimizer,
        )
        print(f"  {ckpt}: {json.dumps(summary)}")

    if args.update_metadata:
        for name in ("evaluation-config.yaml", "config.yaml"):
            for yaml_path in sorted(target.rglob(name)):
                changed = _migrate_yaml_file(yaml_path, dry_run=args.dry_run)
                print(f"  config {yaml_path}: changed={changed}")
        for trained_path in sorted(target.rglob("trained.json")):
            data = json.loads(trained_path.read_text())
            ckpt_name = Path(data.get("checkpoint", "")).name
            local_ckpt = trained_path.parent / "training" / "checkpoints" / ckpt_name
            if local_ckpt.exists():
                changed = _update_trained_json(
                    trained_path, local_ckpt, dry_run=args.dry_run
                )
                print(f"  trained {trained_path}: changed={changed}")


if __name__ == "__main__":
    main()
