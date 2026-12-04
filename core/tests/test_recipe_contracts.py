"""Tests for explicit recipe contract enforcement and sampler NFE/mask bounds."""

from pathlib import Path
import sys

import pytest
import torch

from core.contracts import IncompatibleRecipeError
from core.modifiers.block_diffusion.training import BlockDiffusion
from core.modifiers.hybrid.views import DiffusionView, point
from core.noise_schedules.log_linear import LogLinear
from core.processes.absorbing import AbsorbingProcess
from core.processes.forced_mask import ForcedTargetMask
from core.representations.tokens import TokenRepresentation
from core.samplers.ancestral import AncestralSampler
from core.samplers.autoregressive import AutoregressiveSampler
from core.samplers.blur_ancestral import BlurAncestralSampler
from core.samplers.composed import ComposedSampler
from core.samplers.heun import HeunSampler
from core.samplers.hybrid_entropy_bounded import CANDIEntropyBoundedSampler
from core.samplers.policies import ForwardCorruption, TokenSelection
from core.samplers.simplex import SimplexBridgeSampler
from core.samplers.spherical import SphericalFlowSampler
from core.samplers.uniform_ancestral import UniformAncestralSampler
from core.training.module import TrainingModule

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "docs"))
import compatibility_table as table  # noqa: E402


def _algo(experiment):
    cfg = table.build(experiment)
    return TrainingModule(cfg).algorithm


def _prompt(algo):
    length = algo.length
    return (
        torch.ones(1, length, dtype=torch.long),
        torch.zeros(1, length, dtype=torch.bool),
    )


def test_ancestral_and_uniform_ancestral_reject_mismatched_families():
    gaussian = _algo("gaussian_diffusion_sudoku")
    sedd = _algo("sedd_absorb")
    mdlm = _algo("sudoku_hard")

    with pytest.raises(IncompatibleRecipeError):
        AncestralSampler(steps=2).sample(gaussian, *_prompt(gaussian))
    with pytest.raises(IncompatibleRecipeError):
        AncestralSampler(steps=2).sample(sedd, *_prompt(sedd))
    with pytest.raises(IncompatibleRecipeError):
        UniformAncestralSampler(steps=2).sample(mdlm, *_prompt(mdlm))


def test_composed_sampler_rejects_sedd_even_under_block_diffusion():
    sedd = _algo("sedd_absorb")
    prompt, mask = _prompt(sedd)
    with pytest.raises(IncompatibleRecipeError):
        ComposedSampler(steps=2).sample(sedd, prompt, mask)
    bd = BlockDiffusion(sedd, block_size=3)
    with pytest.raises(IncompatibleRecipeError):
        bd.generate(ComposedSampler(steps=2), prompt, mask)


def test_composed_sampler_converts_uniform_plugin_and_rejects_unconvertible_plugin():
    from types import SimpleNamespace

    algo = _algo("uniform_diffusion")
    prompt, mask = _prompt(algo)
    for sampler in (
        ComposedSampler(steps=2, tokens=TokenSelection("sample"), commitment="freeze"),
        ComposedSampler(
            steps=2, tokens=TokenSelection("sample"), transition=ForwardCorruption()
        ),
    ):
        out, _ = sampler.sample(algo, prompt, mask)
        assert torch.equal(out[mask], prompt[mask])
    # A plug-in predictor without a process-level Bayes conversion is still refused.
    unconvertible = SimpleNamespace(
        views=[SimpleNamespace(process=AbsorbingProcess(mask_index=8))],
        points=algo.points,
        predictor=algo.predictor,
    )
    with pytest.raises(IncompatibleRecipeError):
        ComposedSampler(
            steps=2, tokens=TokenSelection("sample"), commitment="freeze"
        ).sample(unconvertible, prompt, mask)


def test_autoregressive_sampler_rejects_permuted_ar():
    par = _algo("permuted_autoregressive")
    prompt, mask = _prompt(par)
    with pytest.raises(IncompatibleRecipeError):
        AutoregressiveSampler().sample(par, prompt, mask)


def test_candi_entropy_bounded_and_spherical_reject_non_matching_algorithms():
    mdlm = _algo("sudoku_hard")
    gaussian = _algo("gaussian_diffusion_sudoku")
    with pytest.raises(IncompatibleRecipeError):
        CANDIEntropyBoundedSampler(steps=2).sample(mdlm, *_prompt(mdlm))
    with pytest.raises(IncompatibleRecipeError):
        CANDIEntropyBoundedSampler(steps=2).sample(gaussian, *_prompt(gaussian))
    with pytest.raises(IncompatibleRecipeError):
        SphericalFlowSampler(steps=2).sample(mdlm, *_prompt(mdlm))


def test_forward_corruption_never_invokes_forced_target_mask_proposal():
    process = AbsorbingProcess(mask_index=8, proposal=ForcedTargetMask())
    view = DiffusionView(
        process=process,
        schedule=LogLinear(epsilon=0.0),
        representation=TokenRepresentation(9),
        update=None,
    )
    # At t=0 (keep=1.0), pure forward corruption must keep all tokens unmasked,
    # whereas ForcedTargetMask would forcibly mask at least one position.
    tokens = torch.tensor([[1, 2, 3, 4]])
    source = point(view, torch.tensor([0.5]))
    destination = point(view, torch.tensor([0.0]))
    generated = torch.ones_like(tokens, dtype=torch.bool)
    released = torch.zeros_like(tokens, dtype=torch.bool)
    out = ForwardCorruption()(
        view,
        torch.full_like(tokens, 8),
        torch.nn.functional.one_hot(tokens, 8).float(),
        tokens,
        source,
        destination,
        final_step=False,
        generated=generated,
        prompt_tokens=tokens,
        released=released,
        previous_tokens=tokens,
    )
    assert torch.equal(out, tokens)


def test_sampler_steps_for_nfe_respects_call_budgets():
    heun = HeunSampler(steps=4)
    assert heun.steps_for_nfe(5) == 2  # 2*2 + 1 = 5
    with pytest.raises(ValueError):
        heun.steps_for_nfe(2)

    blur_prev = BlurAncestralSampler(steps=4, self_conditioning_mode="previous")
    assert blur_prev.steps_for_nfe(5) == 4  # 4 + 1 = 5
    with pytest.raises(ValueError):
        blur_prev.steps_for_nfe(1)

    blur_boot = BlurAncestralSampler(
        steps=4, self_conditioning_mode="bootstrap", self_conditioning=True
    )
    assert blur_boot.steps_for_nfe(6) == 2  # (2 + 1) * 2 = 6
    with pytest.raises(ValueError):
        blur_boot.steps_for_nfe(3)

    simplex_guided = SimplexBridgeSampler(steps=4, guidance_scale=1.5)
    assert simplex_guided.steps_for_nfe(5) == 2  # 2 * 2 = 4 <= 5
    with pytest.raises(ValueError):
        simplex_guided.steps_for_nfe(1)


def test_core_algorithms_have_no_circular_hybrid_modifier_imports_or_bind_views():
    from core.models.modular import ModularDiT

    assert not hasattr(ModularDiT, "bind_views")
    assert not hasattr(ModularDiT, "views")
    assert not (ROOT / "core" / "representations" / "noisy_inputs.py").exists()
    algo_dir = ROOT / "core" / "algorithms"
    for path in sorted(algo_dir.glob("*.py")):
        text = path.read_text()
        assert "core.modifiers.hybrid" not in text, f"circular import in {path.name}"
    diffusion_src = (algo_dir / "diffusion.py").read_text()
    for banned in (
        "corrected_logits",
        "training_coefficients",
        "observe_terms",
        "selected_gradients",
        "fixed_feedback",
        "own_views",
        "model.views",
    ):
        assert banned not in diffusion_src, f"legacy hook {banned!r} still in diffusion.py"


@pytest.mark.parametrize(
    "preset",
    ["hybrid", "candi_hybrid", "uniform_simplex_hybrid", "replaid_hybrid", "corruption_factorial"],
)
def test_all_hybrid_presets_own_views_solely_on_algorithm(preset):
    from hydra.utils import instantiate
    from core.sweeps.configuration import compose
    from core.tests.networks import TINY16_MAP

    cfg = compose(preset, {**TINY16_MAP, "training.ema": 0})
    algo = instantiate(cfg.algorithm)
    assert len(algo.views) >= 1
    assert not hasattr(algo.model, "views")
    assert not hasattr(algo.model.input, "views")
