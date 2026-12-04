"""Compose and validate the input-reliability study sweeps and evaluation specs."""

import json

import pytest
from hydra.utils import instantiate
from omegaconf import OmegaConf

from core.sweeps import nested_tuning
from core.sweeps.configuration import compose
from core.tests.helpers import ROOT
from core.tests.networks import TINY16

EVAL_DIR = ROOT / "experiments/input-reliability/evaluation"


@pytest.mark.parametrize(
    "filename,task,metric,direction,test_count",
    [
        ("sudoku_hard.json", "sudoku_hard", "accuracy", "maximize", 976),
        (
            "text8.json",
            "text8",
            "generated/by_min_length/5/aggregate/mean_per_sample/unique_valid",
            "maximize",
            2048,
        ),
        ("tinystories-bpe-10000.json", "tinystories-bpe-10000", "mauve", "maximize", 2048),
    ],
)
def test_evaluation_specs_are_valid_and_disjoint(
    filename, task, metric, direction, test_count
):
    spec = json.loads((EVAL_DIR / filename).read_text())
    assert spec["task"] == task
    assert spec["score"]["metric"] == metric
    assert spec["direction"] == direction
    assert len(spec["test_indices"]) == test_count
    assert not (set(spec["tuning_indices"]) & set(spec["test_indices"]))
    assert spec["two_stage"]["stage1"] == 64 and spec["two_stage"]["stage2"] == 256
    assert spec["two_stage"]["finalists"] == 3
    case = {
        "training": {"checkpoint": "x.ckpt", "space": {}, "trials": 1},
        "evaluation": {**spec, "nfe": 128},
        "inference": [
            {
                "name": "native",
                "sampler": {},
                "space": {},
                "trials": 4,
                "budget_parameter": "steps",
            }
        ],
    }
    nested_tuning.validate(case)
    if task == "tinystories-bpe-10000":
        assert spec["score"]["pool_seeds"] is True
        assert spec["overrides"]["task.mauve"]["num_buckets"] == 13
        assert spec["two_stage"]["stage2_overrides"]["task.mauve.num_buckets"] == 26
        assert spec["test_overrides"]["task.mauve"]["num_buckets"] == 205
        assert "task.sol" not in spec["test_overrides"]


@pytest.mark.parametrize(
    "sweep,overrides,expected_policies",
    [
        (
            "input_reliability_discrete",
            ["ablation_path=masked_elbo", "modifiers/feedback=none"],
            {
                "native",
                "native_greedy",
                "eb_greedy",
                "renoising",
                "renoising_greedy",
                "eb_churn",
                "psi",
                "psi_corruption",
            },
        ),
        (
            "input_reliability_continuous",
            ["ablation_path=gaussian", "modifiers/feedback=expected_embedding"],
            {
                "native",
                "native_greedy",
                "eb_greedy",
                "renoising",
                "renoising_greedy",
                "eb_churn",
                "psi",
                "psi_corruption",
                "anchor_native",
                "anchor_renoising",
            },
        ),
        (
            "input_reliability_hybrids",
            [
                "information_path/discrete_view=uniform",
                "ablation_path=gaussian",
                "modifiers/feedback=expected_embedding",
            ],
            {
                "native",
                "native_greedy",
                "eb_greedy",
                "renoising",
                "renoising_greedy",
                "eb_churn",
                "psi",
                "psi_corruption",
            },
        ),
    ],
)
def test_input_reliability_sweeps_compose_with_512d_embeddings_and_all_policies(
    tmp_path, sweep, overrides, expected_policies
):
    from core.sweeps.prepare import prepare_case

    cfg = compose(
        overrides=[
            f"+sweep={sweep}",
            *overrides,
            f"preparation.output={tmp_path}",
            *TINY16,
        ]
    )
    if "gaussian" in str(overrides):
        assert cfg.algorithm.views.content.representation.dimension == 512
        assert cfg.model.input.inputs.content.state_dim == 512
    case_name = prepare_case(cfg)
    case = json.loads((tmp_path / "cases" / case_name / "case.json").read_text())
    names = {p["name"] for p in case["inference"]}
    assert names == expected_policies
    for policy in case["inference"]:
        sampler = instantiate(OmegaConf.create(policy["sampler"]))
        assert sampler.steps_for_nfe(128) == 127
    by_name = {p["name"]: p for p in case["inference"]}
    for name in ("native", "eb_greedy", "renoising", "eb_churn"):
        assert by_name[name]["search"]["algorithm"] == "gp"
    for name in ("psi", "psi_corruption"):
        assert by_name[name]["search"]["algorithm"] == "tpe"
        assert by_name[name]["search"]["multivariate"] is True


def test_expected_csv_and_analyze_script_cover_all_84_study_cells(tmp_path):
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "input_reliability_analyze",
        ROOT / "experiments/input-reliability/analyze.py",
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    expected = mod.load_expected()
    assert len(expected) == 84
    assert {k[0] for k in expected} == {"sudoku_hard", "text8", "tinystories"}
    assert {k[1] for k in expected} == {
        "masked",
        "uniform",
        "gaussian",
        "simplex",
        "spherical",
        "vmf",
        "masked+gaussian",
        "masked+simplex",
        "masked+spherical",
        "masked+vmf",
        "uniform+gaussian",
        "uniform+simplex",
        "uniform+spherical",
        "uniform+vmf",
    }

    # Build a synthetic finished case directory and run analyze + comparison table.
    case_dir = tmp_path / "sudoku_hard-masked-none-seed-1"
    (case_dir / "training/candidates/abc/inference/psi").mkdir(parents=True)
    (case_dir / "final").mkdir(parents=True)
    (case_dir / "protocol.json").write_text(
        json.dumps(
            {
                "spec": {
                    "name": "sudoku_hard-masked-none-seed-1",
                    "evaluation": {"direction": "maximize"},
                    "inference": [{"name": "psi"}],
                },
                "config": {
                    "benchmark": {"task_id": "sudoku_hard", "algorithm_name": "masked-none"}
                },
            }
        )
    )
    (case_dir / "training/selected.json").write_text(
        json.dumps({"checkpoint": str(case_dir / "training/candidates/abc/training/last.ckpt")})
    )
    (case_dir / "training/candidates/abc/inference/psi/selected.json").write_text(
        json.dumps({"score": 0.91, "seed_scores": [0.91], "parameters": {"sampler.transition.eta": 0.02}})
    )
    (case_dir / "final/result.json").write_text(
        json.dumps(
            {
                "score": 0.92,
                "seed_scores": [0.91, 0.93],
                "selection": {"policy": {"name": "psi"}},
            }
        )
    )
    rows = mod.analyze([tmp_path])
    assert len(rows) == 1
    assert rows[0]["policy"] == "psi_controller"
    assert rows[0]["test"] == 0.92
    table = mod.format_comparison(rows, expected)
    assert "sudoku_hard" in table and "masked" in table and "psi_controller" in table
