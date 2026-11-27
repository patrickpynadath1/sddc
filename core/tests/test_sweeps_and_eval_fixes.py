"""Regression tests for nested_tuning, analysis results, reporting, and TinyGSM masks."""

import json
from types import SimpleNamespace

import pytest
import torch

from core.analysis.results import Case, Policy, load_case
from core.evaluation.reporting import metric_value, scalar_metrics
from core.sweeps.nested_tuning import ValidationTask, search, validate_inference
from core.tasks.base import PrimaryMetric
from core.tasks.tinygsm import TinyGSMTask


def test_validation_task_uses_training_validation_dataset_schema():
    class FakeOWT:
        primary_metric = PrimaryMetric("generative_perplexity", "min", "validation")

        def validation_dataset(self):
            return [{"input_ids": torch.tensor([1, 2, 3])} for _ in range(5)]

        def evaluation_dataset(self, name):
            assert name == "validation"
            return range(5)

    wrapped = ValidationTask(FakeOWT(), [0, 2, 4])
    val_ds = wrapped.validation_dataset()
    assert isinstance(val_ds[0], dict) and "input_ids" in val_ds[0]
    eval_ds = wrapped.evaluation_dataset("validation")
    assert eval_ds[0] == 0 and eval_ds[2] == 4


def test_nested_tuning_concurrent_search_and_retry_skipped_budget(tmp_path):
    settings = {
        "trials": 4,
        "sampler": "random",
        "seed": 7,
        "on_failure": "skip",
        "space": {"x": {"type": "int", "low": 0, "high": 20}},
    }
    calls = {"fail_first": True}

    def objective(params, out):
        if params["x"] % 2 == 0 and calls["fail_first"]:
            raise RuntimeError("transient")
        return {"score": float(params["x"])}

    # Concurrent SQLite search must not raise database-locked errors.
    selected = search(tmp_path / "s", settings, "maximize", objective, concurrency=4)
    assert selected is not None

    # Repeated failed retries with retry_skipped=True must not steal trial budget.
    settings2 = {
        "trials": 3,
        "sampler": "random",
        "seed": 11,
        "on_failure": "skip",
        "space": {"x": [1, 2, 3]},
        "initial_points": [{"x": 1}],
    }

    def always_fail_one(params, out):
        if params["x"] == 1:
            raise RuntimeError("always fails")
        return {"score": float(params["x"])}

    s2 = tmp_path / "s2"
    search(s2, settings2, "maximize", always_fail_one, concurrency=1)
    # Retry skipped twice; total completed + unique skipped should stay == 3.
    search(s2, settings2, "maximize", always_fail_one, concurrency=1, retry_skipped=True)
    res = search(s2, settings2, "maximize", always_fail_one, concurrency=1, retry_skipped=False)
    assert res["score"] in (2.0, 3.0)
    assert len(res["skipped_trials"]) == 1


def test_validate_inference_rejects_duplicate_test_seeds():
    spec = {
        "trials": 2,
        "sampler": "random",
        "seed": 1,
        "space": {},
        "tuning_indices": [0, 1],
        "test_indices": [2, 3],
        "seeds": [1],
        "test_seeds": [2, 2],
        "nfe": 4,
        "direction": "maximize",
        "budget_parameter": "steps",
    }
    with pytest.raises(ValueError, match="unique"):
        validate_inference(spec)


def test_analysis_results_respects_minimize_direction_and_winning_candidate(tmp_path):
    case_min = Case(
        name="owt",
        path=tmp_path,
        task="openwebtext",
        recipe="mdlm",
        config={},
        direction="minimize",
        policies={
            "a": Policy("a", 50.0, [50.0], {}),
            "b": Policy("b", 30.0, [30.0], {}),
        },
    )
    assert case_min.winner() == ("b", ["b"])

    # Multi-candidate case dir: load_case must read only the winning training candidate
    # and skip all-skipped policies without KeyError.
    case_dir = tmp_path / "case1"
    (case_dir / "protocol.json").parent.mkdir(parents=True)
    (case_dir / "protocol.json").write_text(
        json.dumps(
            {
                "spec": {
                    "name": "case1",
                    "evaluation": {"direction": "minimize"},
                    "inference": [{"name": "p1"}, {"name": "p2"}],
                },
                "config": {"benchmark": {"task_id": "owt", "algorithm_name": "mdlm"}},
            }
        )
    )
    win_cand = case_dir / "training" / "candidates" / "aaa"
    lose_cand = case_dir / "training" / "candidates" / "zzz"
    (win_cand / "checkpoints").mkdir(parents=True)
    (win_cand / "checkpoints" / "last.ckpt").write_text("x")
    (case_dir / "training" / "selected.json").write_text(
        json.dumps({"checkpoint": str(win_cand / "checkpoints" / "last.ckpt")})
    )
    for cand, score in ((win_cand, 25.0), (lose_cand, 99.0)):
        p1 = cand / "inference" / "p1"
        p1.mkdir(parents=True)
        (p1 / "selected.json").write_text(json.dumps({"score": score}))
    p2 = win_cand / "inference" / "p2"
    p2.mkdir(parents=True)
    (p2 / "selected.json").write_text(json.dumps({"selected": None, "skipped_trials": []}))

    loaded = load_case(case_dir)
    assert loaded.direction == "minimize"
    assert list(loaded.policies) == ["p1"]
    assert loaded.policies["p1"].validation == 25.0


def test_scalar_metrics_filters_per_example_lists_and_booleans():
    payload = {
        "accuracy": 0.75,
        "flag": True,
        "records": [{"a": 1}],
        "generated_lengths": [10, 12],
        "insertion_truncated": [False, True],
        "block_lengths": [[5, 5], [6, 6]],
        "buckets": [{"min_length": 4, "score": 0.5}],
    }
    flat = dict(scalar_metrics(payload))
    assert flat == {"accuracy": 0.75, "buckets/4/min_length": 4, "buckets/4/score": 0.5}
    assert metric_value({"vals": [1.5, 2.5]}, "vals/1") == 2.5


def test_tinygsm_collate_does_not_mark_trailing_pad_as_prompt():
    tok = SimpleNamespace(pad_token_id=99)
    task = TinyGSMTask(data={}, evaluation={}, vocab_size=100, length=6, tokenizer=tok)
    # Prompt=[1, 2] (mask=0), Answer=[3, 4] (mask=1), PAD=[99, 99] (mask=0, train_on_pad=false)
    example = {
        "input_ids": torch.tensor([1, 2, 3, 4, 99, 99]),
        "attention_mask": torch.tensor([0, 0, 1, 1, 0, 0]),
    }
    batch = task.collate_training([example])
    assert batch["loss_mask"].tolist() == [[False, False, True, True, False, False]]
    assert batch["padding_mask"].tolist() == [[False, False, False, False, True, True]]
    assert batch["prompt_mask"].tolist() == [[True, True, False, False, False, False]]


def test_checkpoint_fingerprint_uses_content_hash_not_mtime(tmp_path):
    import os
    from core.sweeps.protocol import checkpoint_fingerprint, verify_checkpoint

    ckpt = tmp_path / "last.ckpt"
    ckpt.write_bytes(b"checkpoint-v1")
    record = {"checkpoint": str(ckpt), "fingerprint": checkpoint_fingerprint(ckpt)}
    assert "sha256" in record["fingerprint"]
    # Changing mtime (as S3 sync or rsync does) must NOT invalidate the fingerprint.
    os.utime(ckpt, (1_700_000_000, 1_700_000_000))
    verify_checkpoint(record)
    # Changing content (even with same byte length) MUST fail verification.
    ckpt.write_bytes(b"checkpoint-v2")
    with pytest.raises(ValueError, match="changed since it was recorded"):
        verify_checkpoint(record)


def test_frontier_preflight_rejects_unknown_group_by(tmp_path):
    from omegaconf import OmegaConf
    from core.sweeps.frontier import run
    from core.tests.test_mdlm import config

    ckpt = tmp_path / "fake.ckpt"
    ckpt.write_bytes(b"x")
    settings = config()
    settings.mode = "evaluate"
    settings.evaluation.checkpoint = str(ckpt)
    settings.output_dir = str(tmp_path / "sweep")
    OmegaConf.set_struct(settings, False)
    settings.frontier = OmegaConf.create(
        {
            "axes": [{"parameter": "parameterization.temperature", "values": [1.0]}],
            "seeds": [1],
            "objectives": {"mean_nfe": "min", "accuracy": "max"},
            "group_by": ["nonexistent_field"],
            "resume": True,
            "dry_run": True,
        }
    )
    with pytest.raises(ValueError, match="unknown frontier grouping field"):
        run(settings, evaluation_entrypoint=tmp_path / "unused.py")
