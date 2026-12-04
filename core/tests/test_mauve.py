"""MAUVE: estimator properties, featuriser batching, caching, TinyStories and sweep wiring."""

from dataclasses import asdict
import hashlib
import json

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

pytest.importorskip("sklearn")

from core.evaluation.mauve import (  # noqa: E402
    MauveFeaturizer,
    MauveScorer,
    auto_buckets,
    mauve_from_features,
    mauve_values,
)
from core.sweeps import nested_tuning  # noqa: E402
from core.tests.helpers import ROOT  # noqa: E402


class CharTokenizer:
    eos_token_id = 0
    pad_token_id = 0

    def __call__(self, text, truncation=False, max_length=None):
        ids = list(text.encode("utf-8"))
        if truncation and max_length is not None:
            ids = ids[:max_length]
        return {"input_ids": ids}


def cloud(n, seed, shift=0.0, dimension=16):
    rng = np.random.default_rng(seed)
    center = np.full(dimension, 3.0)
    center[0] += shift
    return (center + rng.standard_normal((n, dimension))).astype(np.float32)


class FakeFeaturizer:
    """Deterministic per-text features; counts the texts it featurises."""

    provenance = {"model": "fake", "revision": "0"}

    def __init__(self):
        self.calls = 0

    def __call__(self, texts):
        self.calls += len(texts)
        rows = []
        for text in texts:
            seed = int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)
            rows.append(np.random.default_rng(seed).standard_normal(8) + 3)
        return np.asarray(rows, dtype=np.float32)


def test_identical_samples_score_one_and_separated_clouds_zero():
    from core.evaluation.mauve import mauve_from_histograms

    # Identical histograms create ties at x = 1 and y = 1; ordering must stay deterministic.
    for hist in (np.array([0.5, 0.5]), np.array([0.2, 0.3, 0.5]), np.array([1.0, 0.0])):
        assert mauve_from_histograms(hist, hist) == pytest.approx(1.0)
    p = cloud(300, 0)
    assert mauve_from_features(p, p.copy(), num_buckets=30)[0] == pytest.approx(1.0)
    assert mauve_from_features(p, cloud(300, 1), num_buckets=30)[0] > 0.9
    assert mauve_from_features(p, cloud(300, 1, shift=30.0), num_buckets=30)[0] < 0.02


def test_more_noise_lowers_mauve_monotonically():
    p, q, noise = (
        cloud(400, 0),
        cloud(400, 1),
        np.random.default_rng(2).standard_normal((400, 16)),
    )
    values = [
        mauve_from_features(p, q + s * noise, num_buckets=40)[0]
        for s in (0, 1, 2, 4, 8)
    ]
    assert all(a > b for a, b in zip(values, values[1:])), values


def test_order_invariant_and_deterministic_with_a_fixed_seed():
    p, q = cloud(200, 0), cloud(150, 1, shift=1.0)
    value = mauve_from_features(p, q, num_buckets=20, seed=7)[0]
    shuffle = np.random.default_rng(3)
    assert (
        mauve_from_features(
            p[shuffle.permutation(200)],
            q[shuffle.permutation(150)],
            num_buckets=20,
            seed=7,
        )[0]
        == value
    )
    assert mauve_from_features(p, q, num_buckets=20, seed=7)[0] == value
    assert mauve_from_features(p, q)[1] == auto_buckets(200, 150) == 15
    with pytest.raises(ValueError, match="num_buckets"):
        mauve_from_features(p, q, num_buckets=1)


def test_one_kmeans_seed_keeps_the_single_run_value_and_seeds_compose():
    p, q = cloud(150, 0), cloud(150, 1, shift=0.5)
    single, buckets = mauve_from_features(p, q, num_buckets=15)
    assert buckets == 15 and 0 < single < 1
    values, _ = mauve_values(p, q, num_buckets=15, seed=3, kmeans_seeds=5)
    assert values == [
        mauve_values(p, q, num_buckets=15, seed=3 + j)[0][0] for j in range(5)
    ]
    assert (
        mauve_from_features(p, q, num_buckets=15, seed=3, kmeans_seeds=5)[0]
        == pytest.approx(np.mean(values))
        == mauve_from_features(p, q, num_buckets=15, seed=3, kmeans_seeds=5)[0]
    )
    with pytest.raises(ValueError, match="kmeans_seeds"):
        mauve_values(p, q, kmeans_seeds=0)


def test_averaging_kmeans_seeds_shrinks_the_quantisation_noise():
    p, q = cloud(150, 0), cloud(150, 1, shift=0.5)
    single = [
        mauve_from_features(p, q, num_buckets=15, seed=10 * b)[0] for b in range(12)
    ]
    mean5 = [
        mauve_from_features(p, q, num_buckets=15, seed=10 * b, kmeans_seeds=5)[0]
        for b in range(12)
    ]
    assert np.var(single) > 0 and np.var(mean5) < 0.5 * np.var(single)
    scored = MauveScorer(FakeFeaturizer(), num_buckets=5, kmeans_seeds=3).score(
        ["p"] * 30, [f"g{i}" for i in range(30)], [f"r{i}" for i in range(30)], range(30)
    )
    assert len(scored["mauve_kmeans_values"]) == 3 and scored["mauve_kmeans_sd"] >= 0
    assert scored["mauve"] == pytest.approx(np.mean(scored["mauve_kmeans_values"]))


def test_featurizer_takes_the_last_token_independent_of_batching_and_keeps_the_end():
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    model = transformers.GPT2Model(
        transformers.GPT2Config(
            vocab_size=256, n_positions=12, n_embd=16, n_layer=1, n_head=2
        )
    )
    texts = ["a cat", "the dog ran home", "x", "a long story that overflows"]
    batched = MauveFeaturizer(
        "tiny", device="cpu", model=model, tokenizer=CharTokenizer()
    )(texts)
    single = MauveFeaturizer(
        "tiny", device="cpu", model=model, tokenizer=CharTokenizer(), batch_size=1
    )
    for text, row in zip(texts, batched):
        np.testing.assert_allclose(single([text])[0], row, atol=1e-5)
    with torch.no_grad():
        ids = torch.tensor([list(texts[3].encode())[-12:]])
        expected = model(input_ids=ids).last_hidden_state[0, -1].numpy()
    np.testing.assert_allclose(batched[3], expected, atol=1e-5)


def test_scorer_counts_each_reference_once_and_caches_them(tmp_path):
    prompts = [f"Prompt {i}. " for i in range(40)]
    references = [f"story {i} ends well." for i in range(40)]
    featurizer = FakeFeaturizer()
    scorer = MauveScorer(featurizer, num_buckets=5, cache_dir=tmp_path)
    result = scorer.score(prompts * 2, references * 2, references * 2, list(range(40)) * 2)
    assert result["mauve"] == pytest.approx(1.0)
    signature = result["mauve_signature"]
    assert (
        signature["n_references"],
        signature["n_generated"],
        signature["num_buckets_used"],
    ) == (40, 80, 5)
    assert featurizer.calls == 120
    other = [f"something else {i}" for i in range(40)]
    worse = scorer.score(prompts, other, references, range(40))
    assert worse["mauve"] < result["mauve"] and featurizer.calls == 160
    interval = MauveScorer(
        featurizer, num_buckets=5, cache_dir=tmp_path, bootstrap=20
    ).score(prompts, other, references, range(40))["mauve_interval"]
    assert interval["low"] <= interval["high"] and interval["replicates"] == 20


def test_tinystories_wires_mauve_as_a_maximised_primary_and_a_reported_cross_check(
    tmp_path,
):
    from core.tasks.tinystories import TinyStoriesTask
    from core.tests.test_tinystories import fixture_data

    with pytest.raises(ValueError, match="task.mauve"):
        TinyStoriesTask(
            fixture_data(tmp_path), length=40, prompt_bytes=4, primary_metric="mauve"
        )
    task = TinyStoriesTask(
        fixture_data(tmp_path),
        length=40,
        prompt_bytes=4,
        primary_metric="mauve",
        mauve=MauveScorer(FakeFeaturizer(), num_buckets=2, cache_dir=None),
        mauve_gpt2_large=MauveScorer(FakeFeaturizer(), num_buckets=2, cache_dir=None),
    )
    assert (task.primary_metric.name, task.primary_metric.mode) == ("mauve", "max")
    dataset = task.validation_dataset()
    examples = [dataset[i] for i in range(len(dataset))]
    metric = task.create_metric_accumulator("validation")
    metric.update([e["input_ids"] for e in examples], examples, range(len(examples)))
    result = metric.compute()
    assert result.mauve == pytest.approx(1.0) and result.mauve_gpt2_large == pytest.approx(1.0)
    assert result.mauve_gpt2_large_signature["num_buckets_used"] == 2
    saved = json.loads(json.dumps(asdict(result)))["records"]
    again = task.create_metric_accumulator("validation")
    again.load_records(saved)
    assert again.compute().mauve == result.mauve


class FakeTask:
    def __init__(self, scorer):
        self.scorer = scorer

    def create_metric_accumulator(self, name):
        from core.tasks.tinystories_metrics import TinyStoriesMetrics

        return TinyStoriesMetrics(None, mauve=self.scorer)


def fake_task():
    return FakeTask(MauveScorer(FakeFeaturizer(), num_buckets=2, cache_dir=None))


def test_pooled_result_scores_all_seeds_as_one_sample():
    def record(index, text):
        return {
            "id": str(index),
            "index": index,
            "prompt": "p",
            "continuation": text,
            "reference": f"r{index}",
            "generated_text": "p" + text,
            "token_count": 1,
            "word_count": 1,
            "eos_present": True,
            "invalid_special_count": 0,
            "invalid_utf8": False,
            "repeated_trigram_fraction": 0.0,
            "nfe": 4,
        }

    seeds = [
        {"records": [record(i, f"r{i}") for i in range(10)]},
        {"records": [record(i, f"other {i}") for i in range(10)]},
    ]
    config = OmegaConf.create({"task": {"_target_": "core.tests.test_mauve.fake_task"}})
    pooled = nested_tuning.pooled_result(config, "validation", seeds)
    assert (
        pooled["mauve_signature"]["n_generated"],
        pooled["mauve_signature"]["n_references"],
    ) == (20, 10)
    assert "records" not in pooled and 0 < pooled["mauve"] < 1


def test_mauve_config_loads():
    cfg = OmegaConf.load(ROOT / "configs/task/mauve/tinystories_33m.yaml")
    assert cfg.featurizer.model_name == "roneneldan/TinyStories-33M"
    assert cfg.pca_variance == 0.9 and cfg.scaling_factor == 5
