"""Ray training and evaluation workers plus validation-only task adapter."""

import datetime
import json
import math
import os
from pathlib import Path
import re
import socket

from omegaconf import DictConfig, OmegaConf

from core.evaluation.reporting import metric_value
from .protocol import save


INTERPOLATION = re.compile(r"^\$\{([A-Za-z_][\w.]*)\}$")


def resolve_key(config, key):
    """The dotted key a write to ``key`` must target, following interpolated parents.

    Unresolved configs alias nodes (``algorithm.predictor: ${parameterization}``).
    ``OmegaConf.update`` on a child of an alias would replace the alias by a new,
    incomplete node; writing to the alias target keeps every recipe field and every
    other reference to it consistent.
    """
    parts = key.split(".")
    node = config
    for index, part in enumerate(parts[:-1]):
        if not isinstance(node, DictConfig) or part not in node:
            return key
        if OmegaConf.is_interpolation(node, part):
            target = INTERPOLATION.match(str(node._get_node(part)._value()))
            if target is None:
                raise ValueError(
                    f"cannot write {key} through the interpolation at {part}"
                )
            return resolve_key(config, ".".join([target.group(1), *parts[index + 1 :]]))
        node = node[part]
    return key


def update(config, key, value, **options):
    """``OmegaConf.update`` that writes through interpolated parent nodes."""
    OmegaConf.update(config, resolve_key(config, key), value, **options)


def _prepare_run(payload, output, resources):
    from . import nested_tuning

    return nested_tuning.prepare_run(payload, output, resources)


class ValidationTask:
    """Delegate task behavior while restricting all training-time validation reads."""

    def __init__(self, task, indices, dataset="validation"):
        from core.tasks.base import PrimaryMetric

        self.task, self.indices, self.dataset = task, list(indices), dataset
        self.primary_metric = PrimaryMetric(
            task.primary_metric.name, task.primary_metric.mode, dataset
        )

    def __getattr__(self, name):
        return getattr(self.task, name)

    def validation_dataset(self):
        from torch.utils.data import Subset

        # Use the task's own training-schema validation dataset (not evaluation_dataset,
        # which has a different schema on OpenWebText and TinyGSM).
        if hasattr(self.task, "validation_dataset"):
            dataset = self.task.validation_dataset()
        else:
            dataset = self.task.evaluation_dataset(self.dataset)
        valid = [i for i in self.indices if i < len(dataset)]
        return Subset(dataset, valid) if valid else dataset

    def evaluation_dataset(self, name):
        from torch.utils.data import Subset

        if name != self.dataset:
            raise ValueError(
                "Training callbacks may evaluate only the validation partition"
            )
        return Subset(self.task.evaluation_dataset(self.dataset), self.indices)


def _train_worker(payload, output):
    from core.training.runner import run

    config = OmegaConf.create(payload["config"])
    for key, value in payload["parameters"].items():
        if OmegaConf.select(config, key, default="__missing__") == "__missing__":
            raise ValueError(f"Unknown training parameter: {key}")
        update(config, key, value, merge=False, force_add=False)
    for key, value in payload["validation"].get("overrides", {}).items():
        update(config, key, value, force_add=True)
    config.mode = "train"
    config.checkpoint.resume = None
    config = _prepare_run(
        {"config": OmegaConf.to_container(config, resolve=False)},
        output,
        {"GPU": payload["resources"].get("gpu", 1)},
    )
    if config.get("callback") is not None:
        config.callback.output_dir = str(Path(output) / "task_callback")
    # Keep periodic generation and validation loss confined to the same partition.
    evaluation_config = OmegaConf.to_container(config, resolve=True)
    config.task = {
        "_target_": "core.sweeps.nested_tuning.ValidationTask",
        "task": evaluation_config["task"],
        "indices": payload["validation"]["indices"],
        "dataset": payload["validation"].get("dataset", "validation"),
    }
    previous = Path(output) / "checkpoints/last.ckpt"
    completed = False
    if previous.exists():
        import torch

        config.checkpoint.resume = str(previous)
        # A worker can fail after saving the final checkpoint (e.g. logger
        # shutdown). Recover the handoff without constructing another trainer.
        saved = torch.load(previous, map_location="cpu", weights_only=False)
        max_steps = config.trainer.get("max_steps", -1)
        completed = max_steps > 0 and saved.get("global_step", -1) >= max_steps
        del saved
    if not completed:
        run(config)
    if not previous.is_file():
        raise FileNotFoundError(previous)
    evaluation_path = Path(output) / "evaluation-config.yaml"
    OmegaConf.save(OmegaConf.create(evaluation_config), evaluation_path)
    return {"config": str(evaluation_path), "checkpoint": str(previous)}


def evaluation_config(config, evaluation, policy, parameters):
    """A case config with an evaluation's overrides, a policy's sampler and a trial's values.

    The sampler's step count is set from the NFE budget. Shared by the evaluate
    worker and the tests that check every policy composes for every case.
    """
    from hydra.utils import instantiate

    from .budget import sampler_steps

    for key, value in evaluation.get("overrides", {}).items():
        update(config, key, value, merge=False, force_add=True)
    config.sampler = OmegaConf.create(policy["sampler"])
    for key, value in parameters.items():
        # A tuned algorithm key that does not exist (e.g. a temperature on an
        # algorithm without a predictor) would make every trial identical.
        if key.startswith("algorithm.") and (
            OmegaConf.select(config, key, default="__missing__") == "__missing__"
        ):
            raise ValueError(f"Unknown inference parameter for this recipe: {key}")
        update(config, key, value, merge=False, force_add=True)
    # Resolve after trial overrides: correction count can itself be tuned.
    sampler = instantiate(config.sampler)
    if policy["budget_parameter"] is not None:
        config.sampler[policy["budget_parameter"]] = sampler_steps(
            config, sampler, evaluation["nfe"]
        )
    return config


def pooled_result(config, name, results):
    """Task metrics of all seeds' records scored together (``score.pool_seeds``)."""
    from dataclasses import asdict

    from hydra.utils import instantiate

    metrics = instantiate(config.task).create_metric_accumulator(name)
    metrics.load_records([r for result in results for r in result["records"]])
    pooled = asdict(metrics.compute())
    pooled.pop("records", None)  # already saved per seed
    return pooled


def per_example_scores(result, score, aggregate):
    """{example index: value} at ``score.per_example`` in each record; checks the mean."""
    values = {
        int(record["index"]): metric_value(record, score["per_example"])
        for record in result["records"]
    }
    mean = sum(values.values()) / len(values)
    if not math.isclose(mean, aggregate, rel_tol=1e-9, abs_tol=1e-12):
        raise ValueError(
            f"per_example {score['per_example']} averages to {mean}, not the metric {aggregate}"
        )
    return values


def mean_bootstrap(examples, replicates, confidence=0.95, seed=0):
    """Percentile interval of the seed-averaged mean, resampling examples (paired)."""
    import numpy as np

    keys = sorted(set.intersection(*(set(e) for e in examples)))
    values = np.array([[e[k] for k in keys] for e in examples], dtype=np.float64).mean(0)
    generator = np.random.default_rng(seed)
    means = [
        values[generator.integers(0, len(keys), len(keys))].mean()
        for _ in range(int(replicates))
    ]
    tail = (1 - confidence) / 2
    low, high = np.quantile(means, [tail, 1 - tail])
    return {
        "low": float(low),
        "high": float(high),
        "replicates": int(replicates),
        "confidence": confidence,
        "resampling": "paired_examples",
    }


def _evaluate_worker(payload, output):
    from core.training.runner import run

    evaluation = payload["evaluation"]
    config = evaluation_config(
        OmegaConf.load(payload["checkpoint"]["config"]),
        evaluation,
        payload["policy"],
        payload["parameters"],
    )
    config.mode = "evaluate"
    config.compile = False
    config.evaluation.checkpoint = payload["checkpoint"]["checkpoint"]
    config.evaluation.legacy = False
    config.evaluation.max_examples = None
    config.evaluator = {
        "_target_": "core.evaluation.generation.evaluate",
        "_partial_": True,
        "evaluation_name": evaluation.get("dataset", "validation"),
        "indices": evaluation["indices"],
    }
    scores, intervals, examples, results = [], [], [], []
    prepared = None
    for seed in evaluation["seeds"]:
        destination = Path(output) / f"seed-{seed}"
        config.seed = seed
        prepared = _prepare_run(
            {"config": OmegaConf.to_container(config, resolve=False)},
            destination,
            {"GPU": payload["resources"].get("gpu", 1)},
        )
        run(prepared)
        result = json.loads((destination / "results.json").read_text())
        if result["max_nfe"] > evaluation["nfe"]:
            raise ValueError("Sampler exceeded NFE budget")
        results.append(result)
        scores.append(metric_value(result, evaluation["score"]["metric"]))
        intervals.append(result.get(f"{evaluation['score']['metric']}_interval"))
        if evaluation.get("bootstrap") and evaluation["score"].get("per_example"):
            examples.append(per_example_scores(result, evaluation["score"], scores[-1]))
    record = {"score": sum(scores) / len(scores), "seed_scores": scores}
    if examples:
        record["score_interval"] = mean_bootstrap(examples, evaluation["bootstrap"])
    elif any(interval is not None for interval in intervals):
        record["seed_intervals"] = intervals
        if len(intervals) == 1:
            record["score_interval"] = intervals[0]
    if evaluation["score"].get("pool_seeds") and len(results) > 1:
        # One sample of every seed's generations (e.g. MAUVE at 2 x the prompts).
        pooled = pooled_result(prepared, evaluation.get("dataset", "validation"), results)
        save(Path(output) / "pooled-results.json", pooled)
        record["seed_mean_score"] = record["score"]
        record["score"] = metric_value(pooled, evaluation["score"]["metric"])
    return record


def record_attempt(output):
    """Append this worker start to attempts.jsonl and return its number.

    Ray retries a task whose worker dies (e.g. an OOM kill), and a resumed
    driver re-runs unfinished stages; both appear here as extra attempts.
    """
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    entry = {
        "started": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "host": socket.gethostname(),
        "pid": os.getpid(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "source": os.environ.get("SDDC_SOURCE_ID"),
    }
    try:
        import ray

        if ray.is_initialized():
            entry["ray_task_id"] = ray.get_runtime_context().get_task_id()
    except Exception:  # Attempt logging must never fail the worker.
        pass
    path = output / "attempts.jsonl"
    with path.open("a") as handle:
        handle.write(json.dumps(entry, sort_keys=True) + "\n")
    return sum(1 for _ in path.open())
