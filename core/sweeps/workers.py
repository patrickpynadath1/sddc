"""Ray training and evaluation workers plus validation-only task adapter."""

import datetime
import json
import os
from pathlib import Path
import socket

from omegaconf import OmegaConf

from core.evaluation.reporting import metric_value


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
        OmegaConf.update(config, key, value, merge=False, force_add=False)
    for key, value in payload["validation"].get("overrides", {}).items():
        OmegaConf.update(config, key, value, force_add=True)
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


def _evaluate_worker(payload, output):
    from core.training.runner import run
    from hydra.utils import instantiate

    evaluation, policy = payload["evaluation"], payload["policy"]
    config = OmegaConf.load(payload["checkpoint"]["config"])
    for key, value in evaluation.get("overrides", {}).items():
        OmegaConf.update(config, key, value, merge=False, force_add=True)
    config.sampler = OmegaConf.create(policy["sampler"])
    for key, value in payload["parameters"].items():
        # A tuned algorithm key that does not exist (e.g. a temperature on an
        # algorithm without a predictor) would make every trial identical.
        if key.startswith("algorithm.") and (
            OmegaConf.select(config, key, default="__missing__") == "__missing__"
        ):
            raise ValueError(f"Unknown inference parameter for this recipe: {key}")
        OmegaConf.update(config, key, value, merge=False, force_add=True)
    # Resolve after trial overrides: correction count can itself be tuned.
    sampler = instantiate(config.sampler)
    from .budget import sampler_steps

    if policy["budget_parameter"] is not None:
        config.sampler[policy["budget_parameter"]] = sampler_steps(
            config, sampler, evaluation["nfe"]
        )
    config.mode = "evaluate"
    config.evaluation.checkpoint = payload["checkpoint"]["checkpoint"]
    config.evaluation.legacy = False
    config.evaluation.max_examples = None
    config.evaluator = {
        "_target_": "core.evaluation.generation.evaluate",
        "_partial_": True,
        "evaluation_name": evaluation.get("dataset", "validation"),
        "indices": evaluation["indices"],
    }
    scores = []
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
        scores.append(metric_value(result, evaluation["score"]["metric"]))
    return {"score": sum(scores) / len(scores), "seed_scores": scores}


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
