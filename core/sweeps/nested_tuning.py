"""Validation-only Optuna searches with Ray workers and one final evaluation.

A fixed checkpoint is the inference-only case. An optional training search adds
an outer loop; each trained checkpoint receives the same inference search budget.
The driver owns both studies and holds no GPUs while waiting for child work.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
import json
from pathlib import Path

from omegaconf import OmegaConf

from core.sweeps.configuration import prepare_run  # noqa: F401
from .protocol import (  # noqa: F401
    EXECUTION_FIELDS,
    FAILURE_POLICIES,
    SEARCH_ALGORITHMS,
    StopSearch,
    case_protocol,
    check_manifest,
    checkpoint_fingerprint,
    lock,
    make_sampler,
    print_check,
    protocol_conflict,
    save,
    selection_protocol,
    source_identity,
    validate,
    validate_inference,
    validate_search,
    verify_checkpoint,
)
from .search import search, suggest  # noqa: F401
from .workers import (  # noqa: F401
    ValidationTask,
    _evaluate_worker,
    _train_worker,
    record_attempt,
)


def _run_worker(stage, payload, output):
    attempt = record_attempt(output)
    worker = _train_worker if stage == "train" else _evaluate_worker
    return {**worker(payload, output), "attempts": attempt}


def execute(stage, payload, output):
    import ray

    resources = payload["resources"]
    remote = ray.remote(
        num_cpus=resources.get("cpu", 4),
        num_gpus=resources.get("gpu", 1),
        max_calls=1,
        label_selector=resources.get("label_selector"),
    )(_run_worker)
    return ray.get(remote.remote(stage, payload, str(output)))


def obtain_checkpoint(spec, config, parameters, validation, resources, output):
    """Checkpoint acquisition is the only distinction for a fixed outer candidate."""
    checkpoint = spec["training"].get("checkpoint")
    if checkpoint:
        if not Path(checkpoint).is_file():
            raise FileNotFoundError(checkpoint)
        return {"config": spec["config"], "checkpoint": checkpoint}
    return execute(
        "train",
        {
            "config": config,
            "parameters": parameters,
            "validation": validation,
            "resources": resources,
        },
        output,
    )


def run_case(spec, root, concurrency=4, retry_skipped=False):
    if concurrency < 1:
        raise ValueError("Concurrency must be positive")
    path = Path(root).resolve() / spec["name"] / ".driver.lock"
    with lock(path, blocking=False):
        return _run_case(spec, root, concurrency, retry_skipped)


def _run_case(spec, root, concurrency, retry_skipped=False):
    validate(spec)
    spec = copy.deepcopy(spec)
    root = Path(root).resolve() / spec["name"]
    root.mkdir(parents=True, exist_ok=True)
    # Pin the configuration contents, not just its mutable filename.
    protocol = case_protocol(spec)
    config = protocol["config"]
    path = root / "protocol.json"
    if protocol_conflict(protocol, path):
        raise ValueError("Protocol changed; use a new case name")
    save(path, protocol)
    pinned_config = root / "config.yaml"
    OmegaConf.save(OmegaConf.create(config), pinned_config)
    spec["config"] = str(pinned_config)
    resources = spec.get("resources", {"cpu": 4, "gpu": 1})
    direction = spec["evaluation"]["direction"]
    evaluation = spec["evaluation"]
    # Validation workers never receive final-test IDs or seeds.
    validation = {
        k: v
        for k, v in evaluation.items()
        if k not in ("test_indices", "test_seeds", "test_dataset", "tuning_indices")
    }
    validation["indices"] = evaluation["tuning_indices"]

    def inference(checkpoint, directory):
        choices = []
        for policy in spec["inference"]:

            def objective(parameters, output):
                result = execute(
                    "evaluate",
                    {
                        "checkpoint": checkpoint,
                        "policy": policy,
                        "parameters": parameters,
                        "evaluation": validation,
                        "resources": resources,
                    },
                    output,
                )
                return {
                    **result,
                    "checkpoint": checkpoint,
                    "policy": policy,
                    "inference_parameters": parameters,
                }

            choices.append(
                search(
                    directory / policy["name"],
                    policy,
                    direction,
                    objective,
                    concurrency,
                    retry_skipped,
                )
            )
        # A policy whose every trial failed (and was skipped) has no candidate.
        choices = [choice for choice in choices if choice is not None]
        if not choices:
            raise RuntimeError(
                f"Every inference policy failed for {checkpoint['checkpoint']}"
            )
        choose = max if direction == "maximize" else min
        return choose(choices, key=lambda r: r["score"])

    def train_candidate(parameters, output):
        output.mkdir(parents=True, exist_ok=True)
        checkpoint_path = output / "trained.json"
        recorded = checkpoint_path.exists()
        if recorded:
            checkpoint = json.loads(checkpoint_path.read_text())
            verify_checkpoint(checkpoint)
        else:
            checkpoint = obtain_checkpoint(
                spec, config, parameters, validation, resources, output / "training"
            )
            checkpoint["source"] = source_identity()
        # Pin the file actually scored; older records pin it at their first resume.
        pin = "fingerprint" not in checkpoint and Path(checkpoint["checkpoint"]).is_file()
        if pin:
            checkpoint["fingerprint"] = checkpoint_fingerprint(checkpoint["checkpoint"])
        if pin or not recorded:
            save(checkpoint_path, checkpoint)
        result = inference(checkpoint, output / "inference")
        return {**result, "training_parameters": parameters}

    winner = search(
        root / "training", spec["training"], direction, train_candidate, 1, retry_skipped
    )
    if winner is None:
        raise RuntimeError(
            f"Every training candidate failed for {spec['name']}; see skipped.jsonl files"
        )
    save(root / "selected.json", winner)
    # No final evaluation occurs until both levels and sampler selection finish.
    final_path = root / "final/result.json"
    if not final_path.exists():
        verify_checkpoint(winner["checkpoint"])
        final = {
            **validation,
            "dataset": evaluation.get(
                "test_dataset", validation.get("dataset", "validation")
            ),
            "indices": evaluation["test_indices"],
            "seeds": evaluation["test_seeds"],
        }
        result = execute(
            "evaluate",
            {
                "checkpoint": winner["checkpoint"],
                "policy": winner["policy"],
                "parameters": winner["inference_parameters"],
                "evaluation": final,
                "resources": resources,
            },
            root / "final",
        )
        save(final_path, {**result, "selection": winner, "source": source_identity()})
    return winner


# Preserve existing callers and saved launcher commands.
run_study = run_case


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate the manifest (and, with --output, stored protocols); run nothing",
    )
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--address", default="auto")
    parser.add_argument(
        "--working-dir", type=Path, help="Source directory shipped to Ray workers"
    )
    parser.add_argument(
        "--case-concurrency",
        "--study-concurrency",
        dest="case_concurrency",
        type=int,
        default=1,
        help="Independent experiment cases to execute concurrently",
    )
    parser.add_argument(
        "--retry-skipped",
        action="store_true",
        help="Retry candidates skipped after a failure (on_failure=skip) once more",
    )
    args = parser.parse_args()
    if args.check:
        rows, errors = check_manifest(json.loads(args.manifest.read_text()), args.output)
        print_check(rows, errors)
        raise SystemExit(1 if errors else 0)
    if args.output is None:
        parser.error("--output is required")
    if args.concurrency < 1 or args.case_concurrency < 1:
        parser.error("Concurrency must be positive")
    import ray

    options = {}
    if args.working_dir:
        options["runtime_env"] = {"working_dir": str(args.working_dir.resolve())}
    ray.init(address=args.address, **options)
    with ThreadPoolExecutor(max_workers=args.case_concurrency) as pool:
        futures = [
            pool.submit(
                run_case, spec, args.output, args.concurrency, args.retry_skipped
            )
            for spec in json.loads(args.manifest.read_text())
        ]
        try:
            for future in futures:
                future.result()
        except BaseException:
            for other in futures:
                other.cancel()
            raise


if __name__ == "__main__":
    main()
