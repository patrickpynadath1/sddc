"""Protocol validation, locking, persistence, and content-hash checkpoint pinning."""

from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path

from omegaconf import OmegaConf

from core.data.cache import file_sha256


@contextmanager
def lock(path, *, blocking=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True))
    temporary.replace(path)


# Recorded in protocol.json but not compared on resume: where a case runs and
# where it logs do not change what is selected or scored.
EXECUTION_FIELDS = ("resources", "wandb")


def selection_protocol(protocol):
    """The part of a stored protocol (v1 or later) that a resume must match."""
    spec = {k: v for k, v in protocol["spec"].items() if k not in EXECUTION_FIELDS}
    config = {k: v for k, v in protocol["config"].items() if k != "wandb"}
    return {"spec": spec, "config": config}


def source_identity():
    """Snapshot that produced a result, as set by scripts/cluster/sddc_remote.py."""
    return {
        key: os.environ.get(f"SDDC_SOURCE_{key.upper()}")
        for key in ("id", "rev", "dirty")
    }


# Optuna samplers a study may use. The default reproduces the TPE search used by
# existing protocols; options are passed to the Optuna constructor unchanged.
SEARCH_ALGORITHMS = {
    "tpe": "TPESampler",
    "random": "RandomSampler",
    "qmc": "QMCSampler",
}
FAILURE_POLICIES = ("skip", "stop")


class StopSearch(RuntimeError):
    """A failure under on_failure=stop; an enclosing search never skips it."""


def make_sampler(settings, completed_trials=0):
    """Build a study's Optuna sampler from its ``search`` block.

    ``search: {algorithm: tpe|random|qmc, ...options}``; the seed comes from the
    study's ``seed`` (default 42). A resumed TPE or random study is reseeded by
    its trial count so it never replays proposals it already made. QMC indexes a
    fixed low-discrepancy sequence by trial number, so its seed stays fixed.
    """
    import optuna

    search = dict(settings.get("search") or {"algorithm": "tpe"})
    algorithm = search.pop("algorithm", "tpe")
    if algorithm not in SEARCH_ALGORITHMS:
        raise ValueError(
            f"Unknown search algorithm {algorithm!r}; use one of {sorted(SEARCH_ALGORITHMS)}"
        )
    if "seed" in search:
        raise ValueError("Set the study seed with `seed`, not inside `search`")
    seed = settings.get("seed", 42)
    if algorithm != "qmc":
        seed += completed_trials
    return getattr(optuna.samplers, SEARCH_ALGORITHMS[algorithm])(seed=seed, **search)


def validate_search(settings):
    if settings.get("on_failure", "skip") not in FAILURE_POLICIES:
        raise ValueError(f"on_failure must be one of {FAILURE_POLICIES}")
    algorithm = (settings.get("search") or {}).get("algorithm", "tpe")
    if algorithm not in SEARCH_ALGORITHMS:
        raise ValueError(
            f"Unknown search algorithm {algorithm!r}; use one of {sorted(SEARCH_ALGORITHMS)}"
        )
    try:
        import optuna  # noqa: F401
    except ImportError:  # Without the tuning extra, only the names are checked.
        return
    try:
        make_sampler(settings)
    except TypeError as error:
        raise ValueError(f"Invalid search options: {error}") from error


def validate_inference(spec):
    validate_search(spec)
    tune_ids, test_ids = spec["tuning_indices"], spec["test_indices"]
    same_dataset = spec.get("test_dataset", "validation") == spec.get(
        "dataset", "validation"
    )
    if not tune_ids or not test_ids or (same_dataset and set(tune_ids) & set(test_ids)):
        raise ValueError("Tuning and test indices must be nonempty and disjoint")
    for ids in (tune_ids, test_ids):
        if len(set(ids)) != len(ids) or any(type(i) is not int or i < 0 for i in ids):
            raise ValueError("Partition indices must be unique nonnegative integers")
    if not spec["seeds"] or len(set(spec["seeds"])) != len(spec["seeds"]):
        raise ValueError("Specify unique generation seeds")
    if (
        not spec["test_seeds"]
        or len(set(spec["test_seeds"])) != len(spec["test_seeds"])
        or set(spec["seeds"]) & set(spec["test_seeds"])
    ):
        raise ValueError(
            "Final generation seeds must be nonempty, unique, and separate from tuning"
        )
    if spec["nfe"] < 2 or spec["trials"] < 1:
        raise ValueError("Invalid NFE or trial budget")
    if spec["direction"] not in ("minimize", "maximize"):
        raise ValueError("Invalid optimization direction")
    if spec["budget_parameter"] not in (None, "steps", "max_steps"):
        raise ValueError("Unsupported sampler budget parameter")
    for key in spec["space"]:
        if key in {"sampler.steps", "sampler.max_steps"} or not (
            key.startswith("sampler.")
            or key in {"algorithm.predictor.temperature", "algorithm.predictor.commitment"}
        ):
            raise ValueError(f"Not a tunable inference parameter: {key}")


def validate(spec):
    training = spec["training"]
    if training.get("checkpoint") and (training["space"] or training["trials"] != 1):
        raise ValueError("An existing checkpoint is one fixed training candidate")
    if not spec["inference"] or len({s["name"] for s in spec["inference"]}) != len(
        spec["inference"]
    ):
        raise ValueError("Inference policies need unique names")
    evaluation = spec["evaluation"]
    if evaluation.get("dataset", "validation") != "validation":
        raise ValueError("Selection must use the validation dataset")
    if evaluation["score"]["kind"] != "metric":
        raise ValueError("Nested searches currently require a scalar task metric")
    for policy in spec["inference"]:
        validate_inference({**evaluation, **policy})
    training = spec["training"]
    validate_search(training)
    if training["trials"] < 1:
        raise ValueError("Training trial budget must be positive")
    for key in training["space"]:
        if not key.startswith(
            (
                "optimizer.",
                "model.",
                "algorithm.",
                "objective.",
                "noise_schedule.",
                "time_sampler.",
                "training.",
                "self_conditioning.",
                "lr_scheduler.",
            )
        ):
            raise ValueError(f"Not a training hyperparameter: {key}")
    for override in evaluation.get("overrides", {}):
        if not override.startswith(("task.", "loader.eval_batch_size")):
            raise ValueError(f"Not an evaluation override: {override}")
    resources = spec.get("resources", {"cpu": 4, "gpu": 1})
    if resources.get("gpu", 1) not in (0, 1) or resources.get("cpu", 4) < 1:
        raise ValueError("Workers require positive CPUs and zero or one whole GPU")


def checkpoint_fingerprint(path):
    """Content-based fingerprint (size + SHA-256), immune to S3/rsync mtime drift."""
    path = Path(path)
    return {"size": path.stat().st_size, "sha256": file_sha256(path)}


def verify_checkpoint(checkpoint):
    """Fail if a recorded checkpoint file was replaced after it was scored."""
    expected = checkpoint.get("fingerprint")
    if expected is None:
        return
    path = Path(checkpoint["checkpoint"])
    if not path.is_file():
        raise ValueError(
            f"Checkpoint {checkpoint['checkpoint']} changed since it was recorded; "
            "use a new case name"
        )
    if "sha256" in expected:
        actual = checkpoint_fingerprint(path)
    else:
        stat = path.stat()
        actual = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    if actual != expected:
        raise ValueError(
            f"Checkpoint {checkpoint['checkpoint']} changed since it was recorded; "
            "use a new case name"
        )


def case_protocol(spec):
    """What protocol.json records for a case: its spec and pinned config contents."""
    config = OmegaConf.to_container(OmegaConf.load(spec["config"]), resolve=False)
    if "wandb" in spec:
        config["wandb"] = spec["wandb"]
    return {"spec": spec, "config": config}


def protocol_conflict(protocol, path):
    """True when ``path`` holds a stored protocol a resume would refuse."""
    return path.exists() and selection_protocol(
        json.loads(path.read_text())
    ) != selection_protocol(protocol)


def check_manifest(specs, output=None):
    """Validate every case without Ray or training; return (rows, errors).

    With ``output``, also flag cases whose stored protocol.json a resume would
    refuse. Each row is (case, training trials, policies, inference trials, NFE,
    state) for a one-line summary per case.
    """
    rows, errors, names = [], [], set()
    for spec in specs:
        name = spec.get("name", "?")
        try:
            if name in names:
                raise ValueError("Duplicate case name")
            names.add(name)
            validate(spec)
            if not Path(spec["config"]).exists():
                raise FileNotFoundError(f"config {spec['config']} is missing")
            state = "new"
            if output is not None:
                stored = Path(output) / name / "protocol.json"
                if protocol_conflict(case_protocol(spec), stored):
                    raise ValueError(f"{stored} differs; a resume would refuse it")
                if stored.exists():
                    state = "resumes"
        except Exception as error:  # report every bad case, not only the first
            errors.append(f"{name}: {error}")
            continue
        policies = spec["inference"]
        rows.append(
            (
                name,
                spec["training"]["trials"],
                len(policies),
                sum(policy["trials"] for policy in policies),
                policies[0].get("nfe", spec["evaluation"].get("nfe")),
                state,
            )
        )
    return rows, errors


def print_check(rows, errors):
    header = ("case", "train", "policies", "inference", "nfe", "state")
    width = max([len(header[0])] + [len(row[0]) for row in rows])
    print(f"{header[0]:{width}}  " + "  ".join(f"{h:>9}" for h in header[1:]))
    for row in rows:
        print(f"{row[0]:{width}}  " + "  ".join(f"{str(v):>9}" for v in row[1:]))
    trained = sum(row[1] for row in rows)
    print(
        f"{len(rows)} cases, {trained} training runs, "
        f"{sum(row[1] * row[3] for row in rows)} inference trials"
    )
    for error in errors:
        print("ERROR", error)
