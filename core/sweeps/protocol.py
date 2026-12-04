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
EXECUTION_FIELDS = ("resources", "wandb", "priority")

EXTRA_TEST_EXAMPLES = 128

# Sampling-only predictor settings a policy may tune (never the training objective).
PREDICTOR_PARAMETERS = {
    "algorithm.predictor.temperature",
    "algorithm.predictor.commitment",
    "algorithm.predictor.top_p",
}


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
    # Gaussian-process Bayesian optimisation (needs torch and scipy); best for small,
    # continuous spaces. Parameters outside its relative space fall back to random.
    "gp": "GPSampler",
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


def nfe_budgets(evaluation):
    """The NFE budgets a case tunes at: ``nfe`` is one integer or a list of them."""
    nfe = evaluation["nfe"]
    return list(nfe) if isinstance(nfe, list) else [nfe]


def extra_test_subset(evaluation):
    """(indices, seeds) of the extra-budget smoke measurement: a fixed test subset.

    ``extra_test_examples`` prompts (default 128; null = the whole test partition) drawn
    with a fixed seed from ``test_indices``, and ``extra_test_seeds`` (default: the first
    test seed). The same subset for every policy and every resume.
    """
    import random

    test = list(evaluation["test_indices"])
    count = evaluation.get("extra_test_examples", EXTRA_TEST_EXAMPLES)
    indices = (
        test
        if count is None or count >= len(test)
        else sorted(random.Random(0).sample(test, count))
    )
    return indices, list(
        evaluation.get("extra_test_seeds", evaluation["test_seeds"][:1])
    )


def test_settings(evaluation, final):
    """The test split's score and task overrides (``test_score``, ``test_overrides``)."""
    settings = {}
    if evaluation.get("test_score"):
        settings["score"] = evaluation["test_score"]
    if evaluation.get("test_overrides"):
        settings["overrides"] = {
            **final.get("overrides", {}),
            **evaluation["test_overrides"],
        }
    return settings


def two_stage_subsets(evaluation):
    """(stage-1 indices, stage-2 indices): disjoint consecutive slices of the tuning pool."""
    stages = evaluation["two_stage"]
    pool, first = evaluation["tuning_indices"], stages["stage1"]
    return pool[:first], pool[first : first + stages["stage2"]]


def validate_two_stage(spec):
    stages = spec["two_stage"]
    first, second = stages.get("stage1"), stages.get("stage2")
    if any(type(n) is not int or n < 1 for n in (first, second)):
        raise ValueError(
            "Two-stage selection needs positive stage1 and stage2 prompt counts"
        )
    if first + second > len(spec["tuning_indices"]):
        raise ValueError("stage1 + stage2 prompts exceed the tuning pool")
    if type(stages.get("finalists", 3)) is not int or stages.get("finalists", 3) < 1:
        raise ValueError("Two-stage selection needs at least one finalist")
    seeds = stages.get("stage2_seeds", [])
    if not seeds or len(set(seeds)) != len(seeds) or set(seeds) & (
        set(spec["seeds"]) | set(spec["test_seeds"])
    ):
        raise ValueError(
            "Stage-2 seeds must be fresh: unique, unlike tuning and test seeds"
        )
    bootstrap = stages.get("stage2_bootstrap")
    if bootstrap is not None and (type(bootstrap) is not int or bootstrap < 1):
        raise ValueError("stage2_bootstrap must be a positive replicate count")
    if bootstrap and not spec["score"].get("per_example"):
        raise ValueError("stage2_bootstrap needs score.per_example (a per-record path)")
    for override in stages.get("stage2_overrides", {}):
        if not override.startswith("task."):
            raise ValueError(f"Not a stage-2 evaluation override: {override}")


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
    budgets = spec["nfe"] if isinstance(spec["nfe"], list) else [spec["nfe"]]
    if (
        not budgets
        or len(set(budgets)) != len(budgets)
        or any(type(b) is not int or b < 2 for b in budgets)
        or spec["trials"] < 1
    ):
        raise ValueError("Invalid NFE or trial budget")
    if spec["direction"] not in ("minimize", "maximize"):
        raise ValueError("Invalid optimization direction")
    if spec["budget_parameter"] not in (None, "steps", "max_steps"):
        raise ValueError("Unsupported sampler budget parameter")
    seen = []
    for key, distribution in spec["space"].items():
        if key in {"sampler.steps", "sampler.max_steps"} or not (
            key.startswith("sampler.") or key in PREDICTOR_PARAMETERS
        ):
            raise ValueError(f"Not a tunable inference parameter: {key}")
        when = {} if isinstance(distribution, list) else distribution.get("when") or {}
        if any(condition not in seen for condition in when):
            raise ValueError(
                f"{key}: a `when` condition must name an earlier parameter"
            )
        seen.append(key)
    if "two_stage" in spec:
        validate_two_stage(spec)
    extra = spec.get("extra_test_nfe", [])
    if (
        any(type(b) is not int or b < 2 for b in extra)
        or len(set(extra)) != len(extra)
        or (set(extra) & set(budgets))
    ):
        raise ValueError(
            "extra_test_nfe must list distinct NFE budgets not used for tuning"
        )
    count = spec.get("extra_test_examples", EXTRA_TEST_EXAMPLES)
    if count is not None and (type(count) is not int or count < 1):
        raise ValueError("extra_test_examples must be a positive integer or null")
    seeds = spec.get("extra_test_seeds", spec["test_seeds"][:1])
    if (
        not seeds
        or len(set(seeds)) != len(seeds)
        or not set(seeds) <= set(spec["test_seeds"])
    ):
        raise ValueError("extra_test_seeds must be distinct test seeds")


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
    for override in {
        **evaluation.get("overrides", {}),
        **evaluation.get("test_overrides", {}),
        **evaluation.get("extra_test_overrides", {}),
    }:
        if not override.startswith(("task.", "loader.eval_batch_size")):
            raise ValueError(f"Not an evaluation override: {override}")
    if evaluation.get("test_score", {"kind": "metric"}).get("kind") != "metric":
        raise ValueError("test_score must be a scalar task metric")
    for score in (evaluation["score"], evaluation.get("test_score", {})):
        if not isinstance(score.get("pool_seeds", False), bool):
            raise ValueError("score.pool_seeds must be true or false")
    resources = spec.get("resources", {"cpu": 4, "gpu": 1})
    if resources.get("gpu", 1) not in (0, 1) or resources.get("cpu", 4) < 1:
        raise ValueError("Workers require positive CPUs and zero or one whole GPU")
    if not 0 <= resources.get("inference_gpu", resources.get("gpu", 1)) <= 1:
        raise ValueError("inference_gpu is a GPU share between 0 and 1")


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


def generation_cost(spec):
    """Upper-bound generation work of one case: sequences and network calls.

    Counts every validation trial (both two-stage rounds) and the
    final test evaluation(s), per NFE budget and training candidate. Skipped
    candidates and early-stopping samplers make the real cost lower.
    """
    evaluation = spec["evaluation"]
    seeds = len(evaluation["seeds"])
    tuning = test = tuning_calls = test_calls = 0
    for budget in nfe_budgets(evaluation):
        sequences = 0
        for policy in spec["inference"]:
            trials = policy["trials"]
            if "two_stage" in evaluation:
                stages = evaluation["two_stage"]
                sequences += trials * stages["stage1"] * seeds
                finalists = min(stages.get("finalists", 3), trials)
                sequences += finalists * stages["stage2"] * len(stages["stage2_seeds"])
            else:
                sequences += trials * len(evaluation["tuning_indices"]) * seeds
        sequences *= spec["training"]["trials"]
        final = len(evaluation["test_indices"]) * len(evaluation["test_seeds"])
        tuning, test = tuning + sequences, test + final
        tuning_calls += sequences * budget
        test_calls += final * budget
    indices, extra_seeds = extra_test_subset(evaluation)
    final = len(indices) * len(extra_seeds)
    extra = sum(
        len(spec["inference"]) * final for _ in evaluation.get("extra_test_nfe", [])
    )
    extra_calls = sum(
        len(spec["inference"]) * final * b
        for b in evaluation.get("extra_test_nfe", [])
    )
    return {
        "tuning_sequences": tuning,
        "test_sequences": test,
        "extra_test_sequences": extra,
        "tuning_calls": tuning_calls,
        "test_calls": test_calls,
        "extra_test_calls": extra_calls,
        "network_calls": tuning_calls + test_calls + extra_calls,
    }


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
            checkpoint = spec["training"].get("checkpoint")
            if checkpoint and not Path(checkpoint).is_file():
                raise FileNotFoundError(f"fixed checkpoint {checkpoint} is missing")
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
        budgets = nfe_budgets(spec["evaluation"])
        rows.append(
            (
                name,
                spec["training"]["trials"],
                len(policies),
                sum(policy["trials"] for policy in policies),
                budgets[0] if len(budgets) == 1 else "/".join(map(str, budgets)),
                state,
            )
        )
    return rows, errors


def print_check(rows, errors, costs=None):
    """One line per case; ``costs`` ({case: generation_cost}) adds two columns."""
    costs = costs or {}
    header = ("case", "train", "policies", "inference", "nfe", "state")
    if costs:
        header += ("sequences", "calls")
    width = max([len(header[0])] + [len(row[0]) for row in rows])
    print(f"{header[0]:{width}}  " + "  ".join(f"{h:>9}" for h in header[1:]))
    for row in rows:
        extra = ()
        if costs:
            cost = costs[row[0]]
            extra = (
                cost["tuning_sequences"]
                + cost["test_sequences"]
                + cost["extra_test_sequences"],
                cost["network_calls"],
            )
        print(
            f"{row[0]:{width}}  "
            + "  ".join(f"{str(v):>9}" for v in (*row[1:], *extra))
        )
    trained = sum(row[1] for row in rows)
    summary = (
        f"{len(rows)} cases, {trained} training runs, "
        f"{sum(row[1] * row[3] for row in rows)} inference trials"
    )
    if costs:
        sequences = sum(
            c["tuning_sequences"] + c["test_sequences"] + c["extra_test_sequences"]
            for c in costs.values()
        )
        calls = sum(c["network_calls"] for c in costs.values())
        summary += (
            f", {sequences} generated sequences, {calls / 1e6:.1f}M sequence network calls"
        )
    print(summary)
    for error in errors:
        print("ERROR", error)
