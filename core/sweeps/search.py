"""Optuna validation-only search loop with SQLite thread safety and recovery."""

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import hashlib
import json
import logging
import math
from pathlib import Path
import traceback

from .protocol import (
    StopSearch,
    lock,
    save,
    source_identity,
    two_stage_subsets,
)


def _make_sampler(settings, completed_trials=0):
    from . import nested_tuning

    return nested_tuning.make_sampler(settings, completed_trials)


def active(distribution, values):
    """A parameter with ``when: {key: value or [values]}`` exists only under that condition."""
    when = {} if isinstance(distribution, list) else distribution.get("when") or {}
    return all(
        values.get(key) in (expected if isinstance(expected, list) else [expected])
        for key, expected in when.items()
    )


def suggest(trial, space):
    values = {}
    for key, distribution in space.items():
        if not active(distribution, values):
            continue  # The sampler keeps its configured value for this parameter.
        if isinstance(distribution, list):
            values[key] = trial.suggest_categorical(key, distribution)
        elif distribution["type"] == "categorical":
            values[key] = trial.suggest_categorical(key, distribution["choices"])
        elif distribution["type"] == "float":
            values[key] = trial.suggest_float(
                key,
                distribution["low"],
                distribution["high"],
                log=distribution.get("log", False),
            )
        elif distribution["type"] == "int":
            values[key] = trial.suggest_int(
                key,
                distribution["low"],
                distribution["high"],
                step=distribution.get("step", 1),
                log=distribution.get("log", False),
            )
        else:
            raise ValueError(f"Unknown distribution for {key}")
    return values


def search(directory, settings, direction, objective, concurrency, retry_skipped=False):
    """The same validation-only loop for training and inference candidates.

    With ``on_failure: skip`` (the default) a failed candidate is recorded in
    ``skipped.jsonl`` and ``selected.json`` and the search continues; it still
    counts against the trial budget and is not retried on resume. With
    ``on_failure: stop`` the first failure stops the search after running work
    finishes, and a rerun retries it. ``retry_skipped`` retries skipped
    candidates once more on this run. Returns None when every trial failed.
    """
    import optuna

    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    skip = settings.get("on_failure", "skip") == "skip"
    log = logging.getLogger(__name__)
    study = optuna.create_study(
        storage=f"sqlite:///{directory / 'optuna.sqlite'}",
        study_name="search",
        direction=direction,
        load_if_exists=True,
        sampler=_make_sampler(settings),
    )
    if study.trials:
        study.sampler = _make_sampler(settings, len(study.trials))
    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]

    def still_skipped(trials):
        # A skipped candidate later retried successfully is no longer skipped.
        # Deduplicate by params so repeated failed retries do not steal budget.
        seen, unique = set(), []
        for t in trials:
            if not t.user_attrs.get("skipped") or any(
                c.params == t.params for c in completed
            ):
                continue
            key = json.dumps(t.params, sort_keys=True)
            if key not in seen:
                seen.add(key)
                unique.append(t)
        return unique

    skipped = [] if retry_skipped else still_skipped(study.trials)
    if not study.trials:
        for point in settings.get("initial_points", []):
            study.enqueue_trial(point)

    def record_skip(number, parameters, error, output):
        entry = {
            "trial": number,
            "parameters": parameters,
            "error": f"{type(error).__name__}: {error}",
            "failure": str(output / "failure.json"),
        }
        with (directory / "skipped.jsonl").open("a") as handle:
            handle.write(json.dumps(entry, sort_keys=True) + "\n")
        log.warning(
            "Skipped failed candidate %s in %s: %s", number, directory, entry["error"]
        )
        return entry

    def candidate_directory(parameters):
        key = hashlib.sha256(
            json.dumps(parameters, sort_keys=True).encode()
        ).hexdigest()[:20]
        return directory / "candidates" / key

    def candidate(parameters):
        # Retry a completed stage without repeating training or generation.
        # Never write to Optuna's SQLite trial object from worker threads.
        output = candidate_directory(parameters)
        result_path = output / "result.json"
        with lock(output / ".candidate.lock"):
            if result_path.exists():
                result = json.loads(result_path.read_text())
            else:
                try:
                    result = objective(parameters, output)
                    if not math.isfinite(result["score"]):
                        raise ValueError("Nonfinite validation score")
                except Exception:
                    # Preserve the actual worker exception even if the driver is
                    # waiting on other cases or this is a recovered trial.
                    save(
                        output / "failure.json",
                        {
                            "parameters": parameters,
                            "traceback": traceback.format_exc(),
                        },
                    )
                    raise
                result = {**result, "source": source_identity()}
                save(result_path, result)
        return result["score"], output, result_path

    # Finish interrupted candidates before proposing new configurations. Trials
    # skipped under on_failure=skip stay skipped.
    for old in study.trials:
        if old.state == optuna.trial.TrialState.RUNNING:
            study.tell(old.number, state=optuna.trial.TrialState.FAIL)
        if old.state not in (
            optuna.trial.TrialState.RUNNING,
            optuna.trial.TrialState.FAIL,
        ) or (old.user_attrs.get("skipped") and not retry_skipped):
            continue
        expected = {k for k, d in settings["space"].items() if active(d, old.params)}
        if set(old.params) != expected or any(
            t.params == old.params for t in completed + skipped
        ):
            continue
        retry = optuna.trial.FixedTrial(old.params)
        parameters = suggest(retry, settings["space"])
        try:
            score, output, result_path = candidate(parameters)
        except Exception as error:
            if not skip or isinstance(error, StopSearch):
                raise
            entry = record_skip(
                old.number, parameters, error, candidate_directory(parameters)
            )
            marker = optuna.trial.create_trial(
                params=old.params,
                distributions=old.distributions,
                state=optuna.trial.TrialState.FAIL,
                user_attrs={"skipped": True, "error": entry["error"]},
            )
            study.add_trial(marker)
            skipped.append(marker)
            continue
        recovered = optuna.trial.create_trial(
            params=old.params,
            distributions=old.distributions,
            value=score,
            user_attrs={"candidate": str(output), "result_path": str(result_path)},
        )
        study.add_trial(recovered)
        completed.append(recovered)

    remaining = settings["trials"] - len(completed) - len(skipped)
    # SQLite cannot safely claim queued trials from multiple optimizer threads.
    # The driver owns all SQLite trial reads/writes; only evaluations run in parallel.
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        pending = {}
        failure = None
        while remaining > 0 or pending:
            while failure is None and remaining > 0 and len(pending) < concurrency:
                trial = study.ask()
                parameters = suggest(trial, settings["space"])
                trial.set_user_attr("candidate", str(candidate_directory(parameters)))
                pending[pool.submit(candidate, parameters)] = (trial, parameters)
                remaining -= 1
            if not pending:
                break
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                trial, parameters = pending.pop(future)
                try:
                    score, _, result_path = future.result()
                except Exception as exc:
                    if skip and not isinstance(exc, StopSearch):
                        entry = record_skip(
                            trial.number,
                            parameters,
                            exc,
                            candidate_directory(parameters),
                        )
                        trial.set_user_attr("skipped", True)
                        trial.set_user_attr("error", entry["error"])
                    else:
                        log.exception("Search candidate failed in %s", directory)
                        failure = failure or exc
                    study.tell(trial, state=optuna.trial.TrialState.FAIL)
                else:
                    trial.set_user_attr("result_path", str(result_path))
                    study.tell(trial, score)
            # Save results from already-running evaluations before surfacing an error.
            if failure is not None and not pending:
                if isinstance(failure, StopSearch):
                    raise failure
                raise StopSearch(f"{type(failure).__name__}: {failure}") from failure
    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    skipped = [
        {"trial": t.number, "parameters": t.params, "error": t.user_attrs.get("error")}
        for t in still_skipped(study.trials)
    ]
    if not any(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials):
        if skip:
            log.warning("Every candidate failed in %s; see skipped.jsonl", directory)
            save(
                directory / "selected.json", {"selected": None, "skipped_trials": skipped}
            )
            return None
        raise StopSearch(f"No completed candidates in {directory}")
    best = study.best_trial
    result = json.loads(Path(best.user_attrs["result_path"]).read_text())
    selected = {**result, "parameters": best.params, "skipped_trials": skipped}
    save(directory / "selected.json", selected)
    return selected


def ranked(entries, direction):
    """Best first; ties keep the earlier trial (deterministic on resume)."""
    sign = -1 if direction == "maximize" else 1
    return sorted(entries, key=lambda e: (sign * e["score"], e["trial"]))


def completed_trials(directory):
    """(trial number, parameters, score) of every completed trial of a study."""
    import optuna

    study = optuna.load_study(
        storage=f"sqlite:///{Path(directory).resolve() / 'optuna.sqlite'}",
        study_name="search",
    )
    return [
        {"trial": t.number, "parameters": t.params, "score": t.value}
        for t in study.trials
        if t.state == optuna.trial.TrialState.COMPLETE
    ]


def two_stage_search(
    directory,
    policy,
    direction,
    evaluate,
    evaluation,
    concurrency,
    retry_skipped=False,
):
    """Two-stage selection of one policy's trials.

    Stage 1: the policy's Optuna study proposes ``trials`` candidates, each scored on the
    first ``stage1`` tuning prompts with the tuning seeds (the study sees only these
    scores). Stage 2: the best ``finalists`` (default 3) are re-scored on the next
    ``stage2`` prompts of the pool (disjoint from stage 1) with ``stage2_seeds`` and
    ``stage2_overrides`` (e.g. a bootstrap); the best stage-2 score is selected. Every
    evaluation is cached by its parameters, so a resumed run repeats nothing and
    selects the same candidate. Ties keep the earlier trial.
    """
    stages = evaluation["two_stage"]
    first_indices, second_indices = two_stage_subsets(evaluation)
    directory = Path(directory).resolve()
    skip = policy.get("on_failure", "skip") == "skip"
    log = logging.getLogger(__name__)

    def first(parameters, output):
        return evaluate(parameters, output, indices=first_indices)

    if search(directory, policy, direction, first, concurrency, retry_skipped) is None:
        return None
    entries = ranked(completed_trials(directory), direction)

    def score_round(name, candidates, **options):
        folder = directory / name

        def run(entry):
            key = hashlib.sha256(
                json.dumps(entry["parameters"], sort_keys=True).encode()
            ).hexdigest()[:20]
            output = folder / "candidates" / key
            path = output / "result.json"
            with lock(output / ".candidate.lock"):
                if (
                    not path.exists()
                    and (output / "skipped.json").exists()
                    and not retry_skipped
                ):
                    return None  # A recorded skip stays skipped, as in search().
                if not path.exists():
                    try:
                        result = evaluate(entry["parameters"], output, **options)
                        if not math.isfinite(result["score"]):
                            raise ValueError("Nonfinite validation score")
                    except Exception as error:
                        save(
                            output / "failure.json",
                            {
                                "parameters": entry["parameters"],
                                "traceback": traceback.format_exc(),
                            },
                        )
                        if isinstance(error, StopSearch):
                            raise
                        if not skip:
                            raise StopSearch(
                                f"{type(error).__name__}: {error}"
                            ) from error
                        log.warning(
                            "Skipped %s candidate %s in %s: %s",
                            name,
                            entry["trial"],
                            directory,
                            error,
                        )
                        save(
                            output / "skipped.json",
                            {"error": f"{type(error).__name__}: {error}"},
                        )
                        return None
                    save(path, {**result, "source": source_identity()})
                result = json.loads(path.read_text())
            return {**entry, "score": result["score"], "result_path": str(path)}

        # As in search(): stop submitting after a failure, finish running work, then raise.
        scored, failure, queue = [], None, list(candidates)
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            pending = set()
            while queue or pending:
                while failure is None and queue and len(pending) < concurrency:
                    pending.add(pool.submit(run, queue.pop(0)))
                if not pending:
                    break
                done, pending = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    try:
                        result = future.result()
                    except Exception as error:
                        failure = failure or error
                        continue
                    if result is not None:
                        scored.append(result)
        if failure is not None:
            raise failure
        return ranked(scored, direction)

    finalists = entries[: stages.get("finalists", 3)]
    final = score_round(
        "stage2",
        finalists,
        indices=second_indices,
        seeds=stages["stage2_seeds"],
        overrides=stages.get("stage2_overrides"),
        bootstrap=stages.get("stage2_bootstrap"),
    )
    if not final:
        return None
    best = final[0]
    result = json.loads(Path(best["result_path"]).read_text())
    selected = {
        **result,
        "parameters": best["parameters"],
        "two_stage": {"stage1": entries, "stage2": final},
    }
    save(directory / "selected.json", selected)
    return selected
