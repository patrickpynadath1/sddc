# Nested training and inference tuning

Each [experiment case](experiments.md) runs one workflow through
`python -m core.sweeps.nested_tuning`:

1. An outer Optuna candidate obtains a checkpoint.
2. Every configured sampler receives an inference search on validation examples.
3. The best validation score across those samplers is the outer candidate's score.
4. The outer optimizer selects the training parameters and checkpoint using that score.
5. The selected checkpoint, sampler and inference parameters receive one final evaluation.

Inference-only tuning uses exactly the same workflow: one outer candidate with
an empty training search space obtains an existing checkpoint. Only checkpoint
acquisition differs; there is no separate inference-only selection/evaluation path.

The driver holds no GPU reservation. Ray workers run training and generation;
a training worker exits before the inner search starts. Outer candidates execute
sequentially within a case; separate cases and inner evaluations have their own
concurrency settings.

## Configuration

A manifest is a JSON list of experiment-case specifications. The three-task builder now
emits this format directly. Here is a minimal inference-only case:

```python
spec = {
    "name": "my-method-my-task",
    "config": "/path/to/config.yaml",
    "training": {
        "checkpoint": "/path/to/last.ckpt",
        "space": {},
        "trials": 1,
    },
    "evaluation": {
        "dataset": "validation",
        "score": {"kind": "metric", "metric": "accuracy"},
        "direction": "maximize",
        "nfe": 128,
        "seeds": [41, 42],
        "test_seeds": [1041, 1042],
        "tuning_indices": [0, 1],  # Supply your full reserved validation IDs.
        "test_indices": [2, 3],    # Disjoint held-out IDs in the same dataset view.
    },
    "inference": [{
        "name": "ancestral",
        "sampler": {
            "_target_": "core.samplers.hybrid.HybridSampler",
            "steps": 127,
            "final_denoise": "greedy",
        },
        "budget_parameter": "steps",
        "space": {
            "algorithm.predictor.temperature": {
                "type": "float", "low": 0.5, "high": 1.5,
            },
        },
        "initial_points": [{"algorithm.predictor.temperature": 1.0}],
        "trials": 16,
    }],
    "resources": {"cpu": 4, "gpu": 1},
}
# json.dump([spec], open("nested-manifest.json", "w"), indent=2)
```

To search training hyperparameters, replace just `training`:

```python
spec["training"] = {
    "space": {
        "optimizer.lr": {"type": "float", "low": 1e-4, "high": 1e-3, "log": True},
        "optimizer.weight_decay": [0.0, 0.01, 0.1],
    },
    "trials": 8,
    "seed": 42,
    "initial_points": [{"optimizer.lr": 3e-4, "optimizer.weight_decay": 0.0}],
}
```

Training budget, training seed, task and method stay in the source config. Each
training candidate starts fresh (except retries of that same candidate). Training
search keys are paths to existing configuration fields. Use unresolved Hydra
configs when changing linked fields; in resolved snapshots, change the actual
consumed field, such as `algorithm.model.dropout`, rather than a detached
copy under `model`.

Both search levels support categorical lists, continuous float distributions and
integer distributions (`type: int`, inclusive `low`/`high`, optional `step` or
`log`). Add sampler policies to `inference` to compare multiple samplers. All
policies use the same validation metric and examples. Each has its own budget.

### Search algorithm

Each study (`training` and every `inference` policy) takes an optional `search`
block naming an Optuna sampler; options go to its constructor unchanged:

```python
"search": {"algorithm": "tpe"}                                   # default
"search": {"algorithm": "tpe", "multivariate": True, "group": True}
"search": {"algorithm": "gp"}                                    # Gaussian-process BO
"search": {"algorithm": "random"}
"search": {"algorithm": "qmc", "scramble": True}                 # quasi-random
```

`gp` runs Optuna's `GPSampler` for small continuous spaces. Use `when: {key: value}` in `space` to suggest a parameter only when an earlier parameter matches, and include `algorithm.predictor.top_p` to tune nucleus filtering.

### Two-stage selection and pooled seeds

Add `two_stage` to `evaluation` to re-score each policy's top candidates on disjoint validation prompts before picking a winner:

```python
"two_stage": {
    "stage1": 64,
    "stage2": 256,
    "finalists": 3,
    "stage2_seeds": [2041],
    "stage2_bootstrap": 200,  # optional; requires score.per_example
}
```

Optuna scores every trial on the first `stage1` prompts of `tuning_indices`. Each policy's top `finalists` are then re-scored on the next disjoint `stage2` prompts using `stage2_seeds`, and the highest-ranked stage-2 candidate wins across policies. For distributional metrics such as [MAUVE](../tasks/mauve.md), set `score.pool_seeds: true` to pool all seeds' records into one sample before scoring. If you need test-only metrics or extra NFE sweeps, set `test_score`, `test_overrides`, or `extra_test_nfe` in `evaluation`; selection never reads them.

The default is Optuna's `TPESampler` with its default options, which is what
every existing protocol used. With 16 trials, TPE spends its first 10
(`n_startup_trials`) on random proposals after any `initial_points`, and with
`--concurrency` above 1 its guided proposals ignore still-running trials unless
`constant_liar` is set. The study's `seed` (default 42) seeds the sampler; a
resumed TPE or random study is reseeded by its trial count so it never repeats a
proposal, while QMC keeps its seed because it indexes a fixed sequence by trial
number. The `search` block is part of the protocol: changing it needs a new case.

### Failed candidates

`on_failure` (per study, default `skip`) decides what a failed candidate does,
for example a worker exception, a non-finite score or a sampler exceeding its
NFE budget. With `skip`, the failure is logged, appended to the study's
`skipped.jsonl` and listed under `skipped_trials` in its `selected.json`, and the
search continues. A skipped candidate counts against the trial budget and is not
retried on resume; pass `--retry-skipped` to retry skipped candidates once more
after fixing a transient cause. A policy whose every trial failed is left out of
sampler selection; a training candidate whose every policy failed is itself
skipped, and a case with no successful candidate stops with an error. With
`stop`, the first failure stops the case after running work finishes (an
enclosing training study never skips it) and a rerun retries it. Each failed
candidate keeps its traceback in `failure.json`.

```bash
uv run --locked --extra tuning --extra scoring --extra tracking \
  python -m core.sweeps.nested_tuning nested-manifest.json \
  --output $SDDC_STORAGE_ROOT/runs/nested-tuning \
  --concurrency 4
```

This connects to the existing Ray cluster. Each worker requests one GPU by default;
CPU-only tests can specify `resources: {"cpu": 1, "gpu": 0}`.

## Validation boundary and monitoring

Periodic generation callbacks remain enabled according to the training config.
A task adapter restricts **both generation callbacks and validation-loss batches**
to the specified validation IDs. Training data is unchanged. Validation workers
receive no final-test indices or seeds. Callback subset indices are local to the
restricted dataset; the training config records the mapping to original indices.

Outer candidates use the final training checkpoint (`last.ckpt`) and the inner
search's validation score. They never receive a test score. Final evaluation runs
once, after selecting the outer candidate and sampler. It does not feed back to
Optuna. The final evaluator uses the original task definition, not the restricted
training-time adapter, so final indices retain their original meaning.

The implementation currently selects scalar task metrics (including accuracy,
Text8 lexical counts and BLEU). It does not run judge scoring or early pruning.
Parallel Optuna proposals can depend on completion order despite fixed seeds.
Matching search budgets and checking winners across training seeds remain
experimental-design decisions.

## Checking, monitoring and archiving

Before launching, validate a manifest without Ray or training:

```bash
uv run --locked --extra tuning --extra scoring python -m core.sweeps.nested_tuning \
  MANIFEST --check [--output RUNS]
```

It runs the same validation a case run does, prints one row per case (training trials,
policies, inference trials, NFE) and totals, and with `--output` says whether each case is
new or resumes, refusing cases whose stored `protocol.json` changed.

While running, `uv run --locked python -m core.analysis.status RUNS` reports each case as
`done`, `running` (files changed recently), `failed`, `partial` or `not started`. It reads
files only and never takes the driver lock.

When cases finish, `scripts/archive_runs.py RUNS --output NAME.tar.gz --verify
experiments/<example>/analyze.py` packs the run tree without checkpoints (mtimes, provenance
and checksums kept) and checks that the analysis gives the same results from the archive.

## Persistence and resumption

Each case saves a local configuration snapshot and full protocol. Workers use
that snapshot, including when the checkpoint already exists. Each search
has an Optuna SQLite database, candidate artifacts and `selected.json`. Training
candidates save `trained.json`, the training checkpoint/config, and an unwrapped
`evaluation-config.yaml`; each contains its own inference studies. The root saves
`selected.json` and `final/result.json`, including the chosen configuration.

Rerunning the same manifest resumes interrupted candidates and reuses completed
training/evaluation stages. Failed candidates follow `on_failure` (above). Every
worker start appends a line (time, host, PID, GPUs, source, Ray task) to
`attempts.jsonl` in its output directory, and its result records the attempt
count, so Ray retries after a worker crash and driver-level resumes are
visible. Changing a protocol or source config requires a new case
name. The resume check ignores execution metadata (`resources`, including Ray
queue labels, and `wandb`), so a case can move queues without renaming; it still
covers the evaluation partitions, budgets, search spaces and pinned config.
A fixed or trained checkpoint is pinned by content SHA-256 hash and file size
(`sha256` and `size`) in `trained.json`; replacing that file with different contents
stops the case. Candidate results,
`trained.json` and `final/result.json` record the source snapshot
(`SDDC_SOURCE_ID`, `_REV`, `_DIRTY`) that produced them. File locks prevent concurrent drivers or duplicate candidates from writing
the same artifacts simultaneously. Checkpoints and output directories must be on
storage visible to every Ray worker. W&B logging uses the source config's tracking
settings through the existing training/evaluation runner. A top-level `wandb`
configuration can override the source config tracking settings.

This is the only execution path: inference-only cases, training searches and
retraining all go through it. Prepare a manifest with
[`core.sweeps.prepare`](programmatic-sweeps.md), then run it:

```bash
uv sync --locked --extra tuning --extra scoring --extra tracking
uv run --locked --extra tuning --extra scoring --extra tracking \
  python -m core.sweeps.nested_tuning /path/to/plan/manifest.json \
  --output /path/to/new-experiment --address auto \
  --case-concurrency 4 --concurrency 1
```

Start Ray through the same `uv run` command and extras. `--case-concurrency`
allows independent experiment cases to progress together; `--concurrency`
is the number of inference candidates per case. Ray reserves a GPU only for an
actual training or evaluation worker, never for the case coordinator.

To learn base-path progress for continuous views (Gaussian, blurring, simplex,
spherical), apply [`configs/information_path/time_map/cdcd.yaml`](../../configs/information_path/time_map/cdcd.yaml)
to them in the sweep config. The learned clock is a registered module saved with
the model and reused during inference; validation and generation do not update
it. Each case trains once from scratch, then tunes inference, then evaluates only
the validation-selected winner. Existing checkpoints and case directories are not
overwritten.

### Sampler evaluation budgets

NFE is an upper bound on reported model evaluations, including terminal decoding.
The worker applies inference overrides before asking samplers that expose
`steps_for_nfe(nfe)` to allocate their step budget. `ComposedSampler` accounts
for its optional corrector evaluations; unused calls are left over when a whole
predictor/corrector step cannot fit. Existing samplers without this method retain
the one-call-per-step plus terminal-call convention. The worker also checks
the actual reported NFE after evaluation. New samplers with a different call
cost must implement this method.

## Samplers without an iteration-count parameter

For cached autoregressive decoding, set the inference policy's
`budget_parameter: null`. The runner will not inject `steps` into that sampler;
it still checks the measured `max_nfe` against the evaluation budget. Set the AR
budget to the sequence capacity, and report actual model calls rather than
claiming parity with a diffusion step budget. Hydra preparation additionally uses
`preparation.sampler_budget_parameter: null` to leave the native sampler unchanged.

## Recovering a completed training worker

If a retry finds `last.ckpt` with `global_step >= trainer.max_steps`, it rebuilds
the evaluation handoff without constructing another trainer. Partial checkpoints
resume normally. This recovery assumes the existing case's pinned protocol and
config; changing training settings requires a new case. Tracking shutdown errors
are logged but cannot turn a successfully saved final checkpoint into a training
failure. Training errors themselves still propagate.

### Diagnosing failed and recovered candidates

An outer trial scores a trained checkpoint after inference tuning, so its `FAIL`
state does not imply that training failed. Check `trained.json`, checkpoints and
the inner inference study. During recovery, historical failed rows remain until
the retry produces a completed trial. Each newly failed candidate preserves its
parameters and full traceback in `candidates/<id>/failure.json`, including failures
in the retry path. This file is historical evidence; `result.json` indicates a
subsequent successful recovery.
