# SDDC documentation

SDDC (Some DLM Design Choices) supports controlled experiments on diffusion language model recipes. Documentation is organized by the four [Diátaxis](https://diataxis.fr/) types—pick the one that matches what you need right now.

## 1. Tutorial (learn by doing)

- [Getting started](getting-started.md): install with `uv`, verify your environment, and run a CPU smoke test.

## 2. How-to guides (accomplish a task)

### Run training, sampling, and sweeps
- [Input reliability study](../experiments/input-reliability/README.md): reproduce the 14-recipe coding-theory study and Sudoku hint ladder.
- [Experiments, cases, studies, and runs](guides/experiments.md)
- [Nested training and inference tuning](guides/nested-tuning.md): Optuna training/sampler search, GP/TPE, two-stage confirmation, and pooled-seed scoring.
- [Preparing sweeps](guides/programmatic-sweeps.md)
- [Frontier sweeps](guides/frontier-sweeps.md)
- [Training](guides/training.md)
- [Sampling and evaluation](guides/sampling-and-evaluation.md)
- [Small-task evaluation suite](guides/evaluation-suite.md)
- [Checkpointing](guides/checkpointing.md)
- [Distributed training](guides/distributed-training.md)
- [Remote execution on a GPU server](guides/remote-execution.md)
- [Encoder/decoder wrappers and caching](guides/encoder-decoder.md)

### Extend SDDC
- [Add a component](extending/adding-a-component.md)
- [Add a method](extending/adding-a-method.md)
- [Add a task](extending/adding-a-task.md)

## 3. Reference (look up exact interfaces and configs)

### Components
| Recipe part | References |
| --- | --- |
| Information path | [Representations](components/representations.md), [processes](components/processes.md), [noise schedules](components/noise-schedules.md) |
| Denoising task | [Models](components/models.md), [predictors](components/predictors.md), [objectives](components/objectives.md), [time sampling](components/time-sampling.md) |
| Inference settings | [Samplers](components/samplers.md), [Ψ-samplers](components/psi-sampler.md) |
| Coordination | [Algorithms](components/algorithms.md) |
| Modifiers | [Self-conditioning](modifiers/self-conditioning.md), [block diffusion](modifiers/block-diffusion.md), [variable-length / insertion](modifiers/variable-length.md) |

### Method presets
- [Runnable paper presets](guides/paper-recipes.md)
- [Discrete diffusion](methods/discrete-diffusion.md) (MDLM, uniform, SEDD, DUO, D3PM), [GIDD](methods/gidd.md), [BlockGen](methods/blockgen.md)
- [Gaussian diffusion](methods/gaussian-diffusion.md), [RePlaid](methods/replaid.md), [Simplex diffusion](methods/simplex-diffusion.md), [Spherical flow matching](methods/spherical-flow-matching.md), [vMF spherical flows](methods/vmf-spherical-flows.md), [Rank-linear schedules](methods/rank-linear-schedules.md)
- [Blurring diffusion](methods/blurring-diffusion.md), [PCA blurring](methods/pca-blurring.md)
- [Hybrids](methods/hybrids.md), [Insertion and deletion](methods/insertion.md), [Autoregressive and permuted AR](methods/autoregressive.md)

### Tasks and metrics
- [Task conventions](tasks/overview.md)
- [Sudoku](tasks/sudoku.md), [Text8](tasks/text8.md), [TinyStories](tasks/tinystories.md), [MAUVE](tasks/mauve.md)
- [N-Queens](tasks/nqueens.md), [Mazes](tasks/maze.md), [OpenWebText](tasks/openwebtext.md), [TinyGSM](tasks/tinygsm.md)

### Validation
- [Compatibility matrix](validation/compatibility.md) (generated from CPU smoke runs)
- [Coverage and limitations](validation/coverage.md)
- [Recorded results on earlier code](validation/reproduction-results.md)

## 4. Explanation (understand the design)

- [Recipe overview](concepts/recipe.md): the three recipe parts and cross-cutting modifiers.
- [Information path](concepts/information-path.md), [denoising task](concepts/denoising-task.md), [inference settings](concepts/inference-settings.md).
- [Architecture](concepts/architecture.md): ownership boundaries across training and generation.
- [Component contracts](concepts/component-contracts.md): tensor semantics, masks, prediction domains, and `IncompatibleRecipeError`.
- [Configuration](concepts/configuration.md): how Hydra groups compose a recipe, task, and sampler.
