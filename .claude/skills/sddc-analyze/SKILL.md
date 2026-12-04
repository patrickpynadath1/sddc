---
name: sddc-analyze
description: Turn SDDC nested-tuning run trees into result tables - run a worked example's analyze.py, compare against its expected.csv, read cases with core.analysis, and judge whether a rerun reproduces published numbers. Use after runs finish, when building figure or blog data, or when numbers look surprising.
---

# Analyze runs

## 1. A worked example

Each example in `experiments/` has an `analyze.py` that reads run roots and writes the
post's tables, then prints a comparison with its `expected.csv`:

```bash
uv run --locked --extra tuning --extra scoring python experiments/input-reliability/analyze.py \
  $SDDC_STORAGE_ROOT/runs/input-reliability-discrete \
  $SDDC_STORAGE_ROOT/runs/input-reliability-continuous \
  $SDDC_STORAGE_ROOT/runs/input-reliability-hybrids \
  --output $SDDC_STORAGE_ROOT/analysis/input-reliability
```

| Study | Reads | Writes | Notes |
| --- | --- | --- | --- |
| `input-reliability` | the three `input-reliability-*` run trees | `input_reliability_results.json` | compares against all 84 cells in `expected.csv` |

Several roots can be passed; cases with the same name are merged (`merge_cases`).

## 2. Ad hoc questions

```python
from core.analysis import load_cases, bleu_parts
cases = load_cases("runs/<name>")          # every protocol.json below the root
for case in cases:
    best, tied = case.winner()               # best validation policy (ties: first listed)
    print(case.name, case.selected, case.test, {p: v.validation for p, v in case.policies.items()})
    records = case.records()                 # {test seed: generated records} of the winner
```

`case.selected`/`case.test` come from `final/result.json`: the policy that won on
validation and its single test score. Never pick a policy by its test score.

## 3. Judge a rerun

- A rerun follows the same protocol, so numbers should be **close, not identical**: one
  training seed, different hardware and kernels. The example READMEs say how a rerun can
  differ; compare against their stated tolerances.
- Read the comparison column by column: a single-cell gap is usually noise; a whole row or a
  flipped ranking is a protocol difference (wrong split, NFE, policy set) until shown
  otherwise.
- Check the selection: the winner should be the best validation policy, the test split
  scored once, budgets matched (NFE), and the evaluation file the committed one.
- For BLEU on TinyStories, report BLEU with and without the brevity penalty and the length
  ratio (`bleu_parts`): a method can "win" on short outputs.

## Done when

`analyze.py` writes its files, every difference from `expected.csv` is within the README's
tolerance or explained, and the numbers you report trace to a `final/result.json`.
