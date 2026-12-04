"""Analyze input-reliability runs and compare against expected.csv.

    python experiments/input-reliability/analyze.py RUN_ROOT [RUN_ROOT ...] [--output DIR]

Reads nested-tuning case directories under each RUN_ROOT (from
input_reliability_discrete, input_reliability_continuous, and
input_reliability_hybrids), writes ``input_reliability_results.json`` when
``--output`` is given, and prints each cell alongside the published numbers in
``expected.csv``.
"""

import argparse
import csv
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from core.analysis import load_cases, merge_cases, short_parameters  # noqa: E402

TASKS = {
    "sudoku_hard": "sudoku_hard",
    "text8": "text8",
    "tinystories-bpe-10000": "tinystories",
}
DISCRETE = {"masked": "masked", "uniform": "uniform", "uniform_posterior_ce": "uniform"}
CONTINUOUS = {
    "gaussian_embedding": "gaussian",
    "simplex": "simplex",
    "spherical": "spherical",
    "spherical_vmf": "vmf",
}
ARMS = {"none": "none", "expected_embedding": "sc"}
POLICY_NAMES = {"psi": "psi_controller"}
FAMILY_ORDER = {"discrete": 0, "continuous": 1, "hybrid": 2}
TASK_ORDER = {"sudoku_hard": 0, "text8": 1, "tinystories": 2}
ARM_ORDER = {"none": 0, "sc": 1}


def canonical_policy(name):
    return POLICY_NAMES.get(name, name)


def parse_cell(case):
    """Map a case to (task, family, recipe, arm), or None if outside the study."""
    if case.task not in TASKS:
        return None
    head, sep, feedback = case.recipe.rpartition("-")
    if not sep or feedback not in ARMS:
        return None
    task, arm = TASKS[case.task], ARMS[feedback]
    if head in DISCRETE:
        return task, "discrete", DISCRETE[head], arm
    if head in CONTINUOUS:
        return task, "continuous", CONTINUOUS[head], arm
    disc, sep2, cont = head.partition("-")
    if sep2 and disc in DISCRETE and cont in CONTINUOUS:
        return task, "hybrid", f"{DISCRETE[disc]}+{CONTINUOUS[cont]}", arm
    return None


def r5(value):
    if isinstance(value, list):
        return [round(v, 5) for v in value]
    return round(value, 5)


def summarize_case(case):
    task, family, recipe, arm = parse_cell(case)
    winner, tied = case.winner()
    row = {"task": task, "family": family, "recipe": recipe, "arm": arm, "case": case.name}
    if winner is None or case.test is None:
        return {**row, "pending": True}
    row.update(
        test=r5(case.test),
        test_seeds=r5(case.test_seeds),
        validation=r5(case.policies[winner].validation),
        policy=canonical_policy(case.selected or winner),
        samplers={
            canonical_policy(p.name): {
                "validation": r5(p.validation),
                "seeds": r5(p.seeds),
                "params": short_parameters(p.parameters),
            }
            for p in case.policies.values()
        },
    )
    if len(tied) > 1:
        row["tie"] = [canonical_policy(name) for name in tied]
    return row


def load_expected(path=HERE / "expected.csv"):
    with Path(path).open(newline="") as handle:
        return {
            (row["task"], row["recipe"], row["arm"]): row
            for row in csv.DictReader(handle)
        }


def analyze(roots):
    cases = merge_cases([c for root in roots for c in load_cases(root)])
    rows = []
    for case in cases:
        if parse_cell(case) is not None:
            rows.append(summarize_case(case))
    rows.sort(
        key=lambda r: (
            TASK_ORDER[r["task"]],
            FAMILY_ORDER[r["family"]],
            r["recipe"],
            ARM_ORDER[r["arm"]],
        )
    )
    return rows


def format_comparison(rows, expected):
    lines = [
        "| task | recipe | arm | rerun | expected | delta | policy (rerun / expected) |",
        "| --- | --- | --- | ---: | ---: | ---: | --- |",
    ]
    for row in rows:
        exp = expected.get((row["task"], row["recipe"], row["arm"]))
        exp_val = float(exp["test"]) if exp and exp["test"] != "" else None
        exp_pol = exp["policy"] if exp else "-"
        if row.get("pending"):
            exp_str = f"{exp_val:.4f}" if exp_val is not None else "-"
            lines.append(
                f"| {row['task']} | {row['recipe']} | {row['arm']} | pending | {exp_str} | - | - / {exp_pol} |"
            )
            continue
        delta = f"{row['test'] - exp_val:+.4f}" if exp_val is not None else "-"
        exp_str = f"{exp_val:.4f}" if exp_val is not None else "-"
        lines.append(
            f"| {row['task']} | {row['recipe']} | {row['arm']} | {row['test']:.4f} | "
            f"{exp_str} | {delta} | {row['policy']} / {exp_pol} |"
        )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rows = analyze(args.roots)
    expected = load_expected()
    if args.output is not None:
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "input_reliability_results.json").write_text(
            json.dumps({"rows": rows}, indent=2) + "\n"
        )
    print(format_comparison(rows, expected))


if __name__ == "__main__":
    main()
