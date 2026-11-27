"""Read and flatten aggregate metrics, excluding sample records."""

import math


NON_METRIC_KEYS = {"records", "generated_lengths", "insertion_truncated", "block_lengths"}


def scalar_metrics(value, prefix=""):
    if isinstance(value, dict):
        for name, child in value.items():
            if name not in NON_METRIC_KEYS:
                yield from scalar_metrics(child, f"{prefix}/{name}" if prefix else name)
    elif isinstance(value, list):
        for index, child in enumerate(value):
            label = child.get("min_length", index) if isinstance(child, dict) else index
            yield from scalar_metrics(child, f"{prefix}/{label}")
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        yield prefix, value


def metric_value(result, path):
    for key in path.split("/"):
        if isinstance(result, list):
            if result and isinstance(result[0], dict) and "min_length" in result[0]:
                result = next(row for row in result if str(row["min_length"]) == key)
            else:
                result = result[int(key)]
        else:
            result = result[key]
    value = float(result)
    if not math.isfinite(value):
        raise ValueError(f"Nonfinite metric: {path}")
    return value
