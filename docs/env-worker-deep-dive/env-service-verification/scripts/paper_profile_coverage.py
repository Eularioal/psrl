"""Check controlled profiling coverage before either paper chooses allocations."""

import math
from collections import defaultdict


def profiling_grid(components, queues, lengths):
    """Enumerate deliberate measurements rather than rely on accidental migration."""
    if not queues or not lengths or any(value <= 0 for value in (*queues, *lengths)):
        raise ValueError("Profiling needs positive queue and length choices.")
    return [
        dict(component=component.name, resources=count, queue=queue, length=length)
        for component in components
        for count in component.sizes
        for queue in queues
        for length in lengths
    ]


def audit_profiles(grid, measurements, *, repetitions, calibration_tasks, evaluation_tasks):
    """Require every proposed configuration and exclude held out evaluation tasks."""
    if repetitions < 1 or not calibration_tasks or not evaluation_tasks:
        raise ValueError("Calibration and evaluation identities must be explicit.")
    if set(calibration_tasks) & set(evaluation_tasks):
        raise ValueError("Calibration and evaluation task identities overlap.")
    keys = ("component", "resources", "queue", "length")
    expected = {tuple(row[key] for key in keys) for row in grid}
    collected = defaultdict(list)
    identities = set()
    for row in measurements:
        identity = row["measurement_id"]
        if identity in identities:
            raise ValueError("A profiling measurement was counted twice.")
        identities.add(identity)
        if row["scope"] != "component_service" or row["task_id"] not in calibration_tasks:
            raise ValueError("Profiling must measure component service on independent calibration tasks.")
        if not row.get("source_hash") or not row.get("evidence"):
            raise ValueError("Profiling requires versioned raw evidence.")
        count, elapsed = row["completed_units"], row["elapsed_s"]
        if not all(math.isfinite(value) and value > 0 for value in (count, elapsed)):
            raise ValueError("Profiling service measurements must be finite and positive.")
        collected[tuple(row[key] for key in keys)].append(row)
    missing = {key: repetitions - len(collected[key]) for key in expected if len(collected[key]) < repetitions}
    return dict(
        complete=not missing,
        missing=[dict(zip(keys, key), needed=count) for key, count in sorted(missing.items())],
        observations=[
            dict(row, rate=row["completed_units"] / row["elapsed_s"])
            for key in sorted(expected)
            for row in collected[key]
        ],
    )


def prediction_error(predictions, *, max_relative_error):
    """Gate a declared holdout error budget without retuning on performance cases."""
    if not predictions or not 0 < max_relative_error < 1:
        raise ValueError("Prediction acceptance needs observations and an explicit error budget.")
    errors = []
    for row in predictions:
        measured, predicted = row["measured"], row["predicted"]
        if not all(math.isfinite(value) and value > 0 for value in (measured, predicted)):
            raise ValueError("Holdout predictions and measurements must be positive and finite.")
        errors.append(abs(predicted - measured) / measured)
    return dict(
        complete=max(errors) <= max_relative_error,
        maximum_relative_error=max(errors),
        mean_relative_error=sum(errors) / len(errors),
        threshold=max_relative_error,
    )
