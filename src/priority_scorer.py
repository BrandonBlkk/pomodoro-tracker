from __future__ import annotations

from numbers import Real
from typing import Iterable, Optional

import numpy as np

from .task import Task

WEIGHT_KEYS = ("urgency", "importance", "effort", "dependency")

# Default weights for urgency, importance, effort, and dependency.
DEFAULT_WEIGHTS = {
    "urgency": 0.35,
    "importance": 0.35,
    "effort": 0.20,
    "dependency": 0.10,
}


class PriorityScorer:
    # Calculate task priority using configurable weighted scoring.
    # Default formula: P = 0.35(U) + 0.35(I) + 0.20(E) + 0.10(D).
    # Weights must be numeric, non-negative, and add up to 1.0.

    def __init__(self, weights: Optional[dict[str, float]] = None) -> None:
        # Create a scorer with either default weights or user-provided weights.
        # Custom weights must contain urgency, importance, effort, and dependency.
        self.weight_map = dict(DEFAULT_WEIGHTS if weights is None else weights)
        self.weights = self._validate_weights(self.weight_map)

    @staticmethod
    def _validate_weights(weight_map: dict[str, float]) -> np.ndarray:
        # Validate and return weights in vector order [U, I, E, D].
        # Check the labels first so mistakes like "important" are reported clearly.
        missing = set(WEIGHT_KEYS) - set(weight_map)
        unknown = set(weight_map) - set(WEIGHT_KEYS)
        if missing:
            raise ValueError(f"Missing weight(s): {', '.join(sorted(missing))}.")
        if unknown:
            raise ValueError(f"Unknown weight(s): {', '.join(sorted(unknown))}.")

        values: list[float] = []
        for key in WEIGHT_KEYS:
            value = weight_map[key]
            # Validate that weights are numeric, non-negative, and add up to 1.0.
            if isinstance(value, bool) or not isinstance(value, Real):
                raise TypeError(f"Weight '{key}' must be numeric.")
            if value < 0:
                raise ValueError(f"Weight '{key}' must be non-negative.")
            values.append(float(value))

        # Numpy stores the weights in the same order as the task vector [U, I, E, D].
        weights = np.array(values, dtype=float)
        total = float(np.sum(weights))
        if not np.isclose(total, 1.0):
            raise ValueError(f"Weights must sum to 1.0, got {total:.4f}.")
        return weights

    @staticmethod
    def _validate_task(task: Task) -> None:
        # Validate that the object is a Task before scoring it.
        # This keeps scoring errors friendly if a caller passes the wrong object.
        if not isinstance(task, Task):
            raise TypeError("Expected a Task instance.")

    @staticmethod
    def _dependency_depths(tasks: Iterable[Task]) -> dict[str, int]:
        # Count how many known tasks depend on each task.
        # A task that unlocks more later work should receive a small priority boost.
        task_list = list(tasks)
        depths = {task.name: 0 for task in task_list}
        for task in task_list:
            for dependency in task.dependencies:
                if dependency in depths:
                    depths[dependency] += 1
        return depths

    def calculate_priority(self, task: Task) -> float:
        # Calculate the priority score for one task.
        self._validate_task(task)

        return float(np.dot(self.weights, task.to_vector()))

    def calculate_priorities(self, tasks: Iterable[Task]) -> list[Task]:
        # Score many tasks and attach priority_score to each task.
        # Batch scoring also calculates dependency depth for all tasks.
        # Convert once so the same task list is used for depth counting and scoring.
        task_list = list(tasks)
        depths = self._dependency_depths(task_list)
        for task in task_list:
            self._validate_task(task)
            task.dependency_depth = depths[task.name]
            task.priority_score = self.calculate_priority(task)
        return task_list

    def get_ranked_tasks(self, tasks: Iterable[Task]) -> list[Task]:
        # Return tasks sorted by descending priority score.
        # Highest score first makes the terminal output and reports easy to scan.
        scored = self.calculate_priorities(tasks)
        return sorted(scored, key=lambda task: task.priority_score, reverse=True)
