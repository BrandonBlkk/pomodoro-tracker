"""Weighted priority scoring for Pomodoro tasks.

The scorer implements the linear algebra model from the coursework brief:

    P = w^T * t

where ``w = [w_U, w_I, w_E, w_D]`` and
``t = [urgency, importance, estimated_pomodoros, dependency_depth]``.
"""

from __future__ import annotations

from numbers import Real
from typing import Iterable, Optional

import numpy as np

from .task import Task

WEIGHT_KEYS = ("urgency", "importance", "effort", "dependency")
DEFAULT_WEIGHTS = {
    "urgency": 0.35,
    "importance": 0.35,
    "effort": 0.20,
    "dependency": 0.10,
}


class PriorityScorer:
    """Calculate task priority using configurable weighted scoring.

    The default model is:

    ``P = 0.35U + 0.35I + 0.20E + 0.10D``

    Weights are validated from scratch and must be numeric, non-negative, and
    sum to ``1.0`` within floating-point tolerance.
    """

    def __init__(self, weights: Optional[dict[str, float]] = None) -> None:
        """Create a scorer.

        Args:
            weights: Optional mapping containing exactly ``urgency``,
                ``importance``, ``effort``, and ``dependency``.

        Raises:
            ValueError: If the weights are missing keys, contain unknown keys,
                include negative values, or do not sum to ``1.0``.
        """
        self.weight_map = dict(DEFAULT_WEIGHTS if weights is None else weights)
        self.weights = self._validate_weights(self.weight_map)

    @staticmethod
    def _validate_weights(weight_map: dict[str, float]) -> np.ndarray:
        """Validate and return weights in vector order ``[U, I, E, D]``."""
        missing = set(WEIGHT_KEYS) - set(weight_map)
        unknown = set(weight_map) - set(WEIGHT_KEYS)
        if missing:
            raise ValueError(f"Missing weight(s): {', '.join(sorted(missing))}.")
        if unknown:
            raise ValueError(f"Unknown weight(s): {', '.join(sorted(unknown))}.")

        values: list[float] = []
        for key in WEIGHT_KEYS:
            value = weight_map[key]
            if isinstance(value, bool) or not isinstance(value, Real):
                raise TypeError(f"Weight '{key}' must be numeric.")
            if value < 0:
                raise ValueError(f"Weight '{key}' must be non-negative.")
            values.append(float(value))

        weights = np.array(values, dtype=float)
        total = float(np.sum(weights))
        if not np.isclose(total, 1.0):
            raise ValueError(f"Weights must sum to 1.0, got {total:.4f}.")
        return weights

    @staticmethod
    def _validate_task(task: Task) -> None:
        """Validate that an object is a ``Task`` instance."""
        if not isinstance(task, Task):
            raise TypeError("Expected a Task instance.")

    @staticmethod
    def _dependency_depths(tasks: Iterable[Task]) -> dict[str, int]:
        """Count how many known tasks depend on each task."""
        task_list = list(tasks)
        depths = {task.name: 0 for task in task_list}
        for task in task_list:
            for dependency in task.dependencies:
                if dependency in depths:
                    depths[dependency] += 1
        return depths

    def calculate_priority(self, task: Task) -> float:
        """Compute ``P = w^T * t`` using a NumPy dot product.

        Args:
            task: Task to score. Its existing ``dependency_depth`` is used.

        Returns:
            Weighted priority score as a float.
        """
        self._validate_task(task)
        return float(np.dot(self.weights, task.to_vector()))

    def calculate_priorities(self, tasks: Iterable[Task]) -> list[Task]:
        """Score many tasks and attach ``priority_score`` to each task.

        Batch scoring computes dependency depth as the number of downstream
        tasks that depend on each task, then evaluates the weighted vector
        model for every task.
        """
        task_list = list(tasks)
        depths = self._dependency_depths(task_list)
        for task in task_list:
            self._validate_task(task)
            task.dependency_depth = depths[task.name]
            task.priority_score = self.calculate_priority(task)
        return task_list

    def get_ranked_tasks(self, tasks: Iterable[Task]) -> list[Task]:
        """Return tasks sorted by descending priority score."""
        scored = self.calculate_priorities(tasks)
        return sorted(scored, key=lambda task: task.priority_score, reverse=True)
