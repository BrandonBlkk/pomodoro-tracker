"""Task data model for the Pomodoro scheduling optimizer.

Each task is represented mathematically as a feature vector:

    t = [U, I, E, D]

where U is urgency, I is importance, E is estimated Pomodoros, and D is
dependency depth. The vector is used by :class:`src.priority_scorer.PriorityScorer`
to compute the weighted priority score ``P = w^T * t``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from numbers import Real
from typing import Iterable, Optional

import numpy as np


VALID_STATUSES = {"pending", "in_progress", "completed", "abandoned"}


@dataclass
class Task:
    """A single user task that can be scored and scheduled.

    Args:
        name: Unique human-readable task name.
        urgency: Urgency score from 0 to 10.
        importance: User-defined importance score from 1 to 10.
        estimated_pomodoros: Number of Pomodoro sessions required.
        dependencies: Names of tasks that must be scheduled first.
        deadline: Optional deadline as a :class:`datetime`.
        completed_pomodoros: Pomodoros already completed.
        status: One of ``pending``, ``in_progress``, ``completed``, or
            ``abandoned``.
        category: Free-text task category.
        priority_score: Weighted score assigned by the scorer.
        start_time: Scheduled start time assigned by the optimizer.
        dependency_depth: Number of downstream tasks depending on this task.

    The ``dependency_depth`` field is computed automatically during batch
    scoring. It defaults to zero so single-task scoring remains valid.
    """

    name: str
    urgency: int
    importance: int
    estimated_pomodoros: int
    dependencies: list[str] = field(default_factory=list)
    deadline: Optional[datetime] = None
    completed_pomodoros: int = 0
    status: str = "pending"
    category: str = "General"
    priority_score: float = 0.0
    start_time: Optional[datetime] = None
    dependency_depth: int = 0

    def __post_init__(self) -> None:
        """Validate and normalize task fields after construction."""
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Task name must be a non-empty string.")
        self.name = self.name.strip()

        self._validate_int_range("urgency", self.urgency, 0, 10)
        self._validate_int_range("importance", self.importance, 1, 10)
        self._validate_int_range(
            "estimated_pomodoros", self.estimated_pomodoros, 1, None
        )
        self._validate_int_range("completed_pomodoros", self.completed_pomodoros, 0, None)
        if self.completed_pomodoros > self.estimated_pomodoros:
            raise ValueError("completed_pomodoros cannot exceed estimated_pomodoros.")

        self.dependencies = self._normalize_dependencies(self.dependencies)
        if self.name in self.dependencies:
            raise ValueError(f"Task '{self.name}' cannot depend on itself.")

        if isinstance(self.deadline, date) and not isinstance(self.deadline, datetime):
            self.deadline = datetime.combine(self.deadline, datetime.min.time())
        if self.deadline is not None and not isinstance(self.deadline, datetime):
            raise TypeError("deadline must be a datetime, date, or None.")

        if self.status not in VALID_STATUSES:
            allowed = ", ".join(sorted(VALID_STATUSES))
            raise ValueError(f"status must be one of: {allowed}.")

        if not isinstance(self.category, str) or not self.category.strip():
            self.category = "General"
        else:
            self.category = self.category.strip()

        self._validate_int_range("dependency_depth", self.dependency_depth, 0, None)
        if not isinstance(self.priority_score, Real):
            raise TypeError("priority_score must be numeric.")

    @staticmethod
    def _validate_int_range(
        field_name: str, value: int, minimum: int, maximum: Optional[int]
    ) -> None:
        """Validate that an integer field is within an inclusive range."""
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{field_name} must be an integer.")
        if value < minimum:
            raise ValueError(f"{field_name} must be at least {minimum}.")
        if maximum is not None and value > maximum:
            raise ValueError(f"{field_name} must be at most {maximum}.")

    @staticmethod
    def _normalize_dependencies(dependencies: Iterable[str]) -> list[str]:
        """Return stripped dependency names without blanks or duplicates."""
        if dependencies is None:
            return []
        if isinstance(dependencies, str):
            dependencies = [dependencies]
        normalized: list[str] = []
        seen: set[str] = set()
        for dependency in dependencies:
            if not isinstance(dependency, str):
                raise TypeError("dependencies must contain task names as strings.")
            name = dependency.strip()
            if name and name not in seen:
                normalized.append(name)
                seen.add(name)
        return normalized

    @property
    def remaining_pomodoros(self) -> int:
        """Return the number of Pomodoros still required to finish the task."""
        return max(0, self.estimated_pomodoros - self.completed_pomodoros)

    def to_vector(self, dependency_depth: Optional[int] = None) -> np.ndarray:
        """Convert the task to ``t = [U, I, E, D]``.

        Args:
            dependency_depth: Optional override for D. Batch scoring supplies the
                number of downstream dependents. If omitted, the task's stored
                ``dependency_depth`` value is used.

        Returns:
            A NumPy vector of shape ``(4,)`` suitable for dot products.
        """
        depth = self.dependency_depth if dependency_depth is None else dependency_depth
        self._validate_int_range("dependency_depth", depth, 0, None)
        return np.array(
            [self.urgency, self.importance, self.estimated_pomodoros, depth],
            dtype=float,
        )

    def get_deadline_days(self, now: Optional[datetime] = None) -> Optional[int]:
        """Calculate whole calendar days until the deadline.

        Args:
            now: Optional current time, mainly useful for tests.

        Returns:
            Number of days until the deadline, ``0`` for overdue tasks, or
            ``None`` when the task has no deadline.
        """
        if self.deadline is None:
            return None

        if now is None:
            tz = self.deadline.tzinfo if self.deadline.tzinfo else None
            now = datetime.now(tz=tz)
        if self.deadline.tzinfo and not now.tzinfo:
            now = now.replace(tzinfo=self.deadline.tzinfo)

        return max(0, (self.deadline.date() - now.date()).days)

    def is_complete(self) -> bool:
        """Return ``True`` when the task is complete."""
        return self.status == "completed" or self.remaining_pomodoros == 0

    def is_available(self, completed_task_names: Optional[Iterable[str]] = None) -> bool:
        """Check whether the task can currently be scheduled.

        Args:
            completed_task_names: Optional names of dependencies that are already
                completed or selected earlier in the schedule.

        Returns:
            ``True`` when the task is not complete/abandoned and all known
            dependencies are satisfied. Without dependency context, only tasks
            with no dependencies are considered available.
        """
        if self.is_complete() or self.status == "abandoned":
            return False
        if completed_task_names is None:
            return not self.dependencies
        completed = {name.strip() for name in completed_task_names}
        return all(dependency in completed for dependency in self.dependencies)

    def __repr__(self) -> str:
        """Return a concise representation useful in debugging and tests."""
        return (
            f"Task(name={self.name!r}, urgency={self.urgency}, "
            f"importance={self.importance}, pomodoros={self.estimated_pomodoros})"
        )
