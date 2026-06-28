# Task data model for the Pomodoro scheduling optimizer.
# Each task becomes a vector: [urgency, importance, effort, dependency depth].
# The scorer uses that vector to calculate the weighted priority score.

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from numbers import Real
from typing import Iterable, Optional

import numpy as np


# Only these states are accepted so task progress stays consistent.
VALID_STATUSES = {"pending", "in_progress", "completed", "abandoned"}


@dataclass
class Task:
    # A single task that can be scored and placed into a schedule.
    # dependency_depth is calculated later when a full task list is scored.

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
        # Validate and clean task fields after construction.
        # The task name is the main identifier used by dependencies and reports.
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Task name must be a non-empty string.")
        self.name = self.name.strip()

        # These range checks catch bad data as soon as a Task is created.
        self._validate_int_range("urgency", self.urgency, 0, 10)
        self._validate_int_range("importance", self.importance, 1, 10)
        self._validate_int_range(
            "estimated_pomodoros", self.estimated_pomodoros, 1, None
        )
        self._validate_int_range("completed_pomodoros", self.completed_pomodoros, 0, None)
        if self.completed_pomodoros > self.estimated_pomodoros:
            raise ValueError("completed_pomodoros cannot exceed estimated_pomodoros.")

        # Dependencies are stored as clean unique task names.
        self.dependencies = self._normalize_dependencies(self.dependencies)
        if self.name in self.dependencies:
            raise ValueError(f"Task '{self.name}' cannot depend on itself.")

        # A plain date is accepted and converted to a datetime for consistent maths.
        if isinstance(self.deadline, date) and not isinstance(self.deadline, datetime):
            self.deadline = datetime.combine(self.deadline, datetime.min.time())
        if self.deadline is not None and not isinstance(self.deadline, datetime):
            raise TypeError("deadline must be a datetime, date, or None.")

        if self.status not in VALID_STATUSES:
            allowed = ", ".join(sorted(VALID_STATUSES))
            raise ValueError(f"status must be one of: {allowed}.")

        # Empty categories are grouped under General so reports never show blanks.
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
        # Validate that an integer field is inside the allowed range.
        # Booleans are rejected because True and False are technically integers in Python.
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{field_name} must be an integer.")
        if value < minimum:
            raise ValueError(f"{field_name} must be at least {minimum}.")
        if maximum is not None and value > maximum:
            raise ValueError(f"{field_name} must be at most {maximum}.")

    @staticmethod
    def _normalize_dependencies(dependencies: Iterable[str]) -> list[str]:
        # Return stripped dependency names without blanks or duplicates.
        # Accept a single string or a list, then turn both into a clean list.
        if dependencies is None:
            return []
        if isinstance(dependencies, str):
            dependencies = [dependencies]
        normalized: list[str] = []
        seen: set[str] = set()
        for dependency in dependencies:
            # Dependency names must be strings because they match Task.name values.
            if not isinstance(dependency, str):
                raise TypeError("dependencies must contain task names as strings.")
            name = dependency.strip()
            if name and name not in seen:
                normalized.append(name)
                seen.add(name)
        return normalized

    @property
    def remaining_pomodoros(self) -> int:
        # Return the number of Pomodoros still required to finish the task.
        # max() prevents completed work from ever producing a negative remainder.
        return max(0, self.estimated_pomodoros - self.completed_pomodoros)

    def to_vector(self, dependency_depth: Optional[int] = None) -> np.ndarray:
        # Convert the task to [urgency, importance, effort, dependency depth].
        # This vector is what NumPy uses in the priority formula.
        # This is the exact feature vector used by the priority formula.
        depth = self.dependency_depth if dependency_depth is None else dependency_depth
        self._validate_int_range("dependency_depth", depth, 0, None)
        return np.array(
            [self.urgency, self.importance, self.estimated_pomodoros, depth],
            dtype=float,
        )

    def get_deadline_days(self, now: Optional[datetime] = None) -> Optional[int]:
        # Calculate whole calendar days until the deadline.
        # Overdue tasks return 0, and tasks with no deadline return None.
        # No deadline means the scheduler should not apply a deadline boost.
        if self.deadline is None:
            return None

        # Match timezone awareness where possible so date calculations are fair.
        if now is None:
            tz = self.deadline.tzinfo if self.deadline.tzinfo else None
            now = datetime.now(tz=tz)
        if self.deadline.tzinfo and not now.tzinfo:
            now = now.replace(tzinfo=self.deadline.tzinfo)

        return max(0, (self.deadline.date() - now.date()).days)

    def is_complete(self) -> bool:
        # Return True when the task is complete.
        # A task is complete by status or because all Pomodoros are already done.
        return self.status == "completed" or self.remaining_pomodoros == 0

    def is_available(self, completed_task_names: Optional[Iterable[str]] = None) -> bool:
        # Check whether the task can currently be scheduled.
        # It must be active and all dependencies must already be completed.
        # Completed and abandoned tasks should not be scheduled again.
        if self.is_complete() or self.status == "abandoned":
            return False
        # Without context, only tasks with no prerequisites can be started.
        if completed_task_names is None:
            return not self.dependencies
        completed = {name.strip() for name in completed_task_names}
        return all(dependency in completed for dependency in self.dependencies)

    def __repr__(self) -> str:
        # Return a concise representation useful in debugging and tests.
        # The representation shows the fields most useful when a test fails.
        return (
            f"Task(name={self.name!r}, urgency={self.urgency}, "
            f"importance={self.importance}, pomodoros={self.estimated_pomodoros})"
        )
