"""Constrained schedule optimization for Pomodoro tasks.

The optimizer approximates the binary constrained optimization problem:

    Maximize: sum(P_i * x_i)

subject to:

    sum(E_i * x_i) <= H
    x_i in {0, 1}
    x_i <= x_j for dependency j of task i

where effort ``E`` is measured in Pomodoros and public capacity ``H`` is passed
as hours. By default, one hour equals two Pomodoros.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta
from math import exp, sqrt
from numbers import Real
from typing import Iterable, Optional

from .dependency_resolver import resolve_dependencies
from .priority_scorer import PriorityScorer
from .task import Task

class ScheduleOptimizer:
    """Greedy dependency-safe optimizer with swap-based improvement."""

    def __init__(
        self,
        scorer: PriorityScorer,
        pomodoros_per_hour: int = 2,
        workday_start_hour: int = 8,
        workday_end_hour: int = 22,
    ) -> None:
        """Create an optimizer.

        Args:
            scorer: Priority scorer used before optimization.
            pomodoros_per_hour: Capacity conversion factor. The coursework demo
                uses two Pomodoros per hour.
            workday_start_hour: Start hour used when assigning default times.
            workday_end_hour: End hour used when assigning default times.
        """
        if not isinstance(scorer, PriorityScorer):
            raise TypeError("scorer must be a PriorityScorer instance.")
        if pomodoros_per_hour <= 0:
            raise ValueError("pomodoros_per_hour must be positive.")
        if not 0 <= workday_start_hour < workday_end_hour <= 24:
            raise ValueError("workday hours must satisfy 0 <= start < end <= 24.")

        self.scorer = scorer
        self.pomodoros_per_hour = pomodoros_per_hour
        self.workday_start_hour = workday_start_hour
        self.workday_end_hour = workday_end_hour
        self.last_metrics: dict[str, object] = {}
        self._unlock_value: dict[str, float] = {}

    def _capacity_to_pomodoros(self, available_hours: Real) -> int:
        """Convert available hours to whole Pomodoro capacity."""
        if isinstance(available_hours, bool) or not isinstance(available_hours, Real):
            raise TypeError("available_hours must be a non-negative number.")
        if available_hours < 0:
            raise ValueError("available_hours cannot be negative.")
        return int(float(available_hours) * self.pomodoros_per_hour)

    @staticmethod
    def _as_task_list(tasks: Iterable[Task]) -> list[Task]:
        """Validate and return tasks as a list."""
        if tasks is None:
            raise TypeError("tasks cannot be None.")
        task_list = list(tasks)
        for task in task_list:
            if not isinstance(task, Task):
                raise TypeError("All schedule inputs must be Task instances.")
        return task_list

    @staticmethod
    def _deadline_key(task: Task) -> int:
        """Return an ordering key where nearer deadlines rank higher."""
        days = task.get_deadline_days()
        return -9999 if days is None else -days

    def _candidate_key(self, task: Task) -> tuple[float, float, int, float, int]:
        """Priority ordering for available greedy candidates."""
        strategic_value = task.priority_score + (0.50 * self._unlock_value.get(task.name, 0.0))
        density = task.priority_score / max(task.estimated_pomodoros, 1)
        return (
            strategic_value,
            task.priority_score,
            task.dependency_depth,
            density,
            self._deadline_key(task),
        )

    @staticmethod
    def _compute_unlock_values(tasks: list[Task]) -> dict[str, float]:
        """Estimate downstream priority unlocked by scheduling each task."""
        values = {task.name: 0.0 for task in tasks}
        for task in tasks:
            for dependency in task.dependencies:
                if dependency in values:
                    values[dependency] += task.priority_score
        return values

    @staticmethod
    def _dependencies_met(task: Task, selected_names: set[str], completed_names: set[str]) -> bool:
        """Check whether all dependencies are selected or already completed."""
        return all(
            dependency in selected_names or dependency in completed_names
            for dependency in task.dependencies
        )

    def optimize_schedule(
        self,
        tasks: Iterable[Task],
        available_hours: Real,
        time_slots: Optional[list[tuple[str, str]]] = None,
    ) -> list[Task]:
        """Generate a near-optimal schedule under time and dependency constraints.

        Args:
            tasks: Candidate tasks.
            available_hours: Available working time in hours. This is converted
                to Pomodoros using ``pomodoros_per_hour``.
            time_slots: Optional explicit ``("HH:MM", "HH:MM")`` slots.

        Returns:
            Tasks selected for the schedule in dependency-valid order.

        Raises:
            DependencyError: If dependencies are missing.
            DependencyCycleError: If a circular dependency exists.
        """
        task_list = self._as_task_list(tasks)
        capacity = self._capacity_to_pomodoros(available_hours)

        for task in task_list:
            task.start_time = None

        if not task_list or capacity == 0:
            self.last_metrics = self._build_metrics([], task_list, capacity)
            return []

        self.scorer.calculate_priorities(task_list)
        self._unlock_value = self._compute_unlock_values(task_list)
        ordered_tasks = resolve_dependencies(task_list)

        completed_names = {task.name for task in ordered_tasks if task.is_complete()}
        remaining = [
            task
            for task in ordered_tasks
            if not task.is_complete() and task.status != "abandoned"
        ]

        scheduled: list[Task] = []
        selected_names: set[str] = set()
        total_effort = 0

        while remaining:
            available = [
                task
                for task in remaining
                if self._dependencies_met(task, selected_names, completed_names)
            ]
            if not available:
                break

            available.sort(key=self._candidate_key, reverse=True)
            chosen: Optional[Task] = None
            oversized: list[Task] = []

            for candidate in available:
                if total_effort + candidate.estimated_pomodoros <= capacity:
                    chosen = candidate
                    break
                oversized.append(candidate)

            if chosen is None:
                for task in oversized:
                    if task in remaining:
                        remaining.remove(task)
                if not oversized:
                    break
                continue

            scheduled.append(chosen)
            selected_names.add(chosen.name)
            total_effort += chosen.estimated_pomodoros
            remaining.remove(chosen)

        scheduled = self._improve_by_swaps(scheduled, task_list, capacity, completed_names)
        scheduled = self._fill_remaining_capacity(scheduled, task_list, capacity, completed_names)

        if time_slots:
            self._assign_time_slots(scheduled, time_slots)
        else:
            self._assign_default_start_times(scheduled)

        self.last_metrics = self._build_metrics(scheduled, task_list, capacity)
        return scheduled

    def _fill_remaining_capacity(
        self,
        scheduled: list[Task],
        all_tasks: list[Task],
        capacity: int,
        completed_names: set[str],
    ) -> list[Task]:
        """Pack dependency-valid tasks into capacity left after swap improvement."""
        scheduled = list(scheduled)
        selected_names = {task.name for task in scheduled}
        total_effort = sum(task.estimated_pomodoros for task in scheduled)

        while total_effort < capacity:
            candidates = [
                task
                for task in all_tasks
                if task.name not in selected_names
                and not task.is_complete()
                and task.status != "abandoned"
                and self._dependencies_met(task, selected_names, completed_names)
                and total_effort + task.estimated_pomodoros <= capacity
            ]
            if not candidates:
                break

            candidates.sort(key=self._candidate_key, reverse=True)
            chosen = candidates[0]
            scheduled.append(chosen)
            selected_names.add(chosen.name)
            total_effort += chosen.estimated_pomodoros

        return scheduled

    def _improve_by_swaps(
        self,
        scheduled: list[Task],
        all_tasks: list[Task],
        capacity: int,
        completed_names: set[str],
    ) -> list[Task]:
        """Try one-for-one swaps that increase priority without breaking constraints."""
        scheduled = list(scheduled)
        scheduled_names = {task.name for task in scheduled}
        unscheduled = [
            task
            for task in all_tasks
            if task.name not in scheduled_names
            and not task.is_complete()
            and task.status != "abandoned"
        ]
        unscheduled.sort(key=self._candidate_key, reverse=True)

        improved = True
        while improved:
            improved = False
            for candidate in unscheduled[:]:
                victims = sorted(scheduled, key=lambda task: task.priority_score)
                for victim in victims:
                    if candidate.priority_score <= victim.priority_score:
                        continue
                    trial = [candidate if task.name == victim.name else task for task in scheduled]
                    if self._is_valid_schedule(trial, capacity, completed_names):
                        scheduled = trial
                        unscheduled.remove(candidate)
                        unscheduled.append(victim)
                        improved = True
                        break
                if improved:
                    break

        return scheduled

    @staticmethod
    def _is_valid_schedule(
        scheduled: list[Task], capacity: int, completed_names: set[str]
    ) -> bool:
        """Validate capacity and dependency order for a candidate schedule."""
        if sum(task.estimated_pomodoros for task in scheduled) > capacity:
            return False

        seen = set(completed_names)
        seen_in_schedule: set[str] = set()
        for task in scheduled:
            if task.name in seen_in_schedule:
                return False
            if not all(dependency in seen for dependency in task.dependencies):
                return False
            seen.add(task.name)
            seen_in_schedule.add(task.name)
        return True

    def _assign_time_slots(self, scheduled: list[Task], time_slots: list[tuple[str, str]]) -> None:
        """Assign explicit start times to scheduled tasks."""
        if not time_slots:
            return
        today = datetime.now().astimezone().date()
        slot_index = 0
        for task in scheduled:
            if slot_index >= len(time_slots):
                break
            start, _ = time_slots[slot_index]
            try:
                parsed = datetime.strptime(start, "%H:%M").time()
            except ValueError as exc:
                raise ValueError(f"Invalid time slot '{start}'. Expected HH:MM.") from exc
            task.start_time = datetime.combine(today, parsed).astimezone()
            slot_index += task.estimated_pomodoros

    def _assign_default_start_times(self, scheduled: list[Task]) -> None:
        """Assign sequential Pomodoro start times across one or more days."""
        if not scheduled:
            return

        local_now = datetime.now().astimezone()
        current = local_now.replace(
            hour=self.workday_start_hour, minute=0, second=0, microsecond=0
        )
        end_hour = self.workday_end_hour

        for task in scheduled:
            duration = timedelta(minutes=30 * task.estimated_pomodoros)
            day_end = current.replace(hour=end_hour, minute=0, second=0, microsecond=0)
            if current + duration > day_end:
                current = (current + timedelta(days=1)).replace(
                    hour=self.workday_start_hour, minute=0, second=0, microsecond=0
                )
            task.start_time = current
            current += duration

    def _build_metrics(
        self, scheduled: list[Task], all_tasks: list[Task], capacity: int
    ) -> dict[str, object]:
        """Build summary metrics for reports and what-if analysis."""
        scheduled_names = {task.name for task in scheduled}
        scheduled_effort = sum(task.estimated_pomodoros for task in scheduled)
        total_priority = sum(task.priority_score for task in scheduled)
        possible_priority = sum(
            task.priority_score
            for task in all_tasks
            if not task.is_complete() and task.status != "abandoned"
        )

        return {
            "capacity_pomodoros": capacity,
            "scheduled_pomodoros": scheduled_effort,
            "capacity_used_percent": (
                scheduled_effort / capacity * 100 if capacity else 0.0
            ),
            "scheduled_tasks": len(scheduled),
            "unscheduled_tasks": [
                task.name
                for task in all_tasks
                if task.name not in scheduled_names
                and not task.is_complete()
                and task.status != "abandoned"
            ],
            "total_priority": total_priority,
            "priority_capture_percent": (
                total_priority / possible_priority * 100 if possible_priority else 100.0
            ),
        }

    def predict_completion_probability(
        self, scheduled: Iterable[Task], available_hours: Real, confidence: float = 0.95
    ) -> dict[str, object]:
        """Estimate goal achievement probability with a transparent logistic model.

        This is a lightweight from-scratch logistic regression-style predictor
        for coursework demonstration. It uses schedule pressure, average priority,
        and dependency load as explanatory variables, then returns a Wald-style
        confidence interval around the predicted probability.
        """
        task_list = self._as_task_list(scheduled)
        if not task_list:
            return {"probability": 1.0, "confidence_interval": (1.0, 1.0)}

        capacity = self._capacity_to_pomodoros(available_hours)
        effort = sum(task.estimated_pomodoros for task in task_list)
        avg_priority = sum(task.priority_score for task in task_list) / len(task_list)
        dependency_load = sum(len(task.dependencies) for task in task_list) / len(task_list)
        capacity_ratio = capacity / max(effort, 1)

        z = -1.25 + (0.42 * avg_priority) + (1.10 * capacity_ratio) - (0.20 * dependency_load)
        probability = 1.0 / (1.0 + exp(-z))

        z_value = 1.96 if confidence == 0.95 else 1.96
        standard_error = sqrt(probability * (1.0 - probability) / len(task_list))
        margin = z_value * standard_error
        interval = (max(0.0, probability - margin), min(1.0, probability + margin))

        return {
            "probability": probability,
            "confidence_interval": interval,
            "model": "logistic",
            "features": {
                "average_priority": avg_priority,
                "capacity_ratio": capacity_ratio,
                "dependency_load": dependency_load,
            },
        }

    def what_if_analysis(
        self, tasks: Iterable[Task], new_task: Task, available_hours: Real
    ) -> tuple[list[Task], list[Task], dict[str, object]]:
        """Compare the original schedule with a schedule containing ``new_task``."""
        if not isinstance(new_task, Task):
            raise TypeError("new_task must be a Task instance.")

        source_tasks = self._as_task_list(tasks)
        original_tasks = [
            replace(task, dependencies=list(task.dependencies)) for task in source_tasks
        ]
        updated_tasks = [
            replace(task, dependencies=list(task.dependencies)) for task in source_tasks
        ]
        new_task_copy = replace(new_task, dependencies=list(new_task.dependencies))

        original = self.optimize_schedule(original_tasks, available_hours)
        original_metrics = dict(self.last_metrics)

        updated = self.optimize_schedule(updated_tasks + [new_task_copy], available_hours)
        updated_metrics = dict(self.last_metrics)

        original_names = {task.name for task in original}
        updated_names = {task.name for task in updated}

        metrics = {
            "tasks_added": sorted(updated_names - original_names),
            "tasks_removed": sorted(original_names - updated_names),
            "original_count": len(original),
            "updated_count": len(updated),
            "original_effort": sum(task.estimated_pomodoros for task in original),
            "updated_effort": sum(task.estimated_pomodoros for task in updated),
            "original_priority": original_metrics.get("total_priority", 0.0),
            "updated_priority": updated_metrics.get("total_priority", 0.0),
            "original_capacity_used_percent": original_metrics.get(
                "capacity_used_percent", 0.0
            ),
            "updated_capacity_used_percent": updated_metrics.get(
                "capacity_used_percent", 0.0
            ),
            "new_task_scheduled": new_task.name in updated_names,
        }

        return original, updated, metrics
