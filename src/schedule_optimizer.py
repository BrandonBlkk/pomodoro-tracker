# Constrained schedule optimization for Pomodoro tasks.
# The goal is to choose the best tasks while staying inside the time limit.
# Maths idea:
# Maximize sum(P_i * x_i)
# Keep sum(E_i * x_i) <= H
# A task can only be selected after its dependencies are selected.
# Effort is measured in Pomodoros, and user capacity is entered as hours.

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
    # Greedy dependency-safe optimizer with swap-based improvement.

    def __init__(
        self,
        scorer: PriorityScorer,
        pomodoros_per_hour: int = 2,
        workday_start_hour: int = 8,
        workday_end_hour: int = 22,
    ) -> None:
        # Create an optimizer with the scorer and workday settings.
        # The coursework demo treats one hour as two Pomodoros.
        # The optimizer depends on the scorer so every scheduling decision has a score.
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
        # last_metrics is saved after each run so reports can reuse the same numbers.
        self.last_metrics: dict[str, object] = {}
        self._unlock_value: dict[str, float] = {}

    def _capacity_to_pomodoros(self, available_hours: Real) -> int:
        # Convert available hours to whole Pomodoro capacity.
        # Hours are user-friendly input; Pomodoros are the unit used by the algorithm.
        if isinstance(available_hours, bool) or not isinstance(available_hours, Real):
            raise TypeError("available_hours must be a non-negative number.")
        if available_hours < 0:
            raise ValueError("available_hours cannot be negative.")
        return int(float(available_hours) * self.pomodoros_per_hour)

    @staticmethod
    def _as_task_list(tasks: Iterable[Task]) -> list[Task]:
        # Validate and return tasks as a list.
        # Accepting any iterable is flexible, but the optimizer needs real Task objects.
        if tasks is None:
            raise TypeError("tasks cannot be None.")
        task_list = list(tasks)
        for task in task_list:
            if not isinstance(task, Task):
                raise TypeError("All schedule inputs must be Task instances.")
        return task_list

    @staticmethod
    def _deadline_key(task: Task) -> int:
        # Return an ordering key where nearer deadlines rank higher.
        # Missing deadlines get a very low urgency boost compared with dated work.
        days = task.get_deadline_days()
        return -9999 if days is None else -days

    def _candidate_key(self, task: Task) -> tuple[float, float, int, float, int]:
        # Priority ordering for available greedy candidates.
        # strategic_value rewards work that unlocks valuable dependent tasks.
        strategic_value = task.priority_score + (0.50 * self._unlock_value.get(task.name, 0.0))
        # density helps choose high-value tasks that use fewer Pomodoros.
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
        # Estimate downstream priority unlocked by scheduling each task.
        # If task B depends on task A, task A gains some of task B's value.
        values = {task.name: 0.0 for task in tasks}
        for task in tasks:
            for dependency in task.dependencies:
                if dependency in values:
                    values[dependency] += task.priority_score
        return values

    @staticmethod
    def _dependencies_met(task: Task, selected_names: set[str], completed_names: set[str]) -> bool:
        # Check whether all dependencies are selected or already completed.
        # A task can only be scheduled after its prerequisites are done or selected.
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
        # Generate a near-optimal schedule under time and dependency constraints.
        # The result is returned in an order that respects task dependencies.
        # Validate inputs first so later scheduling logic can stay simpler.
        task_list = self._as_task_list(tasks)
        capacity = self._capacity_to_pomodoros(available_hours)

        # Clear old start times so repeated optimizer runs do not show stale data.
        for task in task_list:
            task.start_time = None

        # Empty data and zero hours are valid edge cases, not crashes.
        if not task_list or capacity == 0:
            self.last_metrics = self._build_metrics([], task_list, capacity)
            return []

        # Score before sorting, then topologically order tasks to respect dependencies.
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

        # Greedy pass: repeatedly choose the best currently available task that fits.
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

            # Skip tasks that are too large for the remaining capacity.
            for candidate in available:
                if total_effort + candidate.estimated_pomodoros <= capacity:
                    chosen = candidate
                    break
                oversized.append(candidate)

            if chosen is None:
                # If nothing fits, remove oversized options and keep looking.
                for task in oversized:
                    if task in remaining:
                        remaining.remove(task)
                if not oversized:
                    break
                continue

            # Record the chosen task and unlock any tasks that depend on it.
            scheduled.append(chosen)
            selected_names.add(chosen.name)
            total_effort += chosen.estimated_pomodoros
            remaining.remove(chosen)

        # The first pass is improved by swaps, then any spare space is filled.
        scheduled = self._improve_by_swaps(scheduled, task_list, capacity, completed_names)
        scheduled = self._fill_remaining_capacity(scheduled, task_list, capacity, completed_names)

        if time_slots:
            self._assign_time_slots(scheduled, time_slots)
        else:
            self._assign_default_start_times(scheduled)

        # Metrics are saved for console output, reports, and what-if comparisons.
        self.last_metrics = self._build_metrics(scheduled, task_list, capacity)
        return scheduled

    def _fill_remaining_capacity(
        self,
        scheduled: list[Task],
        all_tasks: list[Task],
        capacity: int,
        completed_names: set[str],
    ) -> list[Task]:
        # Pack dependency-valid tasks into capacity left after swap improvement.
        # This second pass improves capacity use without breaking dependency order.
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

            # Choose the best task that still fits in the unused Pomodoro capacity.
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
        # Try one-for-one swaps that increase priority without breaking constraints.
        # Swapping can replace a lower-priority task with a better unscheduled one.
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
                # Try replacing the weakest scheduled task first.
                victims = sorted(scheduled, key=lambda task: task.priority_score)
                for victim in victims:
                    if candidate.priority_score <= victim.priority_score:
                        continue
                    trial = [candidate if task.name == victim.name else task for task in scheduled]
                    # A swap only counts if it still fits time and dependencies.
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
        # Validate capacity and dependency order for a candidate schedule.
        # Capacity and dependency order are the two hard rules of the schedule.
        if sum(task.estimated_pomodoros for task in scheduled) > capacity:
            return False

        # seen grows as the schedule is read from start to finish.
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
        # Assign explicit start times to scheduled tasks.
        # Optional slots let a caller provide their own timetable.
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
        # Assign sequential Pomodoro start times across one or more days.
        # Without custom slots, tasks are placed in order across normal work hours.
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
            # If a task would run past the day end, move it to tomorrow morning.
            if current + duration > day_end:
                current = (current + timedelta(days=1)).replace(
                    hour=self.workday_start_hour, minute=0, second=0, microsecond=0
                )
            task.start_time = current
            current += duration

    def _build_metrics(
        self, scheduled: list[Task], all_tasks: list[Task], capacity: int
    ) -> dict[str, object]:
        # Build summary metrics for reports and what-if analysis.
        # Metrics turn the raw schedule into useful feedback for the user.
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
        # Estimate goal achievement probability with a simple logistic model.
        # It uses average priority, capacity pressure, and dependency load.
        task_list = self._as_task_list(scheduled)
        # No scheduled work means there is nothing left in this plan to fail.
        if not task_list:
            return {"probability": 1.0, "confidence_interval": (1.0, 1.0)}

        # The model uses simple, explainable features instead of hidden machine learning.
        capacity = self._capacity_to_pomodoros(available_hours)
        effort = sum(task.estimated_pomodoros for task in task_list)
        avg_priority = sum(task.priority_score for task in task_list) / len(task_list)
        dependency_load = sum(len(task.dependencies) for task in task_list) / len(task_list)
        capacity_ratio = capacity / max(effort, 1)

        # Logistic function converts the weighted feature score into 0..1 probability.
        z = -1.25 + (0.42 * avg_priority) + (1.10 * capacity_ratio) - (0.20 * dependency_load)
        probability = 1.0 / (1.0 + exp(-z))

        # The confidence interval is clipped so it always stays inside 0% to 100%.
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
        # Compare the original schedule with a schedule containing new_task.
        # What-if analysis answers: "what changes if this urgent task is added?"
        if not isinstance(new_task, Task):
            raise TypeError("new_task must be a Task instance.")

        # Copies prevent this comparison from changing the caller's original tasks.
        source_tasks = self._as_task_list(tasks)
        original_tasks = [
            replace(task, dependencies=list(task.dependencies)) for task in source_tasks
        ]
        updated_tasks = [
            replace(task, dependencies=list(task.dependencies)) for task in source_tasks
        ]
        new_task_copy = replace(new_task, dependencies=list(new_task.dependencies))

        # Run the same optimizer twice so the comparison is fair.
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
