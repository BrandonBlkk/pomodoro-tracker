# Unit tests for dependency-safe schedule optimization.

from __future__ import annotations

import unittest
from src.dependency_resolver import DependencyCycleError
from src.priority_scorer import PriorityScorer
from src.schedule_optimizer import ScheduleOptimizer
from src.task import Task

class TestScheduleOptimizer(unittest.TestCase):
    """Validate scheduling constraints, overload behavior, and what-if analysis."""

    def setUp(self) -> None:
        self.scorer = PriorityScorer()
        self.optimizer = ScheduleOptimizer(self.scorer)
        self.tasks = [
            Task("Math Exam", 9, 10, 6),
            Task("Programming", 8, 8, 4),
            Task("Read Chapter", 6, 4, 2),
            Task("Organize Notes", 2, 2, 1),
        ]

    def test_schedule_generation_uses_hour_capacity_as_pomodoros(self) -> None:
        scheduled = self.optimizer.optimize_schedule(self.tasks, available_hours=5)
        total_effort = sum(task.estimated_pomodoros for task in scheduled)

        self.assertLessEqual(total_effort, 10)
        self.assertEqual(self.optimizer.last_metrics["capacity_pomodoros"], 10)
        self.assertTrue(all(task.start_time is not None for task in scheduled))

    def test_dependency_handling_preserves_order(self) -> None:
        draft = Task("Write Essay", 8, 8, 4)
        submit = Task("Submit Essay", 10, 10, 1, dependencies=["Write Essay"])

        scheduled = self.optimizer.optimize_schedule([submit, draft], available_hours=3)

        self.assertEqual([task.name for task in scheduled], ["Write Essay", "Submit Essay"])

    def test_cycle_detection_is_reported(self) -> None:
        task_a = Task("A", 5, 5, 1, dependencies=["B"])
        task_b = Task("B", 5, 5, 1, dependencies=["A"])

        with self.assertRaises(DependencyCycleError):
            self.optimizer.optimize_schedule([task_a, task_b], available_hours=2)

    def test_empty_and_zero_capacity(self) -> None:
        self.assertEqual(self.optimizer.optimize_schedule([], available_hours=5), [])
        self.assertEqual(self.optimizer.optimize_schedule(self.tasks, available_hours=0), [])

    def test_overload_schedules_what_fits(self) -> None:
        tasks = [Task(f"Task {index}", 5, 5, 3) for index in range(10)]
        scheduled = self.optimizer.optimize_schedule(tasks, available_hours=2)

        self.assertLessEqual(sum(task.estimated_pomodoros for task in scheduled), 4)
        self.assertGreater(len(self.optimizer.last_metrics["unscheduled_tasks"]), 0)

    def test_what_if_analysis(self) -> None:
        urgent = Task("Urgent Report", 10, 10, 3)

        _, updated, metrics = self.optimizer.what_if_analysis(
            self.tasks, urgent, available_hours=5
        )

        self.assertTrue(metrics["new_task_scheduled"])
        self.assertIn("Urgent Report", {task.name for task in updated})
        self.assertIn("tasks_added", metrics)
        self.assertIn("tasks_removed", metrics)

    def test_completion_probability_bounds(self) -> None:
        scheduled = self.optimizer.optimize_schedule(self.tasks, available_hours=5)
        prediction = self.optimizer.predict_completion_probability(scheduled, available_hours=5)
        low, high = prediction["confidence_interval"]

        self.assertGreaterEqual(prediction["probability"], 0.0)
        self.assertLessEqual(prediction["probability"], 1.0)
        self.assertLessEqual(low, high)


if __name__ == "__main__":
    unittest.main()
