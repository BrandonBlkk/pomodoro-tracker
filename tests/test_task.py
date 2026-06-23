# Unit tests for the Task data model.

from __future__ import annotations

import unittest
import numpy as np
from datetime import datetime, timedelta
from src.task import Task

class TestTask(unittest.TestCase):
    # Validate Task construction and helper methods.

    def test_to_vector_uses_dependency_depth(self) -> None:
        task = Task("Draft", urgency=7, importance=8, estimated_pomodoros=5)
        task.dependency_depth = 2

        np.testing.assert_array_equal(task.to_vector(), np.array([7.0, 8.0, 5.0, 2.0]))

    def test_deadline_days(self) -> None:
        now = datetime(2026, 6, 22, 9, 0)
        task = Task(
            "Report",
            urgency=5,
            importance=7,
            estimated_pomodoros=2,
            deadline=now + timedelta(days=3),
        )

        self.assertEqual(task.get_deadline_days(now=now), 3)

    def test_availability_with_dependencies(self) -> None:
        task = Task("Submit", 8, 9, 1, dependencies=["Draft"])

        self.assertFalse(task.is_available())
        self.assertFalse(task.is_available(completed_task_names=[]))
        self.assertTrue(task.is_available(completed_task_names=["Draft"]))

    def test_is_complete_from_status_or_progress(self) -> None:
        by_status = Task("Done", 5, 5, 1, status="completed")
        by_progress = Task("Also Done", 5, 5, 2, completed_pomodoros=2)

        self.assertTrue(by_status.is_complete())
        self.assertTrue(by_progress.is_complete())

    def test_invalid_fields_raise_helpful_errors(self) -> None:
        with self.assertRaises(ValueError):
            Task("", 5, 5, 1)
        with self.assertRaises(ValueError):
            Task("Bad urgency", 11, 5, 1)
        with self.assertRaises(ValueError):
            Task("Bad importance", 5, 0, 1)
        with self.assertRaises(ValueError):
            Task("Bad effort", 5, 5, 0)
        with self.assertRaises(ValueError):
            Task("Self dependency", 5, 5, 1, dependencies=["Self dependency"])


if __name__ == "__main__":
    unittest.main()
