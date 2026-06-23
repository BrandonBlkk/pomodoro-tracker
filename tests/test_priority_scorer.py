# Unit tests for priority scoring.

from __future__ import annotations

import unittest
from src.priority_scorer import PriorityScorer
from src.task import Task

class TestPriorityScorer(unittest.TestCase):
    """Validate weighted scoring and ranking behavior."""

    def setUp(self) -> None:
        self.scorer = PriorityScorer()

    def test_calculate_priority_default_weights(self) -> None:
        task = Task("Math Exam", urgency=9, importance=10, estimated_pomodoros=6)

        score = self.scorer.calculate_priority(task)

        self.assertAlmostEqual(score, 7.85, places=2)

    def test_batch_scoring_computes_dependency_depth(self) -> None:
        draft = Task("Draft", 7, 9, 5)
        submit = Task("Submit", 10, 10, 1, dependencies=["Draft"])

        self.scorer.calculate_priorities([draft, submit])

        self.assertEqual(draft.dependency_depth, 1)
        self.assertEqual(submit.dependency_depth, 0)
        self.assertAlmostEqual(draft.priority_score, 6.70, places=2)

    def test_custom_weights(self) -> None:
        scorer = PriorityScorer(
            {"urgency": 0.50, "importance": 0.30, "effort": 0.15, "dependency": 0.05}
        )
        task = Task("Math Exam", 9, 10, 6)

        self.assertAlmostEqual(scorer.calculate_priority(task), 8.40, places=2)

    def test_weight_validation(self) -> None:
        with self.assertRaises(ValueError):
            PriorityScorer({"urgency": 0.5, "importance": 0.5})
        with self.assertRaises(ValueError):
            PriorityScorer(
                {"urgency": 0.5, "importance": 0.5, "effort": 0.5, "dependency": -0.5}
            )
        with self.assertRaises(ValueError):
            PriorityScorer(
                {"urgency": 0.5, "importance": 0.5, "effort": 0.5, "dependency": 0.5}
            )

    def test_get_ranked_tasks(self) -> None:
        low = Task("Low", 1, 2, 1)
        high = Task("High", 10, 10, 4)
        medium = Task("Medium", 5, 5, 2)

        ranked = self.scorer.get_ranked_tasks([low, high, medium])

        self.assertEqual([task.name for task in ranked], ["High", "Medium", "Low"])


if __name__ == "__main__":
    unittest.main()
