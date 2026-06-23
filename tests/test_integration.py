# End-to-end tests for the Pomodoro scheduling workflow.

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.dependency_resolver import get_dependency_chain, has_cycle, resolve_dependencies
from src.priority_scorer import PriorityScorer
from src.schedule_optimizer import ScheduleOptimizer
from src.task import Task
from src.utils import export_to_json, load_tasks_from_csv, save_schedule_report, save_tasks_to_csv
from src.visualizer import TaskVisualizer


class TestIntegrationWorkflow(unittest.TestCase):
    """Validate the complete data-scoring-scheduling-output workflow."""

    def test_end_to_end_workflow(self) -> None:
        tasks = [
            Task("Research", 6, 8, 2),
            Task("Draft", 8, 9, 4, dependencies=["Research"]),
            Task("Submit", 10, 10, 1, dependencies=["Draft"]),
            Task("Admin", 2, 3, 1),
        ]
        scorer = PriorityScorer()
        optimizer = ScheduleOptimizer(scorer)

        ordered = resolve_dependencies(tasks)
        scheduled = optimizer.optimize_schedule(ordered, available_hours=4)

        self.assertFalse(has_cycle(tasks))
        self.assertEqual(
            [task.name for task in get_dependency_chain(tasks[2], tasks)],
            ["Research", "Draft", "Submit"],
        )
        self.assertIn("Submit", {task.name for task in scheduled})

        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir)
            csv_path = output_dir / "tasks.csv"
            report_path = output_dir / "report.txt"
            json_path = output_dir / "schedule.json"

            save_tasks_to_csv(tasks, csv_path)
            loaded = load_tasks_from_csv(csv_path)
            self.assertEqual(len(loaded), len(tasks))

            save_schedule_report(scheduled, tasks, report_path, optimizer.last_metrics)
            export_to_json(scheduled, json_path)
            visual_paths = TaskVisualizer().save_all_visualizations(
                scheduled, tasks, output_dir
            )

            self.assertTrue(report_path.exists())
            self.assertTrue(json_path.exists())
            self.assertTrue(all(path.exists() for path in visual_paths.values()))
            self.assertGreater(report_path.stat().st_size, 0)
            self.assertGreater(json_path.stat().st_size, 0)
            self.assertIsInstance(json.loads(json_path.read_text(encoding="utf-8")), list)

    def test_csv_missing_optional_fields(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "minimal.csv"
            path.write_text("name\nInbox Task\n", encoding="utf-8")

            tasks = load_tasks_from_csv(path)

            self.assertEqual(len(tasks), 1)
            self.assertEqual(tasks[0].urgency, 0)
            self.assertEqual(tasks[0].importance, 5)
            self.assertEqual(tasks[0].estimated_pomodoros, 1)


if __name__ == "__main__":
    unittest.main()
