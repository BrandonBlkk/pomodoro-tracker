from __future__ import annotations

import sys
from datetime import datetime, timedelta
from pathlib import Path

sys.dont_write_bytecode = True

from src.dependency_resolver import get_dependency_chain, resolve_dependencies
from src.priority_scorer import PriorityScorer
from src.schedule_optimizer import ScheduleOptimizer
from src.task import Task
from src.utils import export_to_json, save_schedule_report
from src.visualizer import TaskVisualizer

def _configure_stdout() -> None:
    """Prefer UTF-8 console output for emoji-capable terminals."""
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass

def create_sample_tasks() -> list[Task]:
    """Create 12 sample tasks with varied urgency, effort, and dependencies."""
    now = datetime.now().astimezone()
    due = lambda days: now + timedelta(days=days)
    return [
        Task("Math Exam Prep", 9, 10, 6, deadline=due(3), category="Academic"),
        Task("Programming Assignment", 8, 9, 4, deadline=due(2), category="Academic"),
        Task("Read Research Paper", 6, 7, 3, deadline=due(6), category="Study"),
        Task("Write Literature Notes", 5, 6, 2, ["Read Research Paper"], due(7), category="Study"),
        Task("Design Database Schema", 7, 8, 3, deadline=due(4), category="Project"),
        Task("Build API Prototype", 7, 8, 5, ["Design Database Schema"], due(5), category="Project"),
        Task("Write Essay Draft", 7, 9, 5, deadline=due(8), category="Academic"),
        Task("Submit Essay", 10, 10, 1, ["Write Essay Draft"], due(9), category="Academic"),
        Task("Group Project Meeting", 5, 6, 2, deadline=due(1), category="Collaboration"),
        Task("Practice Problems", 6, 8, 4, ["Math Exam Prep"], due(3), category="Study"),
        Task("Organize Notes", 2, 3, 1, category="Organization"),
        Task("Update Portfolio", 3, 4, 3, category="Personal"),
    ]

def print_rankings(tasks: list[Task]) -> None:
    """Print the ranked priority list."""
    print("Priority rankings:")
    for index, task in enumerate(tasks, start=1):
        marker = "🏆" if index == 1 else "  "
        print(
            f"  {index:>2}. {task.name:<28} "
            f"P={task.priority_score:>5.2f} "
            f"U={task.urgency:<2} I={task.importance:<2} "
            f"E={task.estimated_pomodoros:<2} D={task.dependency_depth:<2} {marker}"
        )

def print_schedule(scheduled: list[Task]) -> None:
    """Print the optimized schedule table."""
    print("Optimized schedule:")
    for task in scheduled:
        start = task.start_time.strftime("%a %H:%M") if task.start_time else "Unassigned"
        band = "🔴" if task.priority_score >= 7 else "🟡" if task.priority_score >= 4 else "🟢"
        print(
            f"  {start:<10} {task.name:<28} "
            f"{task.estimated_pomodoros:>2} Pomodoros  "
            f"P={task.priority_score:>5.2f} {band}"
        )

def main() -> None:
    """Run the full scoring, scheduling, what-if, visualization, and report demo."""
    _configure_stdout()

    print("=" * 72)
    print("TASK PRIORITIZATION & SCHEDULING OPTIMIZER")
    print("=" * 72)

    print("\nSTEP 1: Create sample tasks")
    tasks = create_sample_tasks()
    print(f"Loaded {len(tasks)} tasks across {len({task.category for task in tasks})} categories.")

    print("\nSTEP 2: Validate dependencies")
    ordered = resolve_dependencies(tasks)
    essay_chain = get_dependency_chain(next(task for task in tasks if task.name == "Submit Essay"), tasks)
    print(f"Topological order valid for {len(ordered)} tasks.")
    print("Dependency chain for Submit Essay: " + " -> ".join(task.name for task in essay_chain))

    print("\nSTEP 3: Calculate weighted priorities")
    scorer = PriorityScorer()
    ranked = scorer.get_ranked_tasks(tasks)
    print_rankings(ranked)

    print("\nSTEP 4: Optimize constrained schedule")
    available_hours = 7
    optimizer = ScheduleOptimizer(scorer)
    scheduled = optimizer.optimize_schedule(tasks, available_hours=available_hours)
    metrics = optimizer.last_metrics
    print(f"Available time: {available_hours} hours ({metrics['capacity_pomodoros']} Pomodoros)")
    print_schedule(scheduled)

    print("\nSTEP 5: Performance and probability")
    prediction = optimizer.predict_completion_probability(scheduled, available_hours)
    low, high = prediction["confidence_interval"]
    print(f"Capacity used: {metrics['capacity_used_percent']:.1f}%")
    print(f"Priority captured: {metrics['priority_capture_percent']:.1f}%")
    print(
        "Completion probability: "
        f"{prediction['probability'] * 100:.1f}% "
        f"(95% CI: {low * 100:.1f}% - {high * 100:.1f}%)"
    )

    print("\nSTEP 6: What-if analysis")
    urgent_task = Task(
        "Urgent Supervisor Feedback",
        urgency=10,
        importance=10,
        estimated_pomodoros=3,
        deadline=datetime.now().astimezone() + timedelta(days=1),
        category="Urgent",
    )
    _, updated, comparison = optimizer.what_if_analysis(tasks, urgent_task, available_hours)
    print(f"Scenario: add '{urgent_task.name}' ({urgent_task.estimated_pomodoros} Pomodoros).")
    print(f"Tasks added: {', '.join(comparison['tasks_added']) or 'None'}")
    print(f"Tasks removed: {', '.join(comparison['tasks_removed']) or 'None'}")
    print(f"New task scheduled: {'Yes' if comparison['new_task_scheduled'] else 'No'}")
    print(f"Updated schedule size: {len(updated)} tasks")

    print("\nSTEP 7: Generate visualizations and reports")
    output_dir = Path("outputs")
    visualizer = TaskVisualizer()
    image_paths = visualizer.save_all_visualizations(scheduled, tasks, output_dir)
    save_schedule_report(scheduled, tasks, output_dir / "schedule_report.txt", metrics)
    export_to_json(scheduled, output_dir / "schedule.json")

    for label, path in image_paths.items():
        print(f"Saved {label}: {path}")
    print(f"Saved report: {output_dir / 'schedule_report.txt'}")
    print(f"Saved JSON: {output_dir / 'schedule.json'}")

    print("\n✅ SCHEDULE OPTIMIZATION COMPLETE")
    print("=" * 72)

if __name__ == "__main__":
    main()
