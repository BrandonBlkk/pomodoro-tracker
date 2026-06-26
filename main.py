from __future__ import annotations

import argparse
import sys
from datetime import datetime, timedelta
from pathlib import Path

sys.dont_write_bytecode = True

from src.dependency_resolver import DependencyError, get_dependency_chain, resolve_dependencies
from src.priority_scorer import PriorityScorer
from src.schedule_optimizer import ScheduleOptimizer
from src.task import Task
from src.utils import export_to_json, load_tasks_from_csv, save_schedule_report
from src.visualizer import TaskVisualizer

DEFAULT_TASKS_CSV = Path("data") / "sample_tasks.csv"
DEFAULT_AVAILABLE_HOURS = 7.0

def _configure_stdout() -> None:
    """Prefer UTF-8 console output for emoji-capable terminals."""
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass

def _parse_available_hours(value: str) -> float:
    """Parse CLI hours as a non-negative number."""
    try:
        hours = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("hours must be a number.") from exc
    if hours < 0:
        raise argparse.ArgumentTypeError("hours cannot be negative.")
    return hours

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line options for the scheduler."""
    parser = argparse.ArgumentParser(
        description="Prioritize and schedule Pomodoro tasks from a CSV file."
    )
    parser.add_argument(
        "csv_path",
        nargs="?",
        type=Path,
        default=DEFAULT_TASKS_CSV,
        help=f"Path to a tasks CSV file. Defaults to {DEFAULT_TASKS_CSV}.",
    )
    parser.add_argument(
        "--hours",
        type=_parse_available_hours,
        default=DEFAULT_AVAILABLE_HOURS,
        help=(
            "Available working hours for the schedule. "
            f"Defaults to {DEFAULT_AVAILABLE_HOURS:g}."
        ),
    )
    return parser.parse_args(argv)

def load_tasks(csv_path: Path) -> list[Task]:
    """Load tasks from CSV and reject empty task files."""
    tasks = load_tasks_from_csv(csv_path)
    if not tasks:
        raise ValueError(f"CSV file contains no tasks: {csv_path}")
    return tasks

def get_representative_dependency_chain(tasks: list[Task]) -> list[Task]:
    """Return the longest available dependency chain for reporting."""
    chains = [get_dependency_chain(task, tasks) for task in tasks if task.dependencies]
    if not chains:
        return []
    return max(chains, key=len)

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

def main(argv: list[str] | None = None) -> None:
    """Run the full scoring, scheduling, what-if, visualization, and report demo."""
    _configure_stdout()
    args = parse_args(argv)

    print("=" * 72)
    print("TASK PRIORITIZATION & SCHEDULING OPTIMIZER")
    print("=" * 72)

    print("\nSTEP 1: Load tasks from CSV")
    try:
        tasks = load_tasks(args.csv_path)
    except (FileNotFoundError, OSError, TypeError, ValueError) as exc:
        print(f"Error loading tasks: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
    print(
        f"Loaded {len(tasks)} tasks from {args.csv_path} "
        f"across {len({task.category for task in tasks})} categories."
    )

    print("\nSTEP 2: Validate dependencies")
    try:
        ordered = resolve_dependencies(tasks)
        dependency_chain = get_representative_dependency_chain(tasks)
    except DependencyError as exc:
        print(f"Error validating dependencies: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
    print(f"Topological order valid for {len(ordered)} tasks.")
    if dependency_chain:
        print(
            f"Dependency chain for {dependency_chain[-1].name}: "
            + " -> ".join(task.name for task in dependency_chain)
        )
    else:
        print("No task dependencies found in this data set.")

    print("\nSTEP 3: Calculate weighted priorities")
    scorer = PriorityScorer()
    ranked = scorer.get_ranked_tasks(tasks)
    print_rankings(ranked)

    print("\nSTEP 4: Optimize constrained schedule")
    available_hours = args.hours
    optimizer = ScheduleOptimizer(scorer)
    scheduled = optimizer.optimize_schedule(tasks, available_hours=available_hours)
    metrics = optimizer.last_metrics
    print(f"Available time: {available_hours:g} hours ({metrics['capacity_pomodoros']} Pomodoros)")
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
