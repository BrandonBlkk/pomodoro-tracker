from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.dont_write_bytecode = True

from src.dependency_resolver import DependencyError, resolve_dependencies
from src.priority_scorer import PriorityScorer
from src.schedule_optimizer import ScheduleOptimizer
from src.task import Task
from src.utils import export_to_json, load_tasks_from_csv, save_schedule_report
from src.visualizer import TaskVisualizer

# Hard-coded data are kept for testing.
DEFAULT_TASKS_CSV = Path("data") / "sample_tasks.csv"
DEFAULT_WORKDAY_START_HOUR = 8
DEFAULT_WORKDAY_END_HOUR = 22

# Ensure the available hours are valid.
def _parse_available_hours(value: str) -> float:
    try:
        hours = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("hours must be a number.") from exc
    if hours <= 0:
        raise argparse.ArgumentTypeError("hours cannot be negative or zero.")
    return hours

# Ensure the workday hours are valid.
def _parse_workday_hour(value: str) -> int:
    try:
        hour = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("hour must be a whole number.") from exc
    if not 0 <= hour <= 24:
        raise argparse.ArgumentTypeError("hour must be between 0 and 24.")
    return hour

# Ensure the start hour is before the end hour.
def _validate_workday_hours(start_hour: int, end_hour: int) -> None:
    if not start_hour < end_hour:
        raise argparse.ArgumentTypeError("start hour must be before end hour.")

# Get hours from the user through the command line.
def _prompt_available_hours() -> float:
    while True:
        try:
            return _parse_available_hours(input("Enter your available hours to schedule: "))
        except argparse.ArgumentTypeError as exc:
            print(f"Invalid input: {exc}", file=sys.stderr)

def _prompt_workday_hour(label: str, default: int) -> int:
    while True:
        text = input(f"{label} [{default}]: ").strip()
        if not text:
            return default
        try:
            return _parse_workday_hour(text)
        except argparse.ArgumentTypeError as exc:
            print(f"Invalid input: {exc}", file=sys.stderr)

# Get workday hours from the user through the command line.
def _prompt_workday_hours(start_hour: int | None, end_hour: int | None) -> tuple[int, int]:
    while True:
        start = (
            start_hour
            if start_hour is not None
            else _prompt_workday_hour("Enter workday start hour", DEFAULT_WORKDAY_START_HOUR)
        )
        end = (
            end_hour
            if end_hour is not None
            else _prompt_workday_hour("Enter workday end hour", DEFAULT_WORKDAY_END_HOUR)
        )
        try:
            _validate_workday_hours(start, end)
            return start, end
        except argparse.ArgumentTypeError as exc:
            print(f"Invalid input: {exc}", file=sys.stderr)
            start_hour = None
            end_hour = None

# Parse command-line options for the scheduler.
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    # argparse gives the user a friendly command-line help screen for free.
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
        default=None,
        help=(
            "Available working hours for the schedule. "
            "If omitted, the program asks for this value."
        ),
    )
    parser.add_argument(
        "--start-hour",
        type=_parse_workday_hour,
        default=None,
        help=(
            "Workday start hour in 24-hour time. "
            f"If omitted, the program asks for this value. Default: {DEFAULT_WORKDAY_START_HOUR}."
        ),
    )
    parser.add_argument(
        "--end-hour",
        type=_parse_workday_hour,
        default=None,
        help=(
            "Workday end hour in 24-hour time. "
            f"If omitted, the program asks for this value. Default: {DEFAULT_WORKDAY_END_HOUR}."
        ),
    )
    args = parser.parse_args(argv)
    if args.start_hour is not None and args.end_hour is not None:
        try:
            _validate_workday_hours(args.start_hour, args.end_hour)
        except argparse.ArgumentTypeError as exc:
            parser.error(str(exc))
    return args


# Load tasks from a CSV file.
def load_tasks(csv_path: Path) -> list[Task]:
    tasks = load_tasks_from_csv(csv_path)
    if not tasks:
        raise ValueError(f"CSV file contains no tasks: {csv_path}")
    return tasks

# Run the scheduler and save visualizations and reports.
def _run_scheduler(args: argparse.Namespace) -> Path:
    try:
        tasks = load_tasks(args.csv_path)
    except (FileNotFoundError, OSError, TypeError, ValueError) as exc:
        print(f"Error loading tasks: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc

    # Resolve dependencies between tasks.
    try:
        resolve_dependencies(tasks)
    except DependencyError as exc:
        print(f"Error validating dependencies: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc

    # Optimize the schedule subject to available hours.
    try:
        scorer = PriorityScorer()
    except (TypeError, ValueError) as exc:
        print(f"Error configuring priority weights: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc

    optimizer = ScheduleOptimizer(
        scorer,
        workday_start_hour=args.start_hour,
        workday_end_hour=args.end_hour,
    )
    scheduled = optimizer.optimize_schedule(tasks, available_hours=args.hours)

    # Save visualizations and reports.
    output_dir = Path("outputs")
    TaskVisualizer().save_all_visualizations(
        scheduled,
        tasks,
        output_dir,
        start_hour=args.start_hour,
        end_hour=args.end_hour,
    )
    save_schedule_report(
        scheduled,
        tasks,
        output_dir / "schedule_report.txt",
        optimizer.last_metrics,
    )
    export_to_json(scheduled, output_dir / "schedule.json")
    return output_dir


# Main function to run.
def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.hours is None:
        args.hours = _prompt_available_hours()
    args.start_hour, args.end_hour = _prompt_workday_hours(
        args.start_hour,
        args.end_hour,
    )
    output_dir = _run_scheduler(args)
    print(f"Success: results saved in {output_dir} directory.")


if __name__ == "__main__":
    main()
