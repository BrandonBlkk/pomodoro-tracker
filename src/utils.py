# File I/O and reporting helpers for the task scheduler.

from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Iterable, Optional
from .task import Task

def _parse_int(
    value: Optional[str],
    field_name: str,
    row_number: int,
    default: Optional[int] = None,
    minimum: Optional[int] = None,
    maximum: Optional[int] = None,
) -> int:
    # Parse an integer CSV field with a clear error message.
    # Blank optional fields use safe defaults; required blanks raise clear errors.
    text = "" if value is None else str(value).strip()
    if not text:
        if default is not None:
            return default
        raise ValueError(f"Row {row_number}: missing required field '{field_name}'.")
    try:
        parsed = int(text)
    except ValueError as exc:
        raise ValueError(f"Row {row_number}: '{field_name}' must be an integer.") from exc
    # Minimum and maximum checks keep CSV data inside the Task model rules.
    if minimum is not None and parsed < minimum:
        raise ValueError(f"Row {row_number}: '{field_name}' must be at least {minimum}.")
    if maximum is not None and parsed > maximum:
        raise ValueError(f"Row {row_number}: '{field_name}' must be at most {maximum}.")
    return parsed

def _parse_deadline(value: Optional[str], row_number: int) -> Optional[datetime]:
    # Parse an ISO date or datetime from the CSV file.
    # Empty deadlines are allowed because not every task has a fixed due date.
    text = "" if value is None else str(value).strip()
    if not text:
        return None
    try:
        return datetime.fromisoformat(text)
    except ValueError as exc:
        # The message gives the user an example format they can copy.
        raise ValueError(
            f"Row {row_number}: deadline must use ISO format, e.g. 2026-07-01."
        ) from exc

def _parse_dependencies(value: Optional[str]) -> list[str]:
    # Parse semicolon-separated dependency names.
    # Semicolons let one CSV cell store multiple prerequisite task names.
    text = "" if value is None else str(value).strip()
    if not text:
        return []
    return [dependency.strip() for dependency in text.split(";") if dependency.strip()]

def _as_task_list(tasks: Iterable[Task], label: str = "tasks") -> list[Task]:
    # Validate and return tasks as a list.
    # File writers expect Task objects, not raw dictionaries or strings.
    if tasks is None:
        raise TypeError(f"{label} cannot be None.")
    task_list = list(tasks)
    for task in task_list:
        if not isinstance(task, Task):
            raise TypeError(f"{label} must contain only Task instances.")
    return task_list

def load_tasks_from_csv(filepath: str | Path) -> list[Task]:
    # Load tasks from CSV, using safe defaults when optional fields are missing.
    # Expected columns: name, urgency, importance, estimated_pomodoros,
    # dependencies, deadline, and category. Only name is strictly required.
    # This is the main read operation required by the coursework file criteria.
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"CSV file not found: {path}")

    tasks: list[Task] = []
    try:
        # utf-8 and newline="" keep CSV reading consistent across operating systems.
        with path.open("r", encoding="utf-8", newline="") as file:
            reader = csv.DictReader(file)
            if reader.fieldnames is None:
                return []
            for row_number, row in enumerate(reader, start=2):
                # Skip completely empty rows so accidental blank lines do not fail.
                if not any((value or "").strip() for value in row.values()):
                    continue
                name = (row.get("name") or "").strip()
                if not name:
                    raise ValueError(f"Row {row_number}: missing required field 'name'.")
                tasks.append(
                    Task(
                        name=name,
                        urgency=_parse_int(
                            row.get("urgency"), "urgency", row_number, default=0, minimum=0, maximum=10
                        ),
                        importance=_parse_int(
                            row.get("importance"),
                            "importance",
                            row_number,
                            default=5,
                            minimum=1,
                            maximum=10,
                        ),
                        estimated_pomodoros=_parse_int(
                            row.get("estimated_pomodoros"),
                            "estimated_pomodoros",
                            row_number,
                            default=1,
                            minimum=1,
                        ),
                        dependencies=_parse_dependencies(row.get("dependencies")),
                        deadline=_parse_deadline(row.get("deadline"), row_number),
                        category=(row.get("category") or "General").strip() or "General",
                    )
                )
    except OSError as exc:
        raise OSError(f"Could not read CSV file: {path}") from exc
    return tasks

def save_tasks_to_csv(tasks: Iterable[Task], filepath: str | Path) -> None:
    # Save tasks to CSV using the project schema.
    # This write helper makes generated or edited tasks reusable as CSV input.
    task_list = _as_task_list(tasks)
    path = Path(filepath)
    try:
        # Create parent folders automatically so saving to a new output path works.
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            # The header matches the columns accepted by load_tasks_from_csv().
            writer.writerow(
                [
                    "name",
                    "urgency",
                    "importance",
                    "estimated_pomodoros",
                    "dependencies",
                    "deadline",
                    "category",
                ]
            )
            for task in task_list:
                # Dependencies are joined with semicolons to match the input format.
                writer.writerow(
                    [
                        task.name,
                        task.urgency,
                        task.importance,
                        task.estimated_pomodoros,
                        ";".join(task.dependencies),
                        task.deadline.isoformat() if task.deadline else "",
                        task.category,
                    ]
                )
    except OSError as exc:
        raise OSError(f"Could not write CSV file: {path}") from exc

def save_schedule_report(
    scheduled: Iterable[Task],
    all_tasks: Iterable[Task],
    filepath: str | Path,
    metrics: Optional[dict[str, object]] = None,
) -> None:
    # Generate a text report with summary statistics and recommendations.
    # The text report is a readable output for users and assessors.
    scheduled_list = _as_task_list(scheduled, "scheduled")
    all_task_list = _as_task_list(all_tasks, "all_tasks")
    metrics = metrics or {}
    path = Path(filepath)

    # Anything not scheduled and not already finished is reported as unscheduled.
    scheduled_names = {task.name for task in scheduled_list}
    unscheduled = [
        task
        for task in all_task_list
        if task.name not in scheduled_names and not task.is_complete() and task.status != "abandoned"
    ]
    total_pomodoros = sum(task.estimated_pomodoros for task in scheduled_list)
    avg_priority = (
        sum(task.priority_score for task in scheduled_list) / len(scheduled_list)
        if scheduled_list
        else 0.0
    )

    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as file:
            # The report is divided into sections so it is easy to scan.
            file.write("=" * 78 + "\n")
            file.write(" TASK SCHEDULE REPORT\n")
            file.write(" Task Prioritization & Scheduling Optimizer\n")
            file.write(f" Generated: {datetime.now().astimezone().strftime('%Y-%m-%d %H:%M:%S %Z')}\n")
            file.write("=" * 78 + "\n\n")

            file.write("SUMMARY STATISTICS\n")
            file.write("-" * 78 + "\n")
            file.write(f"Total tasks: {len(all_task_list)}\n")
            file.write(f"Tasks scheduled: {len(scheduled_list)}\n")
            file.write(f"Tasks not scheduled: {len(unscheduled)}\n")
            file.write(f"Total Pomodoros scheduled: {total_pomodoros}\n")
            file.write(f"Average priority score: {avg_priority:.2f}\n")
            if metrics:
                file.write(
                    f"Capacity used: {metrics.get('capacity_used_percent', 0.0):.1f}% "
                    f"({metrics.get('scheduled_pomodoros', total_pomodoros)}/"
                    f"{metrics.get('capacity_pomodoros', 'n/a')} Pomodoros)\n"
                )
                file.write(
                    f"Priority captured: {metrics.get('priority_capture_percent', 0.0):.1f}%\n"
                )
            file.write("\n")

            file.write("SCHEDULED TASKS\n")
            file.write("-" * 78 + "\n")
            file.write(
                f"{'#':<3} {'Start':<17} {'Task':<28} {'Score':<7} {'Pom':<5} {'Band'}\n"
            )
            file.write("-" * 78 + "\n")
            for index, task in enumerate(scheduled_list, start=1):
                # Priority bands make the numeric scores easier to understand.
                band = "HIGH" if task.priority_score >= 7 else "MEDIUM" if task.priority_score >= 4 else "LOW"
                start = task.start_time.strftime("%a %H:%M") if task.start_time else "Unassigned"
                file.write(
                    f"{index:<3} {start:<17} {task.name[:27]:<28} "
                    f"{task.priority_score:<7.2f} {task.estimated_pomodoros:<5} {band}\n"
                )
            file.write("\n")

            file.write("PERFORMANCE METRICS\n")
            file.write("-" * 78 + "\n")
            # Percentages show whether the schedule is mostly high-value work.
            high = sum(task.priority_score >= 7 for task in scheduled_list)
            medium = sum(4 <= task.priority_score < 7 for task in scheduled_list)
            low = sum(task.priority_score < 4 for task in scheduled_list)
            denominator = max(len(scheduled_list), 1)
            file.write(f"High priority tasks: {high} ({high / denominator * 100:.1f}%)\n")
            file.write(f"Medium priority tasks: {medium} ({medium / denominator * 100:.1f}%)\n")
            file.write(f"Low priority tasks: {low} ({low / denominator * 100:.1f}%)\n")
            file.write(f"Unscheduled tasks: {', '.join(task.name for task in unscheduled) or 'None'}\n")
            file.write("\n")

            file.write("RECOMMENDATIONS\n")
            file.write("-" * 78 + "\n")
            if high:
                file.write("Schedule high-priority work during the 09:00-11:00 focus window.\n")
            if unscheduled:
                file.write("Review unscheduled low-score tasks or increase available hours.\n")
            file.write("Keep dependency tasks visible because they unlock downstream progress.\n")
            file.write("=" * 78 + "\n")
    except OSError as exc:
        raise OSError(f"Could not write schedule report: {path}") from exc

def export_to_json(scheduled: Iterable[Task], filepath: str | Path) -> None:
    # Export scheduled tasks to JSON for downstream integration.
    # JSON is useful if another tool or web app wants to reuse the schedule.
    scheduled_list = _as_task_list(scheduled, "scheduled")
    path = Path(filepath)
    # Convert datetimes to ISO text because JSON cannot store datetime objects.
    payload = [
        {
            "name": task.name,
            "urgency": task.urgency,
            "importance": task.importance,
            "estimated_pomodoros": task.estimated_pomodoros,
            "dependencies": task.dependencies,
            "deadline": task.deadline.isoformat() if task.deadline else None,
            "category": task.category,
            "priority_score": round(task.priority_score, 4),
            "start_time": task.start_time.isoformat() if task.start_time else None,
        }
        for task in scheduled_list
    ]

    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as file:
            # indent=2 keeps the output readable for humans as well as machines.
            json.dump(payload, file, indent=2, ensure_ascii=False)
    except OSError as exc:
        raise OSError(f"Could not write JSON file: {path}") from exc
