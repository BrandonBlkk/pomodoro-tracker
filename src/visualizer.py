# Matplotlib visualizations for task priorities and Pomodoro schedules.

from __future__ import annotations

import os
import tempfile
import matplotlib
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterable
from .task import Task

_MPL_CONFIG_TEMP_DIR: tempfile.TemporaryDirectory[str] | None = None
if "MPLCONFIGDIR" not in os.environ:
    # Store Matplotlib cache files outside the project folder.
    _MPL_CONFIG_TEMP_DIR = tempfile.TemporaryDirectory(prefix="pomodoro_mpl_")
    os.environ["MPLCONFIGDIR"] = _MPL_CONFIG_TEMP_DIR.name


# Agg lets the project save charts without opening a desktop window.
matplotlib.use("Agg", force=False)

class TaskVisualizer:
    # Create charts for the scheduling optimizer.

    def __init__(self) -> None:
        # Set chart style and priority colors.
        try:
            plt.style.use("seaborn-v0_8-whitegrid")
        except OSError:
            plt.style.use("default")

        self.colors = {
            "high": "#d62828",
            "medium": "#fcbf49",
            "low": "#2a9d8f",
            "free": "#e9ecef",
        }

    @staticmethod
    def _as_task_list(tasks: Iterable[Task]) -> list[Task]:
        # Validate and return tasks as a list.
        if tasks is None:
            raise TypeError("tasks cannot be None.")
        task_list = list(tasks)
        for task in task_list:
            if not isinstance(task, Task):
                raise TypeError("Visualizations require Task instances.")
        return task_list

    def _priority_color(self, task: Task) -> str:
        # Return the color for a task priority level.
        if task.priority_score >= 7:
            return self.colors["high"]
        if task.priority_score >= 4:
            return self.colors["medium"]
        return self.colors["low"]

    @staticmethod
    def _priority_label(score: float) -> str:
        # Return the text label for a priority score.
        if score >= 7:
            return "High"
        if score >= 4:
            return "Medium"
        return "Low"

    def create_gantt_chart(
        self, scheduled: Iterable[Task], start_hour: int = 8, end_hour: int = 22
    ) -> plt.Figure:
        # Create a horizontal Gantt chart for the optimized daily schedule.
        # Bars are colored by priority: high, medium, and low.
        tasks = self._as_task_list(scheduled)
        try:
            fig, ax = plt.subplots(figsize=(14, max(5, len(tasks) * 0.65)))
        except Exception as exc:  # pragma: no cover - defensive matplotlib guard
            raise RuntimeError("Could not create Gantt chart figure.") from exc

        if not tasks:
            # Empty schedules still produce a valid chart file.
            ax.text(0.5, 0.5, "No tasks scheduled", ha="center", va="center", fontsize=14)
            ax.set_axis_off()
            ax.set_title("Optimal Daily Schedule")
            return fig

        current_time = datetime.now().replace(
            hour=start_hour, minute=0, second=0, microsecond=0
        )

        for index, task in enumerate(tasks):
            # Use the task start time when available, otherwise continue from the chart start.
            start = task.start_time or current_time
            if start.hour < start_hour or start.hour >= end_hour:
                start = current_time
            start_x = start.hour + (start.minute / 60)
            duration_hours = task.estimated_pomodoros * 25 / 60
            color = self._priority_color(task)

            ax.barh(
                index,
                duration_hours,
                left=start_x,
                color=color,
                edgecolor="#212529",
                linewidth=0.8,
            )
            label = f"{task.name}  P:{task.priority_score:.1f}"
            # Short tasks place the label outside the bar so it stays readable.
            inside_bar = duration_hours >= 1.25
            text_color = "white" if inside_bar and task.priority_score >= 7 else "#212529"
            text_x = start_x + duration_hours / 2 if inside_bar else start_x + duration_hours + 0.08
            ax.text(
                text_x,
                index,
                label,
                ha="center" if inside_bar else "left",
                va="center",
                fontsize=9,
                color=text_color,
            )
            current_time = start + timedelta(minutes=30 * task.estimated_pomodoros)

        ax.set_title("Optimal Daily Schedule - Gantt Chart", fontsize=14, weight="bold")
        ax.set_xlabel("Time")
        ax.set_ylabel("Scheduled Tasks")
        ax.set_xlim(start_hour, end_hour)
        ax.set_yticks(range(len(tasks)))
        ax.set_yticklabels([task.name for task in tasks])
        ax.invert_yaxis()
        ax.set_xticks(range(start_hour, end_hour + 1))
        ax.set_xticklabels([f"{hour:02d}:00" for hour in range(start_hour, end_hour + 1)])
        ax.axvspan(9, 11, color="#e8f7ff", alpha=0.55, label="Peak focus")
        ax.axvspan(13, 15, color="#fff4cc", alpha=0.35, label="Energy dip")

        legend_elements = [
            mpatches.Patch(color=self.colors["high"], label="High (>= 7)"),
            mpatches.Patch(color=self.colors["medium"], label="Medium (4-6.9)"),
            mpatches.Patch(color=self.colors["low"], label="Low (< 4)"),
        ]
        ax.legend(handles=legend_elements, loc="lower right")
        fig.tight_layout()
        return fig

    def create_productivity_heatmap(self, scheduled: Iterable[Task]) -> plt.Figure:
        # Create a 7 day by 14 hour productivity heatmap.
        # Cell intensity is based on the scheduled priority score.
        tasks = self._as_task_list(scheduled)
        try:
            fig, ax = plt.subplots(figsize=(11, 6))
        except Exception as exc:  # pragma: no cover - defensive matplotlib guard
            raise RuntimeError("Could not create heatmap figure.") from exc

        days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
        hours = list(range(8, 22))
        # The grid stores one score for each day and hour.
        grid = np.zeros((len(days), len(hours)))

        for index, task in enumerate(tasks):
            start = task.start_time
            day_index = start.weekday() if start else index % 7
            hour = start.hour if start else 8 + (index % len(hours))
            if hour in hours:
                hour_index = hours.index(hour)
                grid[day_index, hour_index] += task.priority_score

        if grid.max() > 0:
            # Normalize to 0..100 so the color scale is easy to read.
            grid = grid / grid.max() * 100

        image = ax.imshow(grid, cmap="YlOrRd", aspect="auto", vmin=0, vmax=100)
        ax.set_title("Productivity Heatmap", fontsize=14, weight="bold")
        ax.set_xlabel("Hour")
        ax.set_ylabel("Day")
        ax.set_xticks(range(len(hours)))
        ax.set_xticklabels([f"{hour:02d}:00" for hour in hours], rotation=45, ha="right")
        ax.set_yticks(range(len(days)))
        ax.set_yticklabels(days)

        colorbar = fig.colorbar(image, ax=ax)
        colorbar.set_label("Productivity score (%)")
        fig.tight_layout()
        return fig

    def create_priority_distribution(self, tasks: Iterable[Task]) -> plt.Figure:
        # Create a pie chart and bar chart of task priority distribution.
        task_list = self._as_task_list(tasks)
        try:
            fig, (pie_ax, bar_ax) = plt.subplots(1, 2, figsize=(13, 5))
        except Exception as exc:  # pragma: no cover - defensive matplotlib guard
            raise RuntimeError("Could not create priority distribution figure.") from exc

        if not task_list:
            pie_ax.text(0.5, 0.5, "No tasks", ha="center", va="center")
            pie_ax.set_axis_off()
            bar_ax.set_axis_off()
            fig.suptitle("Priority Distribution")
            return fig

        counts = [
            # Count tasks in the same priority bands used by the reports.
            sum(task.priority_score >= 7 for task in task_list),
            sum(4 <= task.priority_score < 7 for task in task_list),
            sum(task.priority_score < 4 for task in task_list),
        ]
        labels = ["High", "Medium", "Low"]
        colors = [self.colors["high"], self.colors["medium"], self.colors["low"]]

        if sum(counts) == 0:
            pie_ax.text(0.5, 0.5, "No scored tasks", ha="center", va="center")
            pie_ax.set_axis_off()
        else:
            pie_ax.pie(
                counts,
                labels=labels,
                colors=colors,
                autopct="%1.1f%%",
                startangle=90,
                wedgeprops={"edgecolor": "white"},
            )
            pie_ax.set_title("Priority Bands")

        sorted_tasks = sorted(task_list, key=lambda task: task.priority_score)
        # Long names are shortened so chart labels do not crowd the figure.
        names = [task.name[:24] for task in sorted_tasks]
        scores = [task.priority_score for task in sorted_tasks]
        bar_ax.barh(names, scores, color=[self._priority_color(task) for task in sorted_tasks])
        bar_ax.axvline(4, color="#f77f00", linestyle="--", linewidth=1, label="Medium")
        bar_ax.axvline(7, color=self.colors["high"], linestyle="--", linewidth=1, label="High")
        bar_ax.set_xlabel("Priority Score")
        bar_ax.set_title("Individual Scores")
        bar_ax.legend()
        fig.tight_layout()
        return fig

    def save_all_visualizations(
        self, scheduled: Iterable[Task], tasks: Iterable[Task], output_dir: str | Path = "outputs"
    ) -> dict[str, Path]:
        # Generate and save all required visualizations as PNG files.
        output_path = Path(output_dir)
        try:
            output_path.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise OSError(f"Could not create visualization directory: {output_path}") from exc

        task_list = self._as_task_list(tasks)
        scheduled_list = self._as_task_list(scheduled)
        outputs = {
            "gantt": output_path / "gantt_chart.png",
            "heatmap": output_path / "heatmap.png",
            "priority_distribution": output_path / "priority_distribution.png",
        }

        figures = [
            # Each figure is paired with the file path where it will be saved.
            (self.create_gantt_chart(scheduled_list), outputs["gantt"]),
            (self.create_productivity_heatmap(scheduled_list), outputs["heatmap"]),
            (self.create_priority_distribution(task_list), outputs["priority_distribution"]),
        ]

        for figure, path in figures:
            try:
                # dpi=150 gives clear images without making the files too large.
                figure.savefig(path, dpi=150, bbox_inches="tight")
            except Exception as exc:  # pragma: no cover - defensive matplotlib guard
                raise RuntimeError(f"Could not save visualization to {path}.") from exc
            finally:
                plt.close(figure)

        return outputs
