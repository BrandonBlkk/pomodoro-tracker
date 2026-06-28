# Task Prioritization & Scheduling Optimizer

Production-ready coursework implementation for the Pomodoro Tracker application.

## Overview

This project prioritizes tasks using a weighted mathematical model and builds an
optimized Pomodoro schedule under time and dependency constraints. It is designed
for daily study planning, coursework management, and "what-if" analysis when
urgent tasks appear.

## Features

- Weighted linear algebra priority scoring with configurable weights
- Dependency validation and topological sorting with cycle detection
- Greedy constrained optimization with local swap improvement
- Hour-to-Pomodoro capacity conversion
- What-if scenario comparison for new urgent tasks
- Logistic completion probability estimate with confidence interval
- CSV loading/saving, JSON export, and text schedule reports
- Gantt chart, productivity heatmap, and priority distribution visualizations
- Comprehensive `unittest` test suite

## Mathematical Framework

### Linear Algebra: Weighted Scoring

Each task is represented by the vector:

```text
t = [U, I, E, D]
```

where:

- `U` = urgency score from 0 to 10
- `I` = importance score from 1 to 10
- `E` = estimated Pomodoros required
- `D` = dependency depth, measured as the number of downstream tasks depending
  on the task

The priority score is:

```text
P = w^T * t = w_U*U + w_I*I + w_E*E + w_D*D
```

Default weights:

```text
w_U = 0.35, w_I = 0.35, w_E = 0.20, w_D = 0.10
```

### Constrained Optimization

The scheduler approximates:

```text
Maximize: sum(P_i * x_i)
Subject to:
  sum(E_i * x_i) <= H
  x_i in {0, 1}
  x_i <= x_j for each dependency j of task i
```

`H` is converted from available hours into Pomodoros. By default, one hour is
two Pomodoros.

### Probability: Goal Achievement Prediction

The optimizer includes a transparent logistic regression-style model:

```text
probability = 1 / (1 + e^-z)
```

It uses average priority, capacity ratio, and dependency load to estimate the
chance of completing the generated schedule. A 95% confidence interval is
reported for the prediction.

## Prerequisites

Install these before running the project:

- Python 3.10 or newer
- `pip`, which normally comes with Python

The project dependencies are listed in `requirements.txt`:

- `numpy` for vector maths and scoring
- `matplotlib` for PNG chart generation

No extra test runner is required. The test suite uses Python's built-in
`unittest` module.

## Installation

Create and activate a virtual environment, then install the dependencies.

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Windows Command Prompt:

```bat
python -m venv .venv
.venv\Scripts\activate.bat
python -m pip install -r requirements.txt
```

macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

If the `python` command is not found on Windows, try `py` instead:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
py -m pip install -r requirements.txt
```

## Usage

Run the scheduler using the default CSV file at `data/sample_tasks.csv`:

```bash
python main.py
```

Use your own task file and available hours:

```bash
python main.py data/my_tasks.csv --hours 5
```

This will:

1. Load tasks from CSV
2. Score and rank priorities
3. Optimize the schedule using the requested hours, or 7 hours by default
4. Run a what-if urgent-task scenario
5. Save visualizations and reports in `outputs/`

Programmatic example:

```python
from src.priority_scorer import PriorityScorer
from src.schedule_optimizer import ScheduleOptimizer
from src.task import Task

tasks = [
    Task("Math Exam", urgency=9, importance=10, estimated_pomodoros=6),
    Task("Programming", urgency=8, importance=8, estimated_pomodoros=4),
]

scorer = PriorityScorer()
optimizer = ScheduleOptimizer(scorer)
scheduled = optimizer.optimize_schedule(tasks, available_hours=5)

for task in scheduled:
    print(task.name, task.priority_score, task.start_time)
```

## Data

Sample CSV data is stored at:

```text
data/sample_tasks.csv
```

Load it with:

```python
from src.utils import load_tasks_from_csv

tasks = load_tasks_from_csv("data/sample_tasks.csv")
```

CSV columns:

```text
name,urgency,importance,estimated_pomodoros,dependencies,deadline,category
```

Use ISO dates such as `2026-07-01`. For multiple dependencies in one cell,
separate task names with semicolons, for example `Research;Draft`.

## Outputs

Running `main.py` creates:

- `outputs/gantt_chart.png`
- `outputs/heatmap.png`
- `outputs/priority_distribution.png`
- `outputs/schedule_report.txt`
- `outputs/schedule.json`

The `outputs/` directory is generated data, not source code. It can be deleted
at any time and will be recreated with files the next time `main.py` runs.
Matplotlib runtime cache files are kept outside the project directory, and
`main.py` disables Python bytecode writes so it does not leave `__pycache__/`
folders behind.

## Testing

Run the full unit test suite:

```bash
python -B -m unittest discover -s tests
```

The tests cover:

- Task validation and vector conversion
- Weight validation and priority scoring
- Dependency ordering and cycle detection
- Overload behavior and what-if analysis
- CSV/report/JSON output
- Visualization file generation
