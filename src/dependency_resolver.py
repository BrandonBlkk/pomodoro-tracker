"""Dependency resolution utilities for task scheduling.

Dependencies form a directed acyclic graph when valid. This module uses Kahn's
algorithm to produce a topological order where each prerequisite appears before
the tasks that depend on it.

Time complexity: ``O(V + E)`` for ``V`` tasks and ``E`` dependency edges.
"""

from __future__ import annotations

from collections import defaultdict, deque
from typing import Iterable

from .task import Task

class DependencyError(ValueError):
    """Base class for dependency-related validation errors."""


class DependencyCycleError(DependencyError):
    """Raised when a circular dependency is detected."""


def _task_map(tasks: Iterable[Task]) -> dict[str, Task]:
    """Build and validate a mapping from task names to tasks."""
    mapping: dict[str, Task] = {}
    for task in tasks:
        if not isinstance(task, Task):
            raise TypeError("All dependency resolver inputs must be Task instances.")
        if task.name in mapping:
            raise DependencyError(f"Duplicate task name found: '{task.name}'.")
        mapping[task.name] = task
    return mapping

def resolve_dependencies(tasks: Iterable[Task]) -> list[Task]:
    """Resolve task dependencies using Kahn's topological sort.

    Args:
        tasks: Tasks whose dependencies reference other tasks by name.

    Returns:
        A list ordered so every dependency appears before its dependents.

    Raises:
        DependencyError: If a dependency name is missing or duplicated.
        DependencyCycleError: If a circular dependency exists.
    """
    task_list = list(tasks)
    task_by_name = _task_map(task_list)

    graph: dict[str, list[str]] = defaultdict(list)
    in_degree = {task.name: 0 for task in task_list}

    for task in task_list:
        for dependency in task.dependencies:
            if dependency not in task_by_name:
                raise DependencyError(
                    f"Task '{task.name}' depends on missing task '{dependency}'."
                )
            graph[dependency].append(task.name)
            in_degree[task.name] += 1

    queue = deque(task.name for task in task_list if in_degree[task.name] == 0)
    ordered: list[Task] = []

    while queue:
        name = queue.popleft()
        ordered.append(task_by_name[name])
        for dependent in graph[name]:
            in_degree[dependent] -= 1
            if in_degree[dependent] == 0:
                queue.append(dependent)

    if len(ordered) != len(task_list):
        cycle_nodes = sorted(name for name, degree in in_degree.items() if degree > 0)
        raise DependencyCycleError(
            "Circular dependency detected among tasks: " + ", ".join(cycle_nodes)
        )

    return ordered

def has_cycle(tasks: Iterable[Task]) -> bool:
    """Return ``True`` when tasks contain a circular dependency."""
    try:
        resolve_dependencies(tasks)
    except DependencyCycleError:
        return True
    return False

def get_dependency_chain(task: Task, tasks: Iterable[Task]) -> list[Task]:
    """Return the full dependency chain for ``task``.

    The returned list is ordered deepest dependency first and includes ``task``
    as the final element. Missing dependencies and cycles are reported with
    clear exceptions.
    """
    task_by_name = _task_map(tasks)
    if task.name not in task_by_name:
        task_by_name[task.name] = task

    chain: list[Task] = []
    visited: set[str] = set()
    active_path: set[str] = set()

    def visit(current: Task) -> None:
        if current.name in active_path:
            raise DependencyCycleError(f"Circular dependency involving '{current.name}'.")
        if current.name in visited:
            return

        active_path.add(current.name)
        for dependency_name in current.dependencies:
            dependency = task_by_name.get(dependency_name)
            if dependency is None:
                raise DependencyError(
                    f"Task '{current.name}' depends on missing task '{dependency_name}'."
                )
            visit(dependency)
        active_path.remove(current.name)
        visited.add(current.name)
        chain.append(current)

    visit(task)
    return chain
