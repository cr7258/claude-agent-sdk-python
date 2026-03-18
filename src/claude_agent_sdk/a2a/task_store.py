"""In-memory task store with pluggable backend support."""

from __future__ import annotations

import asyncio
from typing import Protocol

from .types import Task, TaskState, TaskStatus


class TaskStore(Protocol):
    """Protocol for task persistence backends."""

    async def get(self, task_id: str) -> Task | None: ...
    async def save(self, task: Task) -> None: ...
    async def delete(self, task_id: str) -> None: ...


class InMemoryTaskStore:
    """Simple in-memory task store (default).

    Suitable for single-process deployments. For distributed setups,
    implement :class:`TaskStore` with Redis / DB backing.
    """

    def __init__(self) -> None:
        self._tasks: dict[str, Task] = {}
        self._lock = asyncio.Lock()

    async def get(self, task_id: str) -> Task | None:
        return self._tasks.get(task_id)

    async def save(self, task: Task) -> None:
        async with self._lock:
            self._tasks[task.id] = task

    async def delete(self, task_id: str) -> None:
        async with self._lock:
            self._tasks.pop(task_id, None)


TERMINAL_STATES = frozenset({
    TaskState.COMPLETED,
    TaskState.FAILED,
    TaskState.CANCELED,
})


async def transition(task: Task, new_state: TaskState, **kwargs: object) -> None:
    """Transition a task to *new_state*, updating its status in place."""
    task.status = TaskStatus(state=new_state, **kwargs)  # type: ignore[arg-type]
