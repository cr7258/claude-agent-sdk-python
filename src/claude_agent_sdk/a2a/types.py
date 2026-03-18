"""A2A (Agent-to-Agent) protocol data models.

Follows the Google A2A specification v0.1.0:
https://google.github.io/A2A/specification/
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Literal


# ---------------------------------------------------------------------------
# Agent Card
# ---------------------------------------------------------------------------

@dataclass
class AgentSkill:
    """A capability exposed by an agent."""

    id: str
    name: str
    description: str = ""
    tags: list[str] = field(default_factory=list)
    examples: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"id": self.id, "name": self.name}
        if self.description:
            d["description"] = self.description
        if self.tags:
            d["tags"] = self.tags
        if self.examples:
            d["examples"] = self.examples
        return d


@dataclass
class AgentCapabilities:
    """Declares what interaction modes the agent supports."""

    streaming: bool = True
    pushNotifications: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "streaming": self.streaming,
            "pushNotifications": self.pushNotifications,
        }


@dataclass
class AgentCard:
    """JSON metadata document describing an agent.

    Served at ``GET /.well-known/agent.json``.
    """

    name: str
    description: str
    url: str = ""
    version: str = "1.0.0"
    skills: list[AgentSkill] = field(default_factory=list)
    capabilities: AgentCapabilities = field(default_factory=AgentCapabilities)
    defaultInputModes: list[str] = field(default_factory=lambda: ["text"])
    defaultOutputModes: list[str] = field(default_factory=lambda: ["text"])
    provider: dict[str, str] | None = None
    authentication: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "name": self.name,
            "description": self.description,
            "url": self.url,
            "version": self.version,
            "capabilities": self.capabilities.to_dict(),
            "defaultInputModes": self.defaultInputModes,
            "defaultOutputModes": self.defaultOutputModes,
            "skills": [s.to_dict() for s in self.skills],
        }
        if self.provider:
            d["provider"] = self.provider
        if self.authentication:
            d["authentication"] = self.authentication
        return d


# ---------------------------------------------------------------------------
# Task lifecycle
# ---------------------------------------------------------------------------

class TaskState(str, Enum):
    SUBMITTED = "submitted"
    WORKING = "working"
    INPUT_REQUIRED = "input-required"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELED = "canceled"


# ---------------------------------------------------------------------------
# Message / Part  (A2A wire format)
# ---------------------------------------------------------------------------

@dataclass
class TextPart:
    type: Literal["text"] = "text"
    text: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"type": self.type, "text": self.text}


@dataclass
class FilePart:
    type: Literal["file"] = "file"
    file: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"type": self.type, "file": self.file}


@dataclass
class DataPart:
    type: Literal["data"] = "data"
    data: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"type": self.type, "data": self.data}


Part = TextPart | FilePart | DataPart


@dataclass
class A2AMessage:
    """A message in the A2A protocol."""

    role: Literal["user", "agent"]
    parts: list[Part] = field(default_factory=list)
    metadata: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "role": self.role,
            "parts": [p.to_dict() for p in self.parts],
        }
        if self.metadata:
            d["metadata"] = self.metadata
        return d


@dataclass
class Artifact:
    """An artifact produced by an agent during task execution."""

    name: str = ""
    parts: list[Part] = field(default_factory=list)
    index: int = 0
    metadata: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "name": self.name,
            "parts": [p.to_dict() for p in self.parts],
            "index": self.index,
        }
        if self.metadata:
            d["metadata"] = self.metadata
        return d


# ---------------------------------------------------------------------------
# Task
# ---------------------------------------------------------------------------

@dataclass
class TaskStatus:
    state: TaskState = TaskState.SUBMITTED
    message: A2AMessage | None = None
    timestamp: str = ""

    def __post_init__(self) -> None:
        if not self.timestamp:
            self.timestamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "state": self.state.value,
            "timestamp": self.timestamp,
        }
        if self.message:
            d["message"] = self.message.to_dict()
        return d


@dataclass
class Task:
    """A2A Task — the primary unit of work."""

    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    sessionId: str = ""
    status: TaskStatus = field(default_factory=TaskStatus)
    history: list[A2AMessage] = field(default_factory=list)
    artifacts: list[Artifact] = field(default_factory=list)
    metadata: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "id": self.id,
            "sessionId": self.sessionId or self.id,
            "status": self.status.to_dict(),
        }
        if self.history:
            d["history"] = [m.to_dict() for m in self.history]
        if self.artifacts:
            d["artifacts"] = [a.to_dict() for a in self.artifacts]
        if self.metadata:
            d["metadata"] = self.metadata
        return d


# ---------------------------------------------------------------------------
# JSON-RPC 2.0
# ---------------------------------------------------------------------------

@dataclass
class JSONRPCRequest:
    method: str
    params: dict[str, Any] = field(default_factory=dict)
    id: str | int | None = None
    jsonrpc: str = "2.0"


@dataclass
class JSONRPCResponse:
    id: str | int | None = None
    result: Any = None
    error: dict[str, Any] | None = None
    jsonrpc: str = "2.0"

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"jsonrpc": self.jsonrpc, "id": self.id}
        if self.error is not None:
            d["error"] = self.error
        else:
            d["result"] = self.result
        return d


# Standard JSON-RPC error codes
PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603
TASK_NOT_FOUND = -32001
TASK_NOT_CANCELABLE = -32002
