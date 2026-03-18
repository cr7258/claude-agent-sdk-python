"""A2A client for discovering and invoking remote A2A agents."""

from __future__ import annotations

import json
import logging
import uuid
from collections.abc import AsyncIterator
from typing import Any

import httpx

from .type_mapping import a2a_message_from_dict
from .types import (
    A2AMessage,
    AgentCard,
    AgentCapabilities,
    AgentSkill,
    JSONRPCResponse,
    Task,
    TaskState,
    TaskStatus,
    TextPart,
)

logger = logging.getLogger(__name__)


class A2AClient:
    """Client for communicating with remote A2A agents.

    Usage::

        client = A2AClient("http://localhost:10001")
        card = await client.discover()
        result = await client.send_task("Analyze this test failure")
        print(result)
    """

    def __init__(
        self,
        url: str,
        *,
        timeout: float = 120.0,
        headers: dict[str, str] | None = None,
    ) -> None:
        self.url = url.rstrip("/")
        self.timeout = timeout
        self._headers = headers or {}
        self._card: AgentCard | None = None

    # ------------------------------------------------------------------
    # Discovery
    # ------------------------------------------------------------------

    async def discover(self) -> AgentCard:
        """Fetch the agent card from ``/.well-known/agent.json``."""
        async with httpx.AsyncClient(timeout=self.timeout) as http:
            resp = await http.get(
                f"{self.url}/.well-known/agent.json",
                headers=self._headers,
            )
            resp.raise_for_status()
            data = resp.json()

        caps_raw = data.get("capabilities", {})
        skills_raw = data.get("skills", [])

        self._card = AgentCard(
            name=data.get("name", ""),
            description=data.get("description", ""),
            url=data.get("url", self.url),
            version=data.get("version", "1.0.0"),
            capabilities=AgentCapabilities(
                streaming=caps_raw.get("streaming", False),
                pushNotifications=caps_raw.get("pushNotifications", False),
            ),
            skills=[
                AgentSkill(
                    id=s.get("id", ""),
                    name=s.get("name", ""),
                    description=s.get("description", ""),
                )
                for s in skills_raw
            ],
        )
        return self._card

    @property
    def card(self) -> AgentCard | None:
        return self._card

    # ------------------------------------------------------------------
    # tasks/send  (synchronous, blocks until complete)
    # ------------------------------------------------------------------

    async def send_task(
        self,
        message: str | A2AMessage,
        *,
        task_id: str | None = None,
        session_id: str | None = None,
    ) -> Task:
        """Send a task and wait for the final result."""
        a2a_msg = self._coerce_message(message)
        tid = task_id or str(uuid.uuid4())
        sid = session_id or tid

        payload = {
            "jsonrpc": "2.0",
            "id": tid,
            "method": "tasks/send",
            "params": {
                "id": tid,
                "sessionId": sid,
                "message": a2a_msg.to_dict(),
            },
        }

        async with httpx.AsyncClient(timeout=self.timeout) as http:
            resp = await http.post(
                self.url, json=payload, headers=self._headers
            )
            resp.raise_for_status()
            data = resp.json()

        return self._parse_task_response(data)

    # ------------------------------------------------------------------
    # tasks/sendSubscribe  (SSE streaming)
    # ------------------------------------------------------------------

    async def send_task_streaming(
        self,
        message: str | A2AMessage,
        *,
        task_id: str | None = None,
        session_id: str | None = None,
    ) -> AsyncIterator[Task]:
        """Send a task via SSE streaming, yielding intermediate updates."""
        a2a_msg = self._coerce_message(message)
        tid = task_id or str(uuid.uuid4())
        sid = session_id or tid

        payload = {
            "jsonrpc": "2.0",
            "id": tid,
            "method": "tasks/sendSubscribe",
            "params": {
                "id": tid,
                "sessionId": sid,
                "message": a2a_msg.to_dict(),
            },
        }

        async with httpx.AsyncClient(timeout=self.timeout) as http:
            async with http.stream(
                "POST",
                f"{self.url}/sse",
                json=payload,
                headers=self._headers,
            ) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    raw = line[len("data:"):].strip()
                    if not raw:
                        continue
                    try:
                        data = json.loads(raw)
                        yield self._parse_task_response(data)
                    except (json.JSONDecodeError, KeyError):
                        logger.debug("Skipping malformed SSE line: %s", raw)

    # ------------------------------------------------------------------
    # tasks/get
    # ------------------------------------------------------------------

    async def get_task(self, task_id: str) -> Task:
        """Retrieve the current state of a task."""
        payload = {
            "jsonrpc": "2.0",
            "id": task_id,
            "method": "tasks/get",
            "params": {"id": task_id},
        }
        async with httpx.AsyncClient(timeout=self.timeout) as http:
            resp = await http.post(
                self.url, json=payload, headers=self._headers
            )
            resp.raise_for_status()
            data = resp.json()
        return self._parse_task_response(data)

    # ------------------------------------------------------------------
    # tasks/cancel
    # ------------------------------------------------------------------

    async def cancel_task(self, task_id: str) -> Task:
        """Cancel a running task."""
        payload = {
            "jsonrpc": "2.0",
            "id": task_id,
            "method": "tasks/cancel",
            "params": {"id": task_id},
        }
        async with httpx.AsyncClient(timeout=self.timeout) as http:
            resp = await http.post(
                self.url, json=payload, headers=self._headers
            )
            resp.raise_for_status()
            data = resp.json()
        return self._parse_task_response(data)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _coerce_message(message: str | A2AMessage) -> A2AMessage:
        if isinstance(message, str):
            return A2AMessage(role="user", parts=[TextPart(text=message)])
        return message

    @staticmethod
    def _parse_task_response(data: dict[str, Any]) -> Task:
        """Parse a JSON-RPC response into a Task object."""
        if "error" in data:
            err = data["error"]
            raise A2AClientError(
                code=err.get("code", -1),
                message=err.get("message", "Unknown error"),
            )

        result = data.get("result", {})
        status_raw = result.get("status", {})
        state_str = status_raw.get("state", "submitted")

        status_msg = None
        if "message" in status_raw and status_raw["message"]:
            status_msg = a2a_message_from_dict(status_raw["message"])

        history: list[A2AMessage] = []
        for h in result.get("history", []):
            history.append(a2a_message_from_dict(h))

        return Task(
            id=result.get("id", ""),
            sessionId=result.get("sessionId", ""),
            status=TaskStatus(
                state=TaskState(state_str),
                message=status_msg,
                timestamp=status_raw.get("timestamp", ""),
            ),
            history=history,
        )


class A2AClientError(Exception):
    """Error returned by a remote A2A agent."""

    def __init__(self, code: int, message: str) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code
        self.a2a_message = message
