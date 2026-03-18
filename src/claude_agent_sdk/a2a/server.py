"""A2A-compliant HTTP server wrapping a Claude Agent SDK agent.

Implements the Google A2A protocol (JSON-RPC 2.0 over HTTP) so that any
``ClaudeAgentOptions`` configuration can be directly exposed as an A2A agent
with a single ``serve()`` call.
"""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from typing import Any

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from ..query import query as sdk_query
from ..types import AssistantMessage, ClaudeAgentOptions, Message, ResultMessage
from .task_store import TERMINAL_STATES, InMemoryTaskStore, TaskStore, transition
from .type_mapping import (
    a2a_message_from_dict,
    a2a_message_to_prompt,
    sdk_message_to_a2a_part,
    sdk_messages_to_a2a,
)
from .types import (
    INTERNAL_ERROR,
    INVALID_PARAMS,
    INVALID_REQUEST,
    METHOD_NOT_FOUND,
    PARSE_ERROR,
    TASK_NOT_CANCELABLE,
    TASK_NOT_FOUND,
    A2AMessage,
    AgentCard,
    Artifact,
    JSONRPCResponse,
    Task,
    TaskState,
    TaskStatus,
    TextPart,
)

logger = logging.getLogger(__name__)


def _jsonrpc_error(
    req_id: str | int | None, code: int, message: str
) -> dict[str, Any]:
    return JSONRPCResponse(
        id=req_id,
        error={"code": code, "message": message},
    ).to_dict()


class A2AServer:
    """Core A2A server that bridges HTTP requests to Claude Agent SDK.

    Parameters
    ----------
    card:
        Agent card describing this agent's identity and capabilities.
    options:
        ``ClaudeAgentOptions`` forwarded to every ``sdk_query()`` call.
    task_store:
        Pluggable task persistence.  Defaults to in-memory.
    """

    def __init__(
        self,
        card: AgentCard,
        options: ClaudeAgentOptions | None = None,
        task_store: TaskStore | None = None,
    ) -> None:
        self.card = card
        self.options = options or ClaudeAgentOptions()
        self.store: TaskStore = task_store or InMemoryTaskStore()
        self._running_tasks: dict[str, asyncio.Task[None]] = {}

    # ------------------------------------------------------------------
    # Agent card endpoint
    # ------------------------------------------------------------------

    async def handle_agent_card(self, request: Request) -> JSONResponse:
        return JSONResponse(self.card.to_dict())

    # ------------------------------------------------------------------
    # JSON-RPC dispatcher
    # ------------------------------------------------------------------

    async def handle_jsonrpc(self, request: Request) -> Response:
        """Route incoming JSON-RPC requests to the appropriate handler."""
        try:
            body = await request.json()
        except Exception:
            return JSONResponse(
                _jsonrpc_error(None, PARSE_ERROR, "Invalid JSON"), status_code=200
            )

        if not isinstance(body, dict) or "method" not in body:
            return JSONResponse(
                _jsonrpc_error(
                    body.get("id") if isinstance(body, dict) else None,
                    INVALID_REQUEST,
                    "Missing 'method'",
                ),
                status_code=200,
            )

        req_id = body.get("id")
        method = body["method"]
        params = body.get("params", {})

        dispatch = {
            "tasks/send": self._handle_tasks_send,
            "tasks/sendSubscribe": self._handle_tasks_send_subscribe,
            "tasks/get": self._handle_tasks_get,
            "tasks/cancel": self._handle_tasks_cancel,
        }

        handler = dispatch.get(method)
        if handler is None:
            return JSONResponse(
                _jsonrpc_error(req_id, METHOD_NOT_FOUND, f"Unknown method: {method}"),
                status_code=200,
            )

        try:
            result = await handler(params)
            return JSONResponse(
                JSONRPCResponse(id=req_id, result=result).to_dict(),
                status_code=200,
            )
        except _A2AError as exc:
            return JSONResponse(
                _jsonrpc_error(req_id, exc.code, exc.message), status_code=200
            )
        except Exception:
            logger.exception("Internal error handling %s", method)
            return JSONResponse(
                _jsonrpc_error(req_id, INTERNAL_ERROR, "Internal server error"),
                status_code=200,
            )

    # ------------------------------------------------------------------
    # JSON-RPC: tasks/sendSubscribe  (SSE streaming)
    # ------------------------------------------------------------------

    async def handle_jsonrpc_sse(self, request: Request) -> Response:
        """Handle ``tasks/sendSubscribe`` via Server-Sent Events."""
        from sse_starlette.sse import EventSourceResponse

        try:
            body = await request.json()
        except Exception:
            return JSONResponse(
                _jsonrpc_error(None, PARSE_ERROR, "Invalid JSON"), status_code=200
            )

        req_id = body.get("id")
        method = body.get("method", "")
        params = body.get("params", {})

        if method != "tasks/sendSubscribe":
            return JSONResponse(
                _jsonrpc_error(req_id, METHOD_NOT_FOUND, f"SSE only supports tasks/sendSubscribe, got: {method}"),
                status_code=200,
            )

        task = await self._prepare_task(params)

        async def event_generator():
            prompt = self._extract_prompt(params)
            collected: list[AssistantMessage | ResultMessage] = []

            # Status: working
            await transition(task, TaskState.WORKING)
            await self.store.save(task)
            yield {
                "event": "message",
                "data": json.dumps(JSONRPCResponse(
                    id=req_id,
                    result={"id": task.id, "status": task.status.to_dict()},
                ).to_dict()),
            }

            try:
                async for msg in sdk_query(prompt=prompt, options=self.options):
                    if isinstance(msg, AssistantMessage):
                        part = sdk_message_to_a2a_part(msg)
                        if part:
                            collected.append(msg)
                            yield {
                                "event": "message",
                                "data": json.dumps(JSONRPCResponse(
                                    id=req_id,
                                    result={
                                        "id": task.id,
                                        "status": {
                                            "state": TaskState.WORKING.value,
                                            "message": A2AMessage(
                                                role="agent", parts=[part]
                                            ).to_dict(),
                                        },
                                    },
                                ).to_dict()),
                            }
                    elif isinstance(msg, ResultMessage):
                        collected.append(msg)
            except Exception:
                logger.exception("SDK query failed for task %s", task.id)
                await transition(task, TaskState.FAILED)
                await self.store.save(task)
                yield {
                    "event": "message",
                    "data": json.dumps(JSONRPCResponse(
                        id=req_id,
                        result=task.to_dict(),
                    ).to_dict()),
                }
                return

            final_msg, artifacts = sdk_messages_to_a2a(collected)
            task.artifacts = artifacts
            if final_msg:
                task.history.append(final_msg)
            await transition(task, TaskState.COMPLETED, message=final_msg)
            await self.store.save(task)
            yield {
                "event": "message",
                "data": json.dumps(JSONRPCResponse(
                    id=req_id,
                    result=task.to_dict(),
                ).to_dict()),
            }

        return EventSourceResponse(event_generator())

    # ------------------------------------------------------------------
    # JSON-RPC method handlers
    # ------------------------------------------------------------------

    async def _handle_tasks_send(self, params: dict[str, Any]) -> dict[str, Any]:
        """Synchronous task send — blocks until completion."""
        task = await self._prepare_task(params)
        prompt = self._extract_prompt(params)

        await transition(task, TaskState.WORKING)
        await self.store.save(task)

        collected: list[AssistantMessage | ResultMessage] = []
        try:
            async for msg in sdk_query(prompt=prompt, options=self.options):
                if isinstance(msg, (AssistantMessage, ResultMessage)):
                    collected.append(msg)
        except Exception:
            logger.exception("SDK query failed for task %s", task.id)
            await transition(task, TaskState.FAILED)
            await self.store.save(task)
            return task.to_dict()

        final_msg, artifacts = sdk_messages_to_a2a(collected)
        task.artifacts = artifacts
        if final_msg:
            task.history.append(final_msg)
        await transition(task, TaskState.COMPLETED, message=final_msg)
        await self.store.save(task)
        return task.to_dict()

    async def _handle_tasks_send_subscribe(
        self, params: dict[str, Any]
    ) -> dict[str, Any]:
        """Fallback for non-SSE sendSubscribe — delegates to sync send."""
        return await self._handle_tasks_send(params)

    async def _handle_tasks_get(self, params: dict[str, Any]) -> dict[str, Any]:
        task_id = params.get("id", "")
        task = await self.store.get(task_id)
        if task is None:
            raise _A2AError(TASK_NOT_FOUND, f"Task not found: {task_id}")
        return task.to_dict()

    async def _handle_tasks_cancel(self, params: dict[str, Any]) -> dict[str, Any]:
        task_id = params.get("id", "")
        task = await self.store.get(task_id)
        if task is None:
            raise _A2AError(TASK_NOT_FOUND, f"Task not found: {task_id}")
        if task.status.state in TERMINAL_STATES:
            raise _A2AError(
                TASK_NOT_CANCELABLE,
                f"Task {task_id} is in terminal state: {task.status.state.value}",
            )

        bg = self._running_tasks.pop(task_id, None)
        if bg and not bg.done():
            bg.cancel()

        await transition(task, TaskState.CANCELED)
        await self.store.save(task)
        return task.to_dict()

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    async def _prepare_task(self, params: dict[str, Any]) -> Task:
        task_id = params.get("id", str(uuid.uuid4()))
        session_id = params.get("sessionId", task_id)

        existing = await self.store.get(task_id)
        if existing is not None:
            return existing

        user_msg = self._parse_user_message(params)
        task = Task(
            id=task_id,
            sessionId=session_id,
            status=TaskStatus(state=TaskState.SUBMITTED),
            history=[user_msg] if user_msg else [],
        )
        await self.store.save(task)
        return task

    @staticmethod
    def _parse_user_message(params: dict[str, Any]) -> A2AMessage | None:
        raw_msg = params.get("message")
        if raw_msg is None:
            return None
        if isinstance(raw_msg, dict):
            return a2a_message_from_dict(raw_msg)
        return A2AMessage(role="user", parts=[TextPart(text=str(raw_msg))])

    def _extract_prompt(self, params: dict[str, Any]) -> str:
        raw_msg = params.get("message")
        if raw_msg is None:
            return ""
        if isinstance(raw_msg, str):
            return raw_msg
        if isinstance(raw_msg, dict):
            return a2a_message_to_prompt(a2a_message_from_dict(raw_msg))
        return str(raw_msg)

    # ------------------------------------------------------------------
    # ASGI application
    # ------------------------------------------------------------------

    def build_app(self) -> Starlette:
        """Build a Starlette ASGI application with all A2A routes."""
        routes = [
            Route("/.well-known/agent.json", self.handle_agent_card, methods=["GET"]),
            Route("/", self.handle_jsonrpc, methods=["POST"]),
            Route("/sse", self.handle_jsonrpc_sse, methods=["POST"]),
        ]
        return Starlette(routes=routes)


class _A2AError(Exception):
    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


# ---------------------------------------------------------------------------
# Public ``serve()`` entry point
# ---------------------------------------------------------------------------

async def serve(
    card: AgentCard,
    options: ClaudeAgentOptions | None = None,
    *,
    host: str = "0.0.0.0",
    port: int = 10000,
    task_store: TaskStore | None = None,
    log_level: str = "info",
) -> None:
    """Start an A2A-compliant HTTP server for a Claude Agent SDK agent.

    This is the **one-liner entry point** that replaces the NAT boilerplate::

        from claude_agent_sdk.a2a import serve, AgentCard

        card = AgentCard(name="My Agent", description="Does cool stuff")
        options = ClaudeAgentOptions(tools=["Bash"], ...)
        await serve(card=card, options=options, port=10003)

    Parameters
    ----------
    card:
        Agent card served at ``/.well-known/agent.json``.
    options:
        Claude Agent SDK options forwarded to every query.
    host:
        Bind address.
    port:
        Bind port.
    task_store:
        Pluggable task backend (defaults to in-memory).
    log_level:
        Uvicorn log level.
    """
    import uvicorn

    if not card.url:
        card.url = f"http://{host}:{port}"

    server = A2AServer(card=card, options=options, task_store=task_store)
    app = server.build_app()

    config = uvicorn.Config(app, host=host, port=port, log_level=log_level)
    uvi = uvicorn.Server(config)
    logger.info("A2A server starting on %s:%d", host, port)
    await uvi.serve()
