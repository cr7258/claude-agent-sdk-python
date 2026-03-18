"""Bridge remote A2A agents into Claude SDK as MCP tools.

Allows Claude to call a remote A2A agent as if it were a local MCP tool::

    from claude_agent_sdk.a2a import create_a2a_tool

    context_tool = create_a2a_tool("context_agent", "http://localhost:10001")
    options = ClaudeAgentOptions(
        mcp_servers={"context": context_tool},
        allowed_tools=["context_agent"],
    )
"""

from __future__ import annotations

from typing import Any

from .client import A2AClient
from .types import TextPart


def create_a2a_tool(
    name: str,
    url: str,
    *,
    description: str | None = None,
    timeout: float = 120.0,
    headers: dict[str, str] | None = None,
) -> Any:
    """Wrap a remote A2A agent as an SDK MCP server config.

    The returned config can be passed directly to
    ``ClaudeAgentOptions.mcp_servers``::

        options = ClaudeAgentOptions(
            mcp_servers={"my_agent": create_a2a_tool("my_agent", "http://...")},
            allowed_tools=["my_agent"],
        )

    Parameters
    ----------
    name:
        Tool name Claude will use to invoke this agent.
    url:
        Base URL of the remote A2A agent.
    description:
        Tool description. If *None*, auto-fetched from the agent card
        during the first invocation.
    timeout:
        HTTP request timeout in seconds.
    headers:
        Extra HTTP headers (e.g. auth tokens).
    """
    from .. import SdkMcpTool, create_sdk_mcp_server

    client = A2AClient(url, timeout=timeout, headers=headers)
    resolved_description = description or f"Remote A2A agent at {url}"

    async def _call_agent(args: dict[str, Any]) -> dict[str, Any]:
        query = args.get("query", args.get("message", args.get("input", "")))
        if not query:
            query = str(args)

        task = await client.send_task(str(query))

        response_text = _extract_text(task)
        return {
            "content": [{"type": "text", "text": response_text}],
        }

    tool = SdkMcpTool(
        name=name,
        description=resolved_description,
        input_schema={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The query or message to send to the remote agent",
                },
            },
            "required": ["query"],
        },
        handler=_call_agent,
    )

    return create_sdk_mcp_server(name=f"a2a-{name}", tools=[tool])


def _extract_text(task: Any) -> str:
    """Extract the final text response from an A2A task."""
    if task.status.message:
        for part in task.status.message.parts:
            if isinstance(part, TextPart):
                return part.text

    for msg in reversed(task.history):
        if msg.role == "agent":
            for part in msg.parts:
                if isinstance(part, TextPart):
                    return part.text

    return "No response from remote agent."
