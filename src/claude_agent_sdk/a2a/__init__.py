"""A2A (Agent-to-Agent) protocol support for Claude Agent SDK.

Install with::

    pip install claude-agent-sdk[a2a]

Quick start — expose an agent as an A2A server::

    import asyncio
    from claude_agent_sdk import ClaudeAgentOptions
    from claude_agent_sdk.a2a import serve, AgentCard

    card = AgentCard(name="My Agent", description="Analyzes code")
    options = ClaudeAgentOptions(tools=["Bash", "Read"])

    asyncio.run(serve(card=card, options=options, port=10003))

Quick start — call a remote A2A agent::

    from claude_agent_sdk.a2a import A2AClient

    client = A2AClient("http://localhost:10003")
    card = await client.discover()
    task = await client.send_task("Analyze this test failure")

Quick start — use a remote agent as an MCP tool::

    from claude_agent_sdk.a2a import create_a2a_tool

    tool = create_a2a_tool("helper", "http://localhost:10003")
    options = ClaudeAgentOptions(mcp_servers={"helper": tool})
"""

from .client import A2AClient, A2AClientError
from .server import A2AServer, serve
from .task_store import InMemoryTaskStore, TaskStore
from .tools import create_a2a_tool
from .types import (
    A2AMessage,
    AgentCapabilities,
    AgentCard,
    AgentSkill,
    Artifact,
    DataPart,
    FilePart,
    Part,
    Task,
    TaskState,
    TaskStatus,
    TextPart,
)

__all__ = [
    # Server
    "serve",
    "A2AServer",
    # Client
    "A2AClient",
    "A2AClientError",
    # Tool bridge
    "create_a2a_tool",
    # Task store
    "TaskStore",
    "InMemoryTaskStore",
    # Types — Agent Card
    "AgentCard",
    "AgentSkill",
    "AgentCapabilities",
    # Types — Task
    "Task",
    "TaskState",
    "TaskStatus",
    # Types — Message / Part
    "A2AMessage",
    "Part",
    "TextPart",
    "FilePart",
    "DataPart",
    "Artifact",
]
