"""Example: Expose a Claude Agent SDK agent as an A2A server.

Install dependencies::

    pip install claude-agent-sdk[a2a]

Start the server::

    python examples/a2a_server.py

The agent is now discoverable at::

    GET  http://localhost:10003/.well-known/agent.json

And accepts A2A tasks at::

    POST http://localhost:10003/

Test with curl::

    # Discover
    curl http://localhost:10003/.well-known/agent.json

    # Send a task
    curl -X POST http://localhost:10003/ \\
      -H "Content-Type: application/json" \\
      -d '{
        "jsonrpc": "2.0",
        "id": "1",
        "method": "tasks/send",
        "params": {
          "id": "task-1",
          "message": {
            "role": "user",
            "parts": [{"type": "text", "text": "What is 2 + 2?"}]
          }
        }
      }'
"""

import asyncio

from claude_agent_sdk import ClaudeAgentOptions
from claude_agent_sdk.a2a import AgentCard, AgentSkill, serve


async def main() -> None:
    card = AgentCard(
        name="Code Assistant",
        description="A coding assistant powered by Claude Agent SDK",
        skills=[
            AgentSkill(
                id="code-analysis",
                name="Code Analysis",
                description="Analyze code structure and suggest improvements",
            ),
            AgentSkill(
                id="code-generation",
                name="Code Generation",
                description="Generate code from natural language descriptions",
            ),
        ],
    )

    options = ClaudeAgentOptions(
        system_prompt="You are a helpful coding assistant.",
        permission_mode="bypassPermissions",
        max_turns=10,
    )

    await serve(card=card, options=options, port=10003)


if __name__ == "__main__":
    asyncio.run(main())
