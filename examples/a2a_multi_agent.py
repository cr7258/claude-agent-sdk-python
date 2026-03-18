"""Example: Multi-agent orchestration using A2A tool bridge.

This shows how one Claude agent can call another A2A agent as a tool,
completely replacing the NAT boilerplate pattern.

Prerequisites:
    # Terminal 1: Start the helper agent
    python examples/a2a_server.py

    # Terminal 2: Run this orchestrator
    python examples/a2a_multi_agent.py
"""

import asyncio

from claude_agent_sdk import ClaudeAgentOptions, query
from claude_agent_sdk.a2a import create_a2a_tool


async def main() -> None:
    # Wrap a remote A2A agent as an MCP tool
    helper_tool = create_a2a_tool(
        name="code_assistant",
        url="http://localhost:10003",
        description="A remote code analysis agent. Send it code questions.",
        timeout=120.0,
    )

    # The orchestrator agent can now call the helper as a regular tool
    options = ClaudeAgentOptions(
        system_prompt=(
            "You are an orchestrator agent. When the user asks about code, "
            "delegate to the code_assistant tool. Summarize its response."
        ),
        mcp_servers={"helper": helper_tool},
        allowed_tools=["code_assistant"],
        permission_mode="bypassPermissions",
        max_turns=5,
    )

    prompt = "Ask the code assistant to explain Python decorators in simple terms."

    print(f"Prompt: {prompt}\n")
    print("--- Orchestrator running ---")

    from claude_agent_sdk import AssistantMessage, ResultMessage, TextBlock

    async for message in query(prompt=prompt, options=options):
        if isinstance(message, AssistantMessage):
            for block in message.content:
                if isinstance(block, TextBlock):
                    print(block.text)
        elif isinstance(message, ResultMessage):
            print(f"\n--- Done (cost: ${message.total_cost_usd or 0:.4f}) ---")


if __name__ == "__main__":
    asyncio.run(main())
