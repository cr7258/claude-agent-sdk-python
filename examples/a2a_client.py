"""Example: Call a remote A2A agent from Python.

Prerequisites: Start an A2A server first (e.g. ``python examples/a2a_server.py``).

Usage::

    python examples/a2a_client.py
"""

import asyncio

from claude_agent_sdk.a2a import A2AClient


async def main() -> None:
    client = A2AClient("http://localhost:10003")

    # 1. Discover the agent
    card = await client.discover()
    print(f"Agent: {card.name}")
    print(f"Description: {card.description}")
    print(f"Skills: {[s.name for s in card.skills]}")
    print(f"Streaming: {card.capabilities.streaming}")
    print()

    # 2. Send a synchronous task
    print("--- Sending task (sync) ---")
    task = await client.send_task("Write a Python function that reverses a string")
    print(f"Task ID: {task.id}")
    print(f"State: {task.status.state.value}")
    if task.status.message:
        for part in task.status.message.parts:
            if hasattr(part, "text"):
                print(f"Response:\n{part.text}")
    print()

    # 3. Send a streaming task
    print("--- Sending task (streaming) ---")
    async for update in client.send_task_streaming("Explain what asyncio is in 3 sentences"):
        state = update.status.state.value
        print(f"  [{state}]", end="")
        if update.status.message:
            for part in update.status.message.parts:
                if hasattr(part, "text"):
                    print(f" {part.text[:80]}...")
                    break
            else:
                print()
        else:
            print()


if __name__ == "__main__":
    asyncio.run(main())
