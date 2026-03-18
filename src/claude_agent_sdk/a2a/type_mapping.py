"""Bidirectional mapping between A2A wire types and Claude SDK types."""

from __future__ import annotations

from typing import Any

from ..types import (
    AssistantMessage,
    ContentBlock,
    ResultMessage,
    TextBlock,
    ToolResultBlock,
    ToolUseBlock,
)
from .types import A2AMessage, Artifact, DataPart, Part, TextPart


# ---------------------------------------------------------------------------
# A2A → SDK
# ---------------------------------------------------------------------------

def a2a_message_to_prompt(msg: A2AMessage) -> str:
    """Flatten an A2A user message into a plain-text prompt for ``query()``."""
    parts: list[str] = []
    for part in msg.parts:
        if isinstance(part, TextPart):
            parts.append(part.text)
        elif isinstance(part, DataPart):
            import json
            parts.append(json.dumps(part.data))
    return "\n".join(parts)


def parts_from_dict(raw_parts: list[dict[str, Any]]) -> list[Part]:
    """Parse a list of raw part dicts into typed Part objects."""
    result: list[Part] = []
    for p in raw_parts:
        ptype = p.get("type", "text")
        if ptype == "text":
            result.append(TextPart(text=p.get("text", "")))
        elif ptype == "data":
            result.append(DataPart(data=p.get("data", {})))
        else:
            result.append(TextPart(text=str(p)))
    return result


def a2a_message_from_dict(raw: dict[str, Any]) -> A2AMessage:
    """Deserialize a raw dict into an :class:`A2AMessage`."""
    return A2AMessage(
        role=raw.get("role", "user"),
        parts=parts_from_dict(raw.get("parts", [])),
        metadata=raw.get("metadata"),
    )


# ---------------------------------------------------------------------------
# SDK → A2A
# ---------------------------------------------------------------------------

def _content_block_to_text(block: ContentBlock) -> str | None:
    """Extract display text from a single SDK content block."""
    if isinstance(block, TextBlock):
        return block.text
    if isinstance(block, ToolUseBlock):
        return f"[Tool: {block.name}]"
    if isinstance(block, ToolResultBlock):
        if isinstance(block.content, str):
            return block.content
    return None


def sdk_messages_to_a2a(
    messages: list[AssistantMessage | ResultMessage],
) -> tuple[A2AMessage | None, list[Artifact]]:
    """Convert a sequence of SDK messages into an A2A agent message + artifacts.

    Returns ``(message, artifacts)`` where *message* contains the concatenated
    text response and *artifacts* contains any structured data.
    """
    text_parts: list[str] = []
    artifacts: list[Artifact] = []

    for msg in messages:
        if isinstance(msg, AssistantMessage):
            for block in msg.content:
                txt = _content_block_to_text(block)
                if txt:
                    text_parts.append(txt)
        elif isinstance(msg, ResultMessage):
            if msg.result:
                text_parts.append(msg.result)

    if not text_parts:
        return None, artifacts

    response_text = "\n".join(text_parts)
    a2a_msg = A2AMessage(
        role="agent",
        parts=[TextPart(text=response_text)],
    )
    return a2a_msg, artifacts


def sdk_message_to_a2a_part(msg: AssistantMessage) -> TextPart | None:
    """Convert a single SDK AssistantMessage to an A2A TextPart (for streaming)."""
    parts: list[str] = []
    for block in msg.content:
        txt = _content_block_to_text(block)
        if txt:
            parts.append(txt)
    if parts:
        return TextPart(text="\n".join(parts))
    return None
