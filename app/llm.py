"""Minimal chat interface used by the agent, plus the OpenAI implementation."""

from dataclasses import dataclass, field
from typing import Protocol

from openai import OpenAI


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str  # JSON string, exactly as the model produced it


@dataclass
class AssistantTurn:
    content: str | None
    tool_calls: list[ToolCall] = field(default_factory=list)

    def to_message(self) -> dict:
        """The assistant message to append to the conversation history."""
        message: dict = {"role": "assistant", "content": self.content}
        if self.tool_calls:
            message["tool_calls"] = [
                {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments}}
                for c in self.tool_calls
            ]
        return message


class ChatClient(Protocol):
    def chat(self, messages: list[dict], tools: list[dict]) -> AssistantTurn: ...


class OpenAIChatClient:
    def __init__(self, client: OpenAI, model: str):
        self._client = client
        self._model = model

    def chat(self, messages: list[dict], tools: list[dict]) -> AssistantTurn:
        response = self._client.chat.completions.create(
            model=self._model,
            messages=messages,
            tools=tools,
            tool_choice="auto",
            temperature=0,
        )
        message = response.choices[0].message
        return AssistantTurn(
            content=message.content,
            tool_calls=[
                ToolCall(id=c.id, name=c.function.name, arguments=c.function.arguments)
                for c in (message.tool_calls or [])
            ],
        )
