"""Anthropic API provider."""

import json
from typing import List, Dict, Any, Optional
from anthropic import AsyncAnthropic

from roundtable.providers.base import BaseLLMProvider, Message, LLMResponse
from roundtable.utils.retry import with_retry


class AnthropicProvider(BaseLLMProvider):
    """Provider for Anthropic Claude models."""

    def __init__(
        self,
        model_name: str = "claude-3-5-sonnet-20241022",
        api_key: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(model_name, config)
        self.client = AsyncAnthropic(api_key=api_key)

    @with_retry(max_retries=3, initial_delay=1.0, max_delay=10.0)
    async def generate(
        self,
        messages: List[Message],
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        **kwargs,
    ) -> LLMResponse:
        """Generate a response using Anthropic API."""
        # Extract system message if present
        system_message = None
        anthropic_messages = []

        for msg in messages:
            if msg.role == "system":
                system_message = msg.content
            else:
                anthropic_messages.append({"role": msg.role, "content": msg.content})

        # Prepare API parameters
        api_params = {
            "model": self.model_name,
            "messages": anthropic_messages,
            "system": system_message,
            "temperature": temperature,
            "max_tokens": max_tokens or 4096,
        }

        # Add tools if provided
        if tools:
            api_params["tools"] = tools

        response = await self.client.messages.create(**api_params, **kwargs)

        # Extract tool calls if present
        tool_calls = None
        content = ""
        for block in response.content:
            if block.type == "text":
                content = block.text
            elif block.type == "tool_use":
                if tool_calls is None:
                    tool_calls = []
                tool_calls.append(
                    {
                        "id": block.id,
                        "type": "function",
                        "function": {
                            "name": block.name,
                            "arguments": json.dumps(block.input)
                            if isinstance(block.input, dict)
                            else str(block.input),
                        },
                    }
                )

        return LLMResponse(
            content=content,
            model=self.model_name,
            provider="Anthropic",
            tool_calls=tool_calls,
            metadata={
                "stop_reason": response.stop_reason,
                "usage": {
                    "input_tokens": response.usage.input_tokens,
                    "output_tokens": response.usage.output_tokens,
                },
            },
        )

    async def health_check(self) -> bool:
        """Check if Anthropic API is accessible."""
        try:
            # Simple test with minimal tokens
            test_response = await self.client.messages.create(
                model=self.model_name, messages=[{"role": "user", "content": "Hi"}], max_tokens=5
            )
            return test_response is not None
        except Exception:
            return False

    def get_provider_name(self) -> str:
        return f"Anthropic ({self.model_name})"
