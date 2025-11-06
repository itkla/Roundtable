"""Groq API provider."""

from typing import List, Dict, Any, Optional
from openai import AsyncOpenAI

from roundtable.providers.base import BaseLLMProvider, Message, LLMResponse
from roundtable.utils.retry import with_retry


class GroqProvider(BaseLLMProvider):
    """Provider for Groq API models."""

    def __init__(
        self,
        model_name: str = "llama-3.3-70b-versatile",
        api_key: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(model_name, config)
        self.client = AsyncOpenAI(api_key=api_key, base_url="https://api.groq.com/openai/v1")

    @with_retry(max_retries=3, initial_delay=1.0, max_delay=10.0)
    async def generate(
        self,
        messages: List[Message],
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        **kwargs,
    ) -> LLMResponse:
        """Generate a response using Groq API."""
        # Convert to OpenAI message format
        groq_messages = [{"role": msg.role, "content": msg.content} for msg in messages]

        # Prepare API parameters
        api_params = {
            "model": self.model_name,
            "messages": groq_messages,
            "temperature": temperature,
        }

        if max_tokens:
            api_params["max_tokens"] = max_tokens

        # Add tools if provided
        if tools:
            api_params["tools"] = tools
            api_params["tool_choice"] = "auto"

        response = await self.client.chat.completions.create(**api_params, **kwargs)

        # Extract tool calls if present
        tool_calls = None
        if (
            hasattr(response.choices[0].message, "tool_calls")
            and response.choices[0].message.tool_calls
        ):
            tool_calls = [
                {
                    "id": tool_call.id,
                    "type": tool_call.type,
                    "function": {
                        "name": tool_call.function.name,
                        "arguments": tool_call.function.arguments,
                    },
                }
                for tool_call in response.choices[0].message.tool_calls
            ]

        return LLMResponse(
            content=response.choices[0].message.content or "",
            model=self.model_name,
            provider="Groq",
            tool_calls=tool_calls,
            metadata={
                "finish_reason": response.choices[0].finish_reason,
                "usage": response.usage.model_dump() if response.usage else {},
            },
        )

    async def health_check(self) -> bool:
        """Check if Groq API is accessible."""
        try:
            # Simple test with minimal tokens
            await self.client.chat.completions.create(
                model=self.model_name,
                messages=[{"role": "user", "content": "test"}],
                max_tokens=1,
            )
            return True
        except Exception:
            return False

    def get_provider_name(self) -> str:
        return f"Groq ({self.model_name})"
