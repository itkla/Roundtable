"""Ollama provider for local model inference on macOS/Linux."""

from typing import List, Dict, Any, Optional
import aiohttp

from roundtable.providers.base import BaseLLMProvider, Message, LLMResponse
from roundtable.utils.retry import with_retry


class OllamaProvider(BaseLLMProvider):
    """Provider for running local models using Ollama."""

    def __init__(
        self,
        model_name: str,
        config: Optional[Dict[str, Any]] = None,
        base_url: str = "http://localhost:11434",
    ):
        super().__init__(model_name, config)
        self.base_url = base_url.rstrip("/")

    def _messages_to_prompt(self, messages: List[Message]) -> List[Dict[str, str]]:
        """Convert messages to Ollama format."""
        ollama_messages = []
        for msg in messages:
            ollama_messages.append({"role": msg.role, "content": msg.content})
        return ollama_messages

    @with_retry(max_retries=3, initial_delay=1.0, max_delay=10.0)
    async def generate(
        self,
        messages: List[Message],
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        **kwargs,
    ) -> LLMResponse:
        """Generate a response using Ollama."""
        ollama_messages = self._messages_to_prompt(messages)

        payload = {
            "model": self.model_name,
            "messages": ollama_messages,
            "stream": False,
            "options": {
                "temperature": temperature,
            },
        }

        if max_tokens:
            payload["options"]["num_predict"] = max_tokens

        # Add tools if provided
        if tools:
            payload["tools"] = tools

        async with aiohttp.ClientSession() as session:
            async with session.post(
                f"{self.base_url}/api/chat",
                json=payload,
                timeout=aiohttp.ClientTimeout(total=300),
            ) as response:
                response.raise_for_status()
                data = await response.json()

        # Extract tool calls if present
        tool_calls = None
        if "message" in data and "tool_calls" in data["message"]:
            tool_calls = [
                {
                    "id": f"call_{i}",
                    "type": "function",
                    "function": {
                        "name": tool_call["function"]["name"],
                        "arguments": str(tool_call["function"]["arguments"]),
                    },
                }
                for i, tool_call in enumerate(data["message"]["tool_calls"])
            ]

        return LLMResponse(
            content=data["message"]["content"],
            model=self.model_name,
            provider="Ollama",
            tool_calls=tool_calls,
            metadata={
                "total_duration": data.get("total_duration"),
                "load_duration": data.get("load_duration"),
                "prompt_eval_count": data.get("prompt_eval_count"),
                "eval_count": data.get("eval_count"),
            },
        )

    async def health_check(self) -> bool:
        """Check if Ollama server is accessible."""
        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(
                    f"{self.base_url}/api/tags",
                    timeout=aiohttp.ClientTimeout(total=5),
                ) as response:
                    if response.status == 200:
                        data = await response.json()
                        # Check if our model is available
                        models = [m["name"] for m in data.get("models", [])]
                        return any(self.model_name in m for m in models)
            return False
        except Exception:
            return False

    def get_provider_name(self) -> str:
        return f"Ollama ({self.model_name})"
