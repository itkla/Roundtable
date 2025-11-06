"""vLLM provider for local model inference."""

import asyncio
from typing import List, Dict, Any, Optional
from vllm import AsyncLLMEngine, AsyncEngineArgs, SamplingParams
from vllm.utils import random_uuid

from roundtable.providers.base import BaseLLMProvider, Message, LLMResponse


class VLLMProvider(BaseLLMProvider):
    """Provider for running local models using vLLM."""

    def __init__(
        self,
        model_name: str,
        config: Optional[Dict[str, Any]] = None,
        tensor_parallel_size: int = 1,
        gpu_memory_utilization: float = 0.9,
        **engine_kwargs,
    ):
        super().__init__(model_name, config)

        # Configure vLLM engine
        engine_args = AsyncEngineArgs(
            model=model_name,
            tensor_parallel_size=tensor_parallel_size,
            gpu_memory_utilization=gpu_memory_utilization,
            **engine_kwargs,
        )

        self.engine: Optional[AsyncLLMEngine] = None
        self.engine_args = engine_args
        self._initialized = False

    async def _initialize(self):
        """Initialize the vLLM engine lazily."""
        if not self._initialized:
            self.engine = AsyncLLMEngine.from_engine_args(self.engine_args)
            self._initialized = True

    def _messages_to_prompt(self, messages: List[Message]) -> str:
        """Convert messages to a prompt string."""
        # Basic chat template
        prompt_parts = []
        for msg in messages:
            if msg.role == "system":
                prompt_parts.append(f"System: {msg.content}")
            elif msg.role == "user":
                prompt_parts.append(f"User: {msg.content}")
            elif msg.role == "assistant":
                prompt_parts.append(f"Assistant: {msg.content}")

        prompt_parts.append("Assistant:")
        return "\n\n".join(prompt_parts)

    async def generate(
        self,
        messages: List[Message],
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        **kwargs,
    ) -> LLMResponse:
        """Generate a response using vLLM."""
        await self._initialize()

        prompt = self._messages_to_prompt(messages)

        # Configure sampling parameters
        sampling_params = SamplingParams(
            temperature=temperature,
            max_tokens=max_tokens or 2048,
            top_p=kwargs.get("top_p", 0.95),
            top_k=kwargs.get("top_k", 50),
        )

        # Generate
        request_id = random_uuid()
        results_generator = self.engine.generate(prompt, sampling_params, request_id)

        # Get final output
        final_output = None
        async for request_output in results_generator:
            final_output = request_output

        if final_output is None:
            raise RuntimeError("No output generated from vLLM engine")

        generated_text = final_output.outputs[0].text

        return LLMResponse(
            content=generated_text.strip(),
            model=self.model_name,
            provider="vLLM",
            metadata={
                "finish_reason": final_output.outputs[0].finish_reason,
                "tokens_generated": len(final_output.outputs[0].token_ids),
            },
        )

    async def health_check(self) -> bool:
        """Check if vLLM engine is healthy."""
        try:
            await self._initialize()
            return self.engine is not None
        except Exception:
            return False

    def get_provider_name(self) -> str:
        return f"vLLM ({self.model_name})"
