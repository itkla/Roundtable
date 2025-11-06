"""OpenRouter API provider."""

from typing import List, Dict, Any, Optional
import logging
from openai import AsyncOpenAI

from roundtable.providers.base import BaseLLMProvider, Message, LLMResponse
from roundtable.utils.retry import with_retry, is_infrastructure_or_rate_limit_error, retry_async

logger = logging.getLogger(__name__)


class InfrastructureError(Exception):
    """Custom exception for infrastructure/rate-limit errors that should trigger paid fallback."""

    pass


class ToolsNotSupportedError(Exception):
    """Custom exception for tools not supported errors (e.g., in streaming mode)."""

    pass


class OpenRouterProvider(BaseLLMProvider):
    """Provider for OpenRouter API models.

    Features automatic fallback from free tier to paid tier when free models fail.
    """

    def __init__(
        self,
        model_name: str = "anthropic/claude-3.5-sonnet",
        api_key: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None,
        use_fallback: bool = True,
        require_parameters: bool = False,
        timeout: Optional[float] = None,
        auto_fallback_to_paid: bool = True,
    ):
        super().__init__(model_name, config)
        # OpenRouter uses OpenAI-compatible API
        self.client = AsyncOpenAI(
            api_key=api_key,
            base_url="https://openrouter.ai/api/v1",
            timeout=timeout if timeout else 120.0,  # Default 2 minutes
        )
        self.use_fallback = use_fallback
        self.require_parameters = require_parameters
        self.auto_fallback_to_paid = auto_fallback_to_paid
        self._is_free_model = ":free" in model_name.lower()
        # Store the paid version of the model name (without :free suffix)
        self._paid_model_name = (
            model_name.replace(":free", "") if self._is_free_model else model_name
        )

    async def generate(
        self,
        messages: List[Message],
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        **kwargs,
    ) -> LLMResponse:
        """Generate a response using OpenRouter API.

        Smart fallback strategy:
        1. For 502/429 errors on free models: Immediately retry with paid credits
        2. For other errors on free models: Normal retry, then paid fallback
        3. If paid tier also fails: Raise error to trigger model fallback
        4. For tools not supported errors: Retry without tools
        """
        # Try with free tier first (if applicable)
        try:
            return await self._generate_internal(
                messages, temperature, max_tokens, tools, force_paid=False, **kwargs
            )
        except ToolsNotSupportedError as e:
            # Tools not supported (e.g., streaming mode): retry without tools
            if tools:
                logger.warning(
                    f"Model {self.model_name} doesn't support tools in current mode. "
                    f"Retrying without tools..."
                )
                try:
                    return await self._generate_internal(
                        messages, temperature, max_tokens, tools=None, force_paid=False, **kwargs
                    )
                except Exception as no_tools_error:
                    logger.error(f"Failed even without tools: {str(no_tools_error)}")
                    raise no_tools_error
            else:
                raise Exception(str(e))
        except InfrastructureError as e:
            # Infrastructure/rate-limit error: immediately try paid tier (no retries)
            if self._is_free_model and self.auto_fallback_to_paid and not self.require_parameters:
                logger.warning(
                    f"Free model {self.model_name} hit infrastructure/rate-limit issue. "
                    f"Immediately retrying with paid credits..."
                )
                try:
                    # Retry paid tier with exponential backoff (max 5 retries, up to 60s delay)
                    return await retry_async(
                        self._generate_internal,
                        messages,
                        temperature,
                        max_tokens,
                        tools,
                        force_paid=True,
                        max_retries=5,
                        initial_delay=2.0,
                        max_delay=60.0,
                        **kwargs,
                    )
                except Exception as paid_error:
                    logger.error(
                        f"Paid tier failed after retries for {self._paid_model_name}: {str(paid_error)}. "
                        f"Will now try fallback models."
                    )
                    raise paid_error
            else:
                # Not a free model or auto-fallback disabled
                raise Exception(str(e))  # Convert back to regular exception
        except Exception as e:
            # Other errors: retries already happened in _generate_internal
            if self._is_free_model and self.auto_fallback_to_paid and not self.require_parameters:
                logger.warning(
                    f"Free model {self.model_name} failed after retries: {str(e)}. "
                    f"Retrying with paid credits..."
                )
                try:
                    # Retry paid tier with exponential backoff (max 5 retries, up to 60s delay)
                    return await retry_async(
                        self._generate_internal,
                        messages,
                        temperature,
                        max_tokens,
                        tools,
                        force_paid=True,
                        max_retries=5,
                        initial_delay=2.0,
                        max_delay=60.0,
                        **kwargs,
                    )
                except Exception as paid_error:
                    logger.error(
                        f"Paid tier failed after retries for {self._paid_model_name}: {str(paid_error)}. "
                        f"Will now try fallback models."
                    )
                    raise paid_error
            else:
                raise e

    @with_retry(
        max_retries=3,
        initial_delay=1.0,
        max_delay=10.0,
        never_retry_on=[InfrastructureError, ToolsNotSupportedError],
    )
    async def _generate_internal(
        self,
        messages: List[Message],
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        force_paid: bool = False,
        **kwargs,
    ) -> LLMResponse:
        """Internal generate method with retry logic.

        Raises InfrastructureError for 502/429 to bypass retries and trigger immediate paid fallback.
        """
        try:
            # Convert to OpenAI message format
            openrouter_messages = [{"role": msg.role, "content": msg.content} for msg in messages]

            # Use paid model name (without :free) when forcing paid tier
            model_to_use = (
                self._paid_model_name
                if (force_paid or self.require_parameters)
                else self.model_name
            )

            # Prepare API call parameters
            api_params = {
                "model": model_to_use,
                "messages": openrouter_messages,
                "temperature": temperature,
                **kwargs,
            }

            if max_tokens:
                api_params["max_tokens"] = max_tokens

            # Add tools if provided
            if tools:
                api_params["tools"] = tools
                api_params["tool_choice"] = "auto"

            # Add OpenRouter-specific parameters via extra_body
            provider_preferences = {}

            if not self.use_fallback:
                # Disable fallback routing: use only the specified model
                provider_preferences["allow_fallbacks"] = False

            # Force paid tier if explicitly requested OR if this is a fallback attempt
            if self.require_parameters or force_paid:
                provider_preferences["require_parameters"] = True
                if force_paid:
                    logger.info(f"Using paid credits for {model_to_use} (was {self.model_name})")

            if provider_preferences:
                api_params["extra_body"] = {"provider": provider_preferences}

            response = await self.client.chat.completions.create(**api_params)

            # Extract tool calls if present
            tool_calls = None
            message = response.choices[0].message

            if hasattr(message, "tool_calls") and message.tool_calls:
                tool_calls = [
                    {"id": tc.id, "name": tc.function.name, "arguments": tc.function.arguments}
                    for tc in message.tool_calls
                ]

            return LLMResponse(
                content=message.content or "",
                model=model_to_use,  # Return actual model used (not the :free version)
                provider="OpenRouter" + (" (paid)" if force_paid else ""),
                tool_calls=tool_calls,
                metadata={
                    "finish_reason": response.choices[0].finish_reason,
                    "usage": response.usage.model_dump() if response.usage else {},
                    "used_paid_tier": force_paid or self.require_parameters,
                    "original_model": self.model_name,  # Track original free model name
                },
            )
            logger.info(f"  Finish Reason: {response.choices[0].finish_reason}")
            logger.info(f"  Full Message Object: {message}")

            if hasattr(message, "tool_calls") and message.tool_calls:
                tool_calls = [
                    {"id": tc.id, "name": tc.function.name, "arguments": tc.function.arguments}
                    for tc in message.tool_calls
                ]
                logger.info(f"Tool calls found: {len(tool_calls)} calls")

            return LLMResponse(
                content=message.content or "",
                model=model_to_use,  # Return actual model used (not the :free version)
                provider="OpenRouter" + (" (paid)" if force_paid else ""),
                tool_calls=tool_calls,
                metadata={
                    "finish_reason": response.choices[0].finish_reason,
                    "usage": response.usage.model_dump() if response.usage else {},
                    "used_paid_tier": force_paid or self.require_parameters,
                    "original_model": self.model_name,  # Track original free model name
                },
            )
        except Exception as e:
            # Check if this is a tools not supported error
            error_msg = str(e).lower()
            if "tools are not supported" in error_msg or "streaming mode" in error_msg:
                logger.info(f"Detected tools not supported error for {self.model_name}: {str(e)}")
                raise ToolsNotSupportedError(str(e))

            # Check if this is an infrastructure/rate-limit error (502, 429)
            if (
                not force_paid
                and self._is_free_model
                and self.auto_fallback_to_paid
                and is_infrastructure_or_rate_limit_error(e)
            ):
                # Raise special exception to bypass retry logic
                logger.info(
                    f"Detected infrastructure/rate-limit error for {self.model_name}: {str(e)}"
                )
                raise InfrastructureError(str(e))
            else:
                # Regular error: let retry logic handle it
                raise

    async def health_check(self) -> bool:
        """Check if OpenRouter API is accessible."""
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
        return f"OpenRouter ({self.model_name})"
