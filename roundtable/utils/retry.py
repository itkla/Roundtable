"""Retry utilities with exponential backoff for handling transient errors."""

import asyncio
import logging
from typing import TypeVar, Callable, Optional, List, Type, Any, Coroutine
from functools import wraps

logger = logging.getLogger(__name__)

T = TypeVar("T")


def is_transient_error(error: Exception) -> bool:
    """
    Determine if an error is likely transient and worth retrying.

    Args:
        error: The exception to check

    Returns:
        True if the error is likely transient
    """
    error_str = str(error).lower()
    error_type = type(error).__name__

    # Common transient error patterns
    transient_patterns = [
        "timeout",
        "timed out",
        "rate limit",
        "429",
        "503",
        "502",
        "500",
        "connection",
        "network",
        "temporary",
        "unavailable",
        "overloaded",
        "too many requests",
        "throttle",
        "try again",
    ]

    # Check error message
    for pattern in transient_patterns:
        if pattern in error_str:
            return True

    # Check specific exception types
    transient_types = [
        "TimeoutError",
        "ConnectionError",
        "ConnectionResetError",
        "ConnectionRefusedError",
        "ConnectionAbortedError",
    ]

    if error_type in transient_types:
        return True

    return False


def is_infrastructure_or_rate_limit_error(error: Exception) -> bool:
    """
    Determine if an error is specifically due to infrastructure issues or rate limiting.

    These errors (502, 429) indicate the free tier is unavailable/overloaded,
    and should trigger immediate paid tier fallback for OpenRouter free models.

    Args:
        error: The exception to check

    Returns:
        True if the error is 502 (no infrastructure) or 429 (rate limit)
    """
    error_str = str(error).lower()

    # Check for specific error codes/patterns
    infrastructure_patterns = [
        "502",  # Bad Gateway
        "429",  # Too Many Requests
        "rate limit",
        "too many requests",
        "no available providers",
        "no providers available",
    ]

    for pattern in infrastructure_patterns:
        if pattern in error_str:
            return True

    return False


def with_retry(
    max_retries: int = 3,
    initial_delay: float = 1.0,
    max_delay: float = 60.0,
    exponential_base: float = 2.0,
    jitter: bool = True,
    retry_on: Optional[List[Type[Exception]]] = None,
    never_retry_on: Optional[List[Type[Exception]]] = None,
):
    """
    Decorator that adds exponential backoff retry logic to async functions.

    Args:
        max_retries: Maximum number of retry attempts (default: 3)
        initial_delay: Initial delay in seconds before first retry (default: 1.0)
        max_delay: Maximum delay in seconds between retries (default: 60.0)
        exponential_base: Base for exponential backoff calculation (default: 2.0)
        jitter: Whether to add random jitter to delays (default: True)
        retry_on: Optional list of specific exception types to retry on.
                 If None, retries on all transient errors.
        never_retry_on: Optional list of exception types to never retry on.
                       These exceptions are immediately raised.

    Example:
        @with_retry(max_retries=3, initial_delay=1.0)
        async def fetch_data():
            # Your code here
            pass
    """

    def decorator(
        func: Callable[..., Coroutine[Any, Any, T]],
    ) -> Callable[..., Coroutine[Any, Any, T]]:
        @wraps(func)
        async def wrapper(*args: Any, **kwargs: Any) -> T:
            last_exception = None
            delay = initial_delay

            for attempt in range(max_retries + 1):
                try:
                    return await func(*args, **kwargs)
                except Exception as e:
                    last_exception = e

                    # Check if this exception should never be retried
                    if never_retry_on is not None and isinstance(e, tuple(never_retry_on)):
                        raise

                    # Check if we should retry this error
                    should_retry = False

                    if retry_on is not None:
                        # Retry only on specific exception types
                        should_retry = isinstance(e, tuple(retry_on))
                    else:
                        # Retry on transient errors
                        should_retry = is_transient_error(e)

                    # Don't retry on last attempt or non-transient errors
                    if attempt >= max_retries or not should_retry:
                        raise

                    # Calculate delay with exponential backoff
                    current_delay = min(delay, max_delay)

                    # Add jitter to prevent thundering herd
                    if jitter:
                        import random

                        current_delay = current_delay * (0.5 + random.random())

                    logger.warning(
                        f"Attempt {attempt + 1}/{max_retries + 1} failed: {e}. "
                        f"Retrying in {current_delay:.2f}s..."
                    )

                    await asyncio.sleep(current_delay)

                    # Increase delay for next retry
                    delay *= exponential_base

            # This should never be reached, but just in case
            raise RuntimeError("Retry loop completed without success or exception")

        return wrapper

    return decorator


async def retry_async(
    func: Callable[..., Coroutine[Any, Any, T]],
    *args: Any,
    max_retries: int = 3,
    initial_delay: float = 1.0,
    max_delay: float = 60.0,
    exponential_base: float = 2.0,
    jitter: bool = True,
    **kwargs: Any,
) -> T:
    """
    Retry an async function with exponential backoff.

    This is a functional alternative to the @with_retry decorator.

    Args:
        func: The async function to retry
        *args: Positional arguments for the function
        max_retries: Maximum number of retry attempts
        initial_delay: Initial delay in seconds
        max_delay: Maximum delay in seconds
        exponential_base: Base for exponential backoff
        jitter: Whether to add random jitter
        **kwargs: Keyword arguments for the function

    Returns:
        The result of the function call

    Example:
        result = await retry_async(fetch_data, url="...", max_retries=3)
    """
    last_exception = None
    delay = initial_delay

    for attempt in range(max_retries + 1):
        try:
            return await func(*args, **kwargs)
        except Exception as e:
            last_exception = e

            # Check if this is a transient error worth retrying
            if attempt >= max_retries or not is_transient_error(e):
                raise

            # Calculate delay with exponential backoff
            current_delay = min(delay, max_delay)

            # Add jitter
            if jitter:
                import random

                current_delay = current_delay * (0.5 + random.random())

            logger.warning(
                f"Attempt {attempt + 1}/{max_retries + 1} failed: {e}. "
                f"Retrying in {current_delay:.2f}s..."
            )

            await asyncio.sleep(current_delay)
            delay *= exponential_base

    raise RuntimeError("Retry loop completed without success or exception")
