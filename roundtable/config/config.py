"""Configuration system for roundtable discussions."""

import os
import yaml
from typing import Dict, Any, List, Optional
from pathlib import Path
from dotenv import load_dotenv

from roundtable.core import Participant, ParticipantRole
from roundtable.providers.base import BaseLLMProvider
from roundtable.providers.openai_provider import OpenAIProvider
from roundtable.providers.anthropic_provider import AnthropicProvider
from roundtable.providers.ollama_provider import OllamaProvider
from roundtable.providers.groq_provider import GroqProvider
from roundtable.providers.openrouter_provider import OpenRouterProvider

# Load environment variables from .env file
load_dotenv()

# Optional imports - only available if installed
try:
    from roundtable.providers.vllm_provider import VLLMProvider

    VLLM_AVAILABLE = True
except ImportError:
    VLLM_AVAILABLE = False


class RoundtableConfig:
    """Configuration manager for roundtable discussions."""

    def __init__(self, config_path: Optional[Path] = None):
        self.config_data: Dict[str, Any] = {}
        if config_path:
            self.load_from_file(config_path)

    def load_from_file(self, config_path: Path) -> None:
        """Load configuration from a YAML file."""
        with open(config_path, "r") as f:
            content = f.read()
            # Expand environment variables in the format ${VAR_NAME}
            import re

            def replace_env_var(match):
                var_name = match.group(1)
                return os.environ.get(var_name, match.group(0))

            content = re.sub(r"\$\{([^}]+)\}", replace_env_var, content)
            self.config_data = yaml.safe_load(content)

    def create_provider(self, provider_config: Dict[str, Any]) -> BaseLLMProvider:
        """Create a provider instance from configuration."""
        provider_type = provider_config.get("type", "").lower()

        if provider_type == "vllm":
            if not VLLM_AVAILABLE:
                raise ImportError(
                    "vLLM is not installed. Install it with: pip install 'roundtable[vllm]'\n"
                    "Note: vLLM requires Linux and CUDA GPU. For macOS, use Ollama instead."
                )
            return VLLMProvider(
                model_name=provider_config["model"],
                tensor_parallel_size=provider_config.get("tensor_parallel_size", 1),
                gpu_memory_utilization=provider_config.get("gpu_memory_utilization", 0.9),
            )
        elif provider_type == "ollama":
            return OllamaProvider(
                model_name=provider_config["model"],
                base_url=provider_config.get("base_url", "http://localhost:11434"),
            )
        elif provider_type == "openai":
            return OpenAIProvider(
                model_name=provider_config.get("model", "gpt-4-turbo-preview"),
                api_key=provider_config.get("api_key"),
            )
        elif provider_type == "anthropic":
            return AnthropicProvider(
                model_name=provider_config.get("model", "claude-3-5-sonnet-20241022"),
                api_key=provider_config.get("api_key"),
            )
        elif provider_type == "groq":
            return GroqProvider(
                model_name=provider_config.get("model", "llama-3.3-70b-versatile"),
                api_key=provider_config.get("api_key"),
            )
        elif provider_type == "openrouter":
            return OpenRouterProvider(
                model_name=provider_config.get("model", "anthropic/claude-3.5-sonnet"),
                api_key=provider_config.get("api_key"),
                use_fallback=provider_config.get("use_fallback", True),
                require_parameters=provider_config.get("require_parameters", False),
                timeout=provider_config.get("timeout"),
                auto_fallback_to_paid=provider_config.get("auto_fallback_to_paid", True),
            )
        else:
            raise ValueError(f"Unknown provider type: {provider_type}")

    def create_participants(self) -> List[Participant]:
        """Create participant instances from configuration."""
        participants = []

        for participant_config in self.config_data.get("participants", []):
            # Create primary provider
            provider = self.create_provider(participant_config["provider"])

            # Create fallback providers if specified
            fallback_providers = []
            if "fallback_providers" in participant_config:
                for fallback_config in participant_config["fallback_providers"]:
                    try:
                        fallback_provider = self.create_provider(fallback_config)
                        fallback_providers.append(fallback_provider)
                    except Exception as e:
                        print(f"Warning: Failed to create fallback provider: {e}")

            role_str = participant_config.get("role", "analyst").upper()
            role = ParticipantRole[role_str]

            # Get web search configuration
            enable_web_search = participant_config.get("enable_web_search", True)
            web_search_api_key = participant_config.get("web_search_api_key")

            # Fall back to global config if not set per-participant
            if "enable_web_search" not in participant_config:
                enable_web_search = self.config_data.get("roundtable", {}).get(
                    "enable_web_search", True
                )
            if not web_search_api_key:
                web_search_api_key = self.config_data.get("roundtable", {}).get(
                    "web_search_api_key"
                )

            participant = Participant(
                name=participant_config["name"],
                provider=provider,
                fallback_providers=fallback_providers,
                role=role,
                system_prompt=participant_config.get("system_prompt"),
                temperature=participant_config.get("temperature", 0.7),
                max_tokens=participant_config.get("max_tokens"),
                enable_web_search=enable_web_search,
                web_search_api_key=web_search_api_key,
            )

            participants.append(participant)

        return participants

    def get_roundtable_config(self) -> Dict[str, Any]:
        """Get roundtable-specific configuration."""
        return self.config_data.get("roundtable", {})

    @staticmethod
    def create_example_config(output_path: Path) -> None:
        """Create an example configuration file."""
        example_config = {
            "roundtable": {
                "max_rounds": 3,
                "parallel_responses": True,
                "enable_web_search": True,
                # "web_search_api_key": "${TAVILY_API_KEY}",  # Optional
            },
            "participants": [
                {
                    "name": "GPT-4 Analyst",
                    "role": "analyst",
                    "provider": {
                        "type": "openai",
                        "model": "gpt-4-turbo-preview",
                        "api_key": "${OPENAI_API_KEY}",
                    },
                    "temperature": 0.7,
                },
                {
                    "name": "Claude Critic",
                    "role": "critic",
                    "provider": {
                        "type": "anthropic",
                        "model": "claude-3-5-sonnet-20241022",
                        "api_key": "${ANTHROPIC_API_KEY}",
                    },
                    "temperature": 0.8,
                },
                {
                    "name": "Ollama Llama Advocate",
                    "role": "advocate",
                    "provider": {
                        "type": "ollama",
                        "model": "llama2",
                        "base_url": "http://localhost:11434",
                    },
                    "temperature": 0.9,
                },
            ],
        }

        with open(output_path, "w") as f:
            yaml.dump(example_config, f, default_flow_style=False, sort_keys=False)
