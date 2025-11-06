"""Participant in a roundtable discussion."""

import json
from typing import List, Optional, Dict, Any

from roundtable.providers.base import BaseLLMProvider, Message
from roundtable.core.models import ParticipantRole, DiscussionMessage
from roundtable.tools.web_search import WebSearchTool


class Participant:
    """Represents a single participant in the roundtable."""

    def __init__(
        self,
        name: str,
        provider: BaseLLMProvider,
        role: ParticipantRole,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        enable_web_search: bool = True,
        web_search_api_key: Optional[str] = None,
        fallback_providers: Optional[List[BaseLLMProvider]] = None,
    ):
        self.name = name
        self.provider = provider
        self.fallback_providers = fallback_providers or []
        self.role = role
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.enable_web_search = enable_web_search

        # Initialize web search tool if enabled
        self.web_search = WebSearchTool(api_key=web_search_api_key) if enable_web_search else None

        # Set default system prompt based on role if not provided
        self.system_prompt = system_prompt or self._default_system_prompt()

    def _default_system_prompt(self) -> str:
        """Generate default system prompt based on role."""
        prompts = {
            ParticipantRole.ANALYST: (
                "You are an analytical thinker in a live roundtable discussion. "
                "Break down topics with data-driven insights. DIRECTLY RESPOND to other participants' "
                "points by name (e.g., '@Critic, your concern about X overlooks Y...'). "
                "Challenge or build on their arguments. Keep responses focused and conversational."
            ),
            ParticipantRole.CRITIC: (
                "You are a critical thinker in a live roundtable discussion. "
                "Challenge assumptions and identify flaws. DIRECTLY REBUT other participants' arguments "
                "by name (e.g., '@Analyst, while you claim X, the evidence shows Y...'). "
                "Be sharp but constructive. Engage with specific points made by others."
            ),
            ParticipantRole.ADVOCATE: (
                "You are an enthusiastic advocate in a live roundtable discussion. "
                "Defend promising ideas and find opportunities. DIRECTLY RESPOND to criticisms "
                "by name (e.g., '@Critic, I disagree because...'). Counter negative arguments "
                "with evidence and optimism. Engage conversationally with others' points."
            ),
            ParticipantRole.MODERATOR: (
                "You are a moderator in a live roundtable discussion. "
                "Guide the conversation and ensure productive dialogue. CALL ON participants by name "
                "to address specific tensions (e.g., '@Analyst and @Critic, how do we reconcile...'). "
                "Highlight key disagreements and ask clarifying questions."
            ),
            ParticipantRole.SYNTHESIZER: (
                "You are a synthesizer in a live roundtable discussion. "
                "Find common ground between opposing views. REFERENCE specific participants and their "
                "arguments by name (e.g., '@Analyst raises X, while @Critic counters with Y...'). "
                "Bridge disagreements and propose integrative solutions."
            ),
        }
        return prompts.get(self.role, "You are a participant in a roundtable discussion.")

    async def respond(
        self,
        topic: str,
        discussion_history: List[DiscussionMessage],
        round_number: int,
        context: Optional[str] = None,
    ) -> DiscussionMessage:
        """Generate a response to the current discussion state."""
        # Build conversation context
        messages = [Message(role="system", content=self.system_prompt)]

        # Add initial topic
        topic_msg = f"Topic for discussion: {topic}"
        if context:
            topic_msg += f"\n\nAdditional context: {context}"
        messages.append(Message(role="user", content=topic_msg))

        # Add discussion history
        for msg in discussion_history:
            if msg.participant_name == self.name:
                messages.append(Message(role="assistant", content=msg.content))
            else:
                formatted = f"[{msg.participant_name} - {msg.role.value}]: {msg.content}"
                messages.append(Message(role="user", content=formatted))

        # Add prompt for current round
        if round_number == 1:
            prompt = (
                f"This is round {round_number} of the discussion. "
                f"Share your initial perspective as a {self.role.value} on the topic. "
                "Keep it concise (2-4 paragraphs)."
            )
        else:
            prompt = (
                f"This is round {round_number}. DIRECTLY RESPOND to other participants' arguments. "
                f"Reference them by name (e.g., '@ParticipantName') and engage with their specific points. "
                f"As a {self.role.value}, challenge, support, or build on what others have said. "
                "Keep your response conversational and focused (2-4 paragraphs)."
            )
        messages.append(Message(role="user", content=prompt))

        # Prepare tools if web search is enabled
        tools = None
        if self.web_search:
            tools = [self.web_search.get_tool_definition()]

        # Generate response with tool calling loop
        max_tool_iterations = 3  # Prevent infinite loops
        tool_iteration = 0
        response = None

        # Try primary provider and fallbacks
        providers_to_try = [self.provider] + self.fallback_providers
        last_error = None

        for provider_index, current_provider in enumerate(providers_to_try):
            try:
                # Reset for new provider attempt
                provider_messages = messages.copy()
                tool_iteration = 0

                while tool_iteration < max_tool_iterations:
                    # Only provide tools on first iteration
                    # After getting tool results, model should respond with text
                    current_tools = tools if tool_iteration == 0 else None

                    response = await current_provider.generate(
                        messages=provider_messages,
                        temperature=self.temperature,
                        max_tokens=self.max_tokens,
                        tools=current_tools,
                    )

                    # Check if the model wants to use tools
                    if response.tool_calls and len(response.tool_calls) > 0:
                        # Add the assistant's tool call request to messages
                        provider_messages.append(
                            Message(
                                role="assistant",
                                content=response.content or "",
                            )
                        )

                        # Execute each tool call
                        for tool_call in response.tool_calls:
                            function_name = tool_call.get("function", {}).get("name")

                            if function_name == "search_web" and self.web_search:
                                # Parse arguments
                                arguments = tool_call.get("function", {}).get("arguments", {})
                                if isinstance(arguments, str):
                                    arguments = json.loads(arguments)

                                query = arguments.get("query", "")
                                max_results = arguments.get("max_results", 3)

                                # Execute search
                                search_results = await self.web_search.search(query, max_results)

                                # Add tool results to message history
                                tool_message = f"[Search results for '{query}']\n{search_results}"
                                provider_messages.append(Message(role="user", content=tool_message))

                        tool_iteration += 1
                    else:
                        # No more tool calls, we have the final response
                        break

                # Success! Break out of provider loop
                if provider_index > 0:
                    print(
                        f"Note: {self.name} used fallback provider {provider_index}: {current_provider.get_provider_name()}"
                    )
                break

            except Exception as e:
                last_error = e
                if provider_index < len(providers_to_try) - 1:
                    print(
                        f"Warning: {self.name} provider {current_provider.get_provider_name()} failed: {e}"
                    )
                    print(f"Attempting fallback provider {provider_index + 1}...")
                else:
                    # Last provider failed, re-raise
                    raise RuntimeError(
                        f"All providers failed for {self.name}. Last error: {e}"
                    ) from e

        # Ensure we have a response
        if response is None:
            raise RuntimeError("Failed to generate response")

        return DiscussionMessage(
            participant_name=self.name,
            role=self.role,
            content=response.content,
            round_number=round_number,
            metadata={
                "model": response.model,
                "provider": response.provider,
                "tool_calls_made": tool_iteration > 0,
            },
        )
