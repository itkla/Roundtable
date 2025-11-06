"""Roundtable orchestrator - manages the discussion flow."""

import asyncio
from typing import List, Optional, Dict, Any, Callable

from roundtable.core.participant import Participant
from roundtable.core.models import DiscussionMessage, Verdict
from roundtable.providers.base import Message


class Roundtable:
    """Orchestrates a multi-LLM roundtable discussion."""

    def __init__(
        self,
        participants: List[Participant],
        max_rounds: int = 3,
        parallel_responses: bool = True,
    ):
        self.participants = participants
        self.max_rounds = max_rounds
        self.parallel_responses = parallel_responses
        self.discussion_history: List[DiscussionMessage] = []

    async def discuss(
        self,
        topic: str,
        context: Optional[str] = None,
        on_message: Optional[Callable[[DiscussionMessage], None]] = None,
        on_thinking: Optional[Callable[[str, int], None]] = None,
    ) -> List[DiscussionMessage]:
        """
        Conduct a roundtable discussion on the given topic.

        Args:
            topic: The topic to discuss
            context: Additional context for the discussion
            on_message: Optional callback function called with each message as it's generated
            on_thinking: Optional callback called when a participant starts thinking (name, round_num)

        Returns:
            List of all messages in the discussion
        """
        self.discussion_history = []

        for round_num in range(1, self.max_rounds + 1):
            if self.parallel_responses:
                # Generate all responses in parallel
                tasks = [
                    participant.respond(topic, self.discussion_history, round_num, context)
                    for participant in self.participants
                ]
                round_messages = await asyncio.gather(*tasks)

                # Call callback for each message in order
                if on_message:
                    for msg in round_messages:
                        on_message(msg)
            else:
                # Generate responses sequentially
                round_messages = []
                for participant in self.participants:
                    # Show thinking indicator
                    if on_thinking:
                        on_thinking(participant.name, round_num)

                    msg = await participant.respond(
                        topic, self.discussion_history, round_num, context
                    )
                    round_messages.append(msg)

                    # Call callback immediately for real-time display
                    if on_message:
                        on_message(msg)

                    # Update history so next participant sees previous responses
                    self.discussion_history.append(msg)
                continue

            self.discussion_history.extend(round_messages)

        return self.discussion_history

    async def synthesize_verdict(
        self,
        topic: str,
        synthesizer: Optional[Participant] = None,
    ) -> Verdict:
        """
        Synthesize a final verdict from the discussion.

        Args:
            topic: The original topic
            synthesizer: Optional dedicated synthesizer participant.
                        If not provided, uses the first participant.

        Returns:
            A Verdict object with the final conclusion
        """
        if not self.discussion_history:
            raise ValueError("No discussion history to synthesize. Run discuss() first.")

        # Use provided synthesizer or first participant
        synth = synthesizer or self.participants[0]

        # Build synthesis prompt
        discussion_summary = self._format_discussion_for_synthesis()

        synthesis_prompt = f"""
Topic: {topic}

Discussion Summary:
{discussion_summary}

Based on this roundtable discussion, please provide a final verdict with the following:

1. CONCLUSION: A clear, concise conclusion (2-3 sentences)
2. CONFIDENCE: Your confidence level in this conclusion (0.0 to 1.0)
3. KEY POINTS: 3-5 key points that support this conclusion
4. DISSENTING OPINIONS: Any significant dissenting viewpoints (if applicable)
5. SUPPORTING EVIDENCE: Key evidence or arguments mentioned in the discussion

Format your response as:
CONCLUSION: [your conclusion]
CONFIDENCE: [0.0-1.0]
KEY POINTS:
- [point 1]
- [point 2]
...
DISSENTING OPINIONS:
- [opinion 1]
...
SUPPORTING EVIDENCE:
- [evidence 1]
...
"""

        messages = [
            Message(role="system", content=synth.system_prompt),
            Message(role="user", content=synthesis_prompt),
        ]

        # Try primary provider and fallbacks
        providers_to_try = [synth.provider] + synth.fallback_providers
        response = None
        last_error = None

        for provider_index, current_provider in enumerate(providers_to_try):
            try:
                response = await current_provider.generate(messages=messages, temperature=0.3)

                if provider_index > 0:
                    print(
                        f"Note: Verdict synthesis used fallback provider {provider_index}: "
                        f"{current_provider.get_provider_name()}"
                    )
                break

            except Exception as e:
                last_error = e
                if provider_index < len(providers_to_try) - 1:
                    print(
                        f"Warning: Verdict synthesis provider {current_provider.get_provider_name()} "
                        f"failed: {e}"
                    )
                    print(f"Attempting fallback provider {provider_index + 1}...")
                else:
                    # Last provider failed, re-raise
                    raise RuntimeError(
                        f"All providers failed for verdict synthesis. Last error: {e}"
                    ) from e

        # Ensure we have a response
        if response is None:
            raise RuntimeError("Failed to generate verdict synthesis response")

        # Parse the response into a Verdict
        verdict = self._parse_verdict_response(response.content)
        return verdict

    def _format_discussion_for_synthesis(self) -> str:
        """Format discussion history for synthesis."""
        formatted = []
        current_round = 0

        for msg in self.discussion_history:
            if msg.round_number != current_round:
                current_round = msg.round_number
                formatted.append(f"\n--- Round {current_round} ---")

            formatted.append(f"{msg.participant_name} ({msg.role.value}): {msg.content}\n")

        return "\n".join(formatted)

    def _parse_verdict_response(self, response: str) -> Verdict:
        """Parse the LLM response into a Verdict object."""
        lines = response.strip().split("\n")

        conclusion = ""
        confidence = 0.7
        key_points = []
        dissenting = []
        evidence = []

        current_section = None

        for line in lines:
            line = line.strip()
            if not line:
                continue

            if line.startswith("CONCLUSION:"):
                conclusion = line.replace("CONCLUSION:", "").strip()
            elif line.startswith("CONFIDENCE:"):
                try:
                    conf_str = line.replace("CONFIDENCE:", "").strip()
                    confidence = float(conf_str)
                except ValueError:
                    confidence = 0.7
            elif line.startswith("KEY POINTS:"):
                current_section = "key_points"
            elif line.startswith("DISSENTING OPINIONS:"):
                current_section = "dissenting"
            elif line.startswith("SUPPORTING EVIDENCE:"):
                current_section = "evidence"
            elif line.startswith("-") or line.startswith("•"):
                point = line.lstrip("-•").strip()
                if current_section == "key_points":
                    key_points.append(point)
                elif current_section == "dissenting":
                    dissenting.append(point)
                elif current_section == "evidence":
                    evidence.append(point)

        return Verdict(
            conclusion=conclusion,
            confidence=confidence,
            key_points=key_points,
            dissenting_opinions=dissenting,
            supporting_evidence=evidence,
        )

    def get_discussion_summary(self) -> Dict[str, Any]:
        """Get a summary of the discussion."""
        return {
            "topic": "Discussion completed",
            "total_rounds": self.max_rounds,
            "total_messages": len(self.discussion_history),
            "participants": [p.name for p in self.participants],
            "messages": [msg.to_dict() for msg in self.discussion_history],
        }
