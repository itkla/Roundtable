import asyncio
import os
from roundtable.core import Roundtable, Participant, ParticipantRole
from roundtable.providers.openai_provider import OpenAIProvider
from roundtable.providers.anthropic_provider import AnthropicProvider


async def main():
    # Create participants with different roles and providers
    participants = [
        Participant(
            name="GPT-4 Analyst",
            provider=OpenAIProvider(
                model_name="gpt-4-turbo-preview",
                api_key=os.getenv("OPENAI_API_KEY"),
            ),
            role=ParticipantRole.ANALYST,
            temperature=0.7,
        ),
        Participant(
            name="Claude Critic",
            provider=AnthropicProvider(
                model_name="claude-3-5-sonnet-20241022",
                api_key=os.getenv("ANTHROPIC_API_KEY"),
            ),
            role=ParticipantRole.CRITIC,
            temperature=0.8,
        ),
        Participant(
            name="GPT-4 Advocate",
            provider=OpenAIProvider(
                model_name="gpt-4-turbo-preview",
                api_key=os.getenv("OPENAI_API_KEY"),
            ),
            role=ParticipantRole.ADVOCATE,
            temperature=0.9,
        ),
    ]

    # Create roundtable
    roundtable = Roundtable(
        participants=participants,
        max_rounds=3,
        parallel_responses=True,  # Generate responses in parallel
    )

    # Topic for discussion
    topic = "Should our startup adopt a microservices architecture?"
    context = """
    Our current situation:
    - Team of 8 engineers
    - Monolithic Rails application
    - 50k daily active users
    - Growing 20% month over month
    - Planning to expand internationally
    """

    print(f"Topic: {topic}\n")
    print("Starting roundtable discussion...\n")

    # Conduct the discussion
    discussion = await roundtable.discuss(topic=topic, context=context)

    # Display discussion
    print("=" * 80)
    print("DISCUSSION HISTORY")
    print("=" * 80)

    current_round = 0
    for msg in discussion:
        if msg.round_number != current_round:
            current_round = msg.round_number
            print(f"\n{'=' * 80}")
            print(f"ROUND {current_round}")
            print(f"{'=' * 80}\n")

        print(f"{msg.participant_name} ({msg.role.value}):")
        print(f"{msg.content}\n")
        print("-" * 80 + "\n")

    # Synthesize final verdict
    print("\n" + "=" * 80)
    print("SYNTHESIZING VERDICT")
    print("=" * 80 + "\n")

    verdict = await roundtable.synthesize_verdict(topic=topic)

    # Display verdict
    print("FINAL VERDICT")
    print("=" * 80)
    print(f"\nConclusion: {verdict.conclusion}")
    print(f"\nConfidence: {verdict.confidence:.0%}")

    if verdict.key_points:
        print("\nKey Points:")
        for i, point in enumerate(verdict.key_points, 1):
            print(f"  {i}. {point}")

    if verdict.supporting_evidence:
        print("\nSupporting Evidence:")
        for i, evidence in enumerate(verdict.supporting_evidence, 1):
            print(f"  {i}. {evidence}")

    if verdict.dissenting_opinions:
        print("\nDissenting Opinions:")
        for i, opinion in enumerate(verdict.dissenting_opinions, 1):
            print(f"  {i}. {opinion}")

    print("\n" + "=" * 80)


if __name__ == "__main__":
    asyncio.run(main())
