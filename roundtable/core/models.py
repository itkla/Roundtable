"""Core models for roundtable discussions."""

from typing import List, Dict, Any, Optional
from enum import Enum


class ParticipantRole(str, Enum):
    """Roles that participants can take in a discussion."""

    ANALYST = "analyst"
    CRITIC = "critic"
    ADVOCATE = "advocate"
    MODERATOR = "moderator"
    SYNTHESIZER = "synthesizer"


class DiscussionMessage:
    """A message in the roundtable discussion."""

    def __init__(
        self,
        participant_name: str,
        role: ParticipantRole,
        content: str,
        round_number: int,
        metadata: Optional[Dict[str, Any]] = None,
    ):
        self.participant_name = participant_name
        self.role = role
        self.content = content
        self.round_number = round_number
        self.metadata = metadata or {}

    def to_dict(self) -> Dict[str, Any]:
        return {
            "participant": self.participant_name,
            "role": self.role.value,
            "content": self.content,
            "round": self.round_number,
            "metadata": self.metadata,
        }


class Verdict:
    """Final verdict from the roundtable."""

    def __init__(
        self,
        conclusion: str,
        confidence: float,
        key_points: List[str],
        dissenting_opinions: List[str],
        supporting_evidence: List[str],
        metadata: Optional[Dict[str, Any]] = None,
    ):
        self.conclusion = conclusion
        self.confidence = confidence
        self.key_points = key_points
        self.dissenting_opinions = dissenting_opinions
        self.supporting_evidence = supporting_evidence
        self.metadata = metadata or {}

    def to_dict(self) -> Dict[str, Any]:
        return {
            "conclusion": self.conclusion,
            "confidence": self.confidence,
            "key_points": self.key_points,
            "dissenting_opinions": self.dissenting_opinions,
            "supporting_evidence": self.supporting_evidence,
            "metadata": self.metadata,
        }
