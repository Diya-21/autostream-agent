"""
memory.py — Conversation Memory & Lead State Management.

Manages:
1. Conversation message history (persists across turns)
2. Lead information tracking (name, email, platform)
3. Intent history across the conversation
4. State serialization for the system prompt

Uses LangGraph's state management as the backbone.
"""

import logging
from typing import Annotated, TypedDict, List, Optional
from dataclasses import dataclass, field
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages

logger = logging.getLogger(__name__)


# ── LangGraph State Definition ────────────────────────────────────────────────

class ConversationState(TypedDict):
    """
    The central state object managed by LangGraph.
    Passed between every node in the graph.
    """
    # Full message history — LangGraph's add_messages handles appending
    messages: Annotated[List[BaseMessage], add_messages]

    # Lead collection tracking
    lead_name: Optional[str]
    lead_email: Optional[str]
    lead_platform: Optional[str]
    lead_captured: bool

    # Intent tracking
    current_intent: str
    intent_history: List[str]
    high_intent_detected: bool

    # Turn counter
    turn_count: int


# ── Lead State Helper ─────────────────────────────────────────────────────────

@dataclass
class LeadInfo:
    """Helper class to track and validate lead information."""
    name: Optional[str] = None
    email: Optional[str] = None
    platform: Optional[str] = None
    captured: bool = False

    @property
    def is_complete(self) -> bool:
        """Check if all required fields have been collected."""
        return bool(self.name and self.email and self.platform)

    @property
    def missing_fields(self) -> List[str]:
        """Return list of fields still needed."""
        missing = []
        if not self.name:
            missing.append("name")
        if not self.email:
            missing.append("email")
        if not self.platform:
            missing.append("platform")
        return missing

    def to_state_string(self) -> str:
        """Format lead state for injection into the system prompt."""
        if self.captured:
            return (
                f"✅ Lead already captured:\n"
                f"  Name: {self.name}\n"
                f"  Email: {self.email}\n"
                f"  Platform: {self.platform}"
            )

        status_lines = [
            f"  Name: {self.name or '❌ Not collected yet'}",
            f"  Email: {self.email or '❌ Not collected yet'}",
            f"  Platform: {self.platform or '❌ Not collected yet'}",
        ]
        if self.is_complete:
            status_lines.append("\n⚡ All fields collected! You MUST now call mock_lead_capture.")
        elif any([self.name, self.email, self.platform]):
            missing = ", ".join(self.missing_fields)
            status_lines.append(f"\n⏳ Still need: {missing}")
        else:
            status_lines.append("\n📋 No details collected yet.")

        return "Lead Collection Status:\n" + "\n".join(status_lines)


def get_lead_info_from_state(state: ConversationState) -> LeadInfo:
    """Extract LeadInfo from the LangGraph state."""
    return LeadInfo(
        name=state.get("lead_name"),
        email=state.get("lead_email"),
        platform=state.get("lead_platform"),
        captured=state.get("lead_captured", False),
    )


def get_initial_state() -> dict:
    """Return the initial state for a new conversation."""
    return {
        "messages": [],
        "lead_name": None,
        "lead_email": None,
        "lead_platform": None,
        "lead_captured": False,
        "current_intent": "greeting",
        "intent_history": [],
        "high_intent_detected": False,
        "turn_count": 0,
    }
