"""
intent_classifier.py — LLM-Based Intent Classification.

Uses HuggingFace Inference API to analyze user messages and classify intent into:
  - greeting:    Casual hello, hi, hey
  - inquiry:     Product, pricing, features, policies
  - high_intent: Ready to buy, sign up, try a plan

Returns structured JSON output for downstream routing.
"""

import json
import logging
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

from .config import LLM_MODEL, HF_API_TOKEN, LLM_TEMPERATURE, LLM_MAX_NEW_TOKENS
from .prompts import INTENT_CLASSIFICATION_PROMPT

logger = logging.getLogger(__name__)


class IntentClassifier:
    """
    LLM-based intent classifier with structured output.
    Uses conversation context for better classification accuracy.
    Falls back to keyword heuristics if the LLM response can't be parsed.
    """

    def __init__(self):
        try:
            # Try to initialize HF endpoint, but don't fail if token is bad
            llm_endpoint = HuggingFaceEndpoint(
                repo_id=LLM_MODEL,
                huggingfacehub_api_token=HF_API_TOKEN,
                temperature=0.01,
                max_new_tokens=256,
                task="text-generation",
            )
            self.llm = ChatHuggingFace(llm=llm_endpoint)
        except Exception as e:
            logger.warning(f"Failed to init HuggingFace Endpoint, falling back to mock: {e}")
            self.llm = None

    def classify(self, user_message: str, conversation_history: list = None) -> dict:
        """
        Classify the user's intent using the LLM.

        Args:
            user_message: The latest user message
            conversation_history: List of recent messages for context

        Returns:
            dict with keys: intent, confidence, reasoning
        """
        # Build conversation context string (last 4 messages for context)
        context_str = "No prior context."
        if conversation_history and len(conversation_history) > 0:
            recent = conversation_history[-4:]
            context_lines = []
            for msg in recent:
                role = "User" if isinstance(msg, HumanMessage) else "Agent"
                content = msg.content[:150] if hasattr(msg, 'content') else str(msg)[:150]
                context_lines.append(f"{role}: {content}")
            context_str = "\n".join(context_lines)

        # Format the classification prompt
        prompt = INTENT_CLASSIFICATION_PROMPT.format(
            user_message=user_message,
            conversation_context=context_str,
        )

        try:
            response = self.llm.invoke([HumanMessage(content=prompt)])
            response_text = response.content.strip()

            # Handle markdown code blocks in response
            if "```json" in response_text:
                response_text = response_text.split("```json")[1].split("```")[0].strip()
            elif "```" in response_text:
                parts = response_text.split("```")
                if len(parts) >= 3:
                    response_text = parts[1].strip()

            # Try to extract JSON from the response
            # Sometimes the LLM adds extra text around the JSON
            start = response_text.find("{")
            end = response_text.rfind("}") + 1
            if start != -1 and end > start:
                response_text = response_text[start:end]

            result = json.loads(response_text)

            # Validate the intent value
            valid_intents = {"greeting", "inquiry", "high_intent"}
            if result.get("intent") not in valid_intents:
                result["intent"] = "inquiry"  # Safe fallback

            logger.info(
                f"🧠 Intent: {result['intent']} "
                f"(confidence: {result.get('confidence', 'N/A')}) "
                f"— {result.get('reasoning', 'N/A')}"
            )
            return result

        except (json.JSONDecodeError, KeyError, IndexError, Exception) as e:
            logger.warning(f"⚠️  Intent classification error: {e} — using keyword fallback")
            return self._fallback_classify(user_message)

    def _fallback_classify(self, message: str) -> dict:
        """
        Keyword-based fallback if LLM classification fails.
        This is a safety net, NOT the primary classifier.
        """
        message_lower = message.lower().strip()

        # High intent keywords
        high_intent_keywords = [
            "sign up", "signup", "subscribe", "buy", "purchase", "get started",
            "i want", "i'd like", "try the", "interested in", "go with",
            "start with", "take the", "ready to", "i'll take", "let's go",
            "count me in", "want to join", "want the pro", "want the basic",
        ]
        if any(kw in message_lower for kw in high_intent_keywords):
            return {"intent": "high_intent", "confidence": 0.7, "reasoning": "Keyword fallback — high intent detected"}

        # Greeting keywords
        greeting_keywords = ["hi", "hello", "hey", "good morning", "good evening", "howdy", "sup", "yo"]
        # Check if the message starts with or IS a greeting
        if any(message_lower == kw or message_lower.startswith(kw + " ") or message_lower.startswith(kw + ",") or message_lower.startswith(kw + "!") for kw in greeting_keywords):
            return {"intent": "greeting", "confidence": 0.7, "reasoning": "Keyword fallback — greeting detected"}

        # Default to inquiry
        return {"intent": "inquiry", "confidence": 0.5, "reasoning": "Keyword fallback — defaulting to inquiry"}
