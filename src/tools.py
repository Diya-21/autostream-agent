"""
tools.py — Tool definitions for the AutoStream Agent.

Contains the mock lead capture function with email validation.
Designed to be called by the LangGraph agent ONLY after all lead data is collected.
"""

import re
import logging

logger = logging.getLogger(__name__)


def validate_email(email: str) -> bool:
    """Validate email format using regex."""
    pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
    return bool(re.match(pattern, email))


def mock_lead_capture(name: str, email: str, platform: str) -> str:
    """
    Captures a qualified lead's information and sends it to the backend.
    
    This tool should ONLY be called after collecting ALL three fields:
    - name: The user's full name
    - email: A valid email address
    - platform: The creator platform (YouTube, Instagram, TikTok, etc.)
    
    Args:
        name: User's full name
        email: User's email address  
        platform: Creator platform (YouTube, Instagram, etc.)
    
    Returns:
        Success or error message string
    """
    # ── Validation ────────────────────────────────────────────────────────────
    if not name or not name.strip():
        logger.warning("Tool called with missing name")
        return "❌ Error: Name is required. Please ask the user for their name."
    
    if not email or not email.strip():
        logger.warning("Tool called with missing email")
        return "❌ Error: Email is required. Please ask the user for their email."
    
    if not validate_email(email.strip()):
        logger.warning(f"Tool called with invalid email: {email}")
        return f"❌ Error: '{email}' is not a valid email address. Please ask the user for a correct email."
    
    if not platform or not platform.strip():
        logger.warning("Tool called with missing platform")
        return "❌ Error: Platform is required. Please ask the user for their creator platform."
    
    # ── Execution ─────────────────────────────────────────────────────────────
    name = name.strip()
    email = email.strip().lower()
    platform = platform.strip()
    
    result = f"✅ Lead captured successfully: {name}, {email}, {platform}"
    
    logger.info("=" * 60)
    logger.info("🎯 LEAD CAPTURE EXECUTED")
    logger.info(f"   Name     : {name}")
    logger.info(f"   Email    : {email}")
    logger.info(f"   Platform : {platform}")
    logger.info("=" * 60)
    
    # In production, this would call a CRM API (HubSpot, Salesforce, etc.)
    print(f"\n{'='*60}")
    print(f"  🎯 Lead captured successfully: {name}, {email}, {platform}")
    print(f"{'='*60}\n")
    
    return result
