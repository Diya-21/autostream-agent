"""
app.py — AutoStream AI Agent CLI Application.

This is the main entry point. It provides a rich, colored CLI interface
for interacting with the AutoStream sales agent.

Usage:
    python app.py
"""

import os
import sys
import logging
from dotenv import load_dotenv

# ── Load env FIRST (before any module imports that need API keys) ─────────────
load_dotenv()

from colorama import init, Fore, Style
from langchain_core.messages import HumanMessage

from src.agent import agent_graph
from src.memory import get_initial_state

# Initialize colorama for Windows terminal colors
init(autoreset=True)


# ── Logging Setup ─────────────────────────────────────────────────────────────
def setup_logging():
    """Configure logging with a clean format."""
    log_level = os.getenv("LOG_LEVEL", "INFO")
    debug_mode = os.getenv("DEBUG", "false").lower() == "true"

    if debug_mode:
        log_level = "DEBUG"

    logging.basicConfig(
        level=getattr(logging, log_level),
        format=f"{Fore.CYAN}%(asctime)s{Style.RESET_ALL} | "
               f"{Fore.YELLOW}%(name)-25s{Style.RESET_ALL} | "
               f"%(message)s",
        datefmt="%H:%M:%S",
    )


# ── CLI Display ───────────────────────────────────────────────────────────────

BANNER = f"""
{Fore.CYAN}{'═' * 62}
{Fore.CYAN}║{Fore.WHITE}  🎬  AutoStream AI Sales Agent                             {Fore.CYAN}║
{Fore.CYAN}║{Fore.WHITE}  Powered by LangGraph + HuggingFace + FAISS RAG            {Fore.CYAN}║
{Fore.CYAN}{'═' * 62}{Style.RESET_ALL}
{Fore.GREEN}  Commands: {Fore.WHITE}type your message and press Enter
{Fore.GREEN}  Exit:     {Fore.WHITE}type 'exit', 'quit', or 'bye'
{Fore.CYAN}{'─' * 62}{Style.RESET_ALL}
"""


def print_agent_response(text: str):
    """Print agent response with formatting."""
    print(f"\n{Fore.GREEN}  🤖 Agent:{Style.RESET_ALL} {Fore.WHITE}{text}{Style.RESET_ALL}")


def print_intent_badge(intent: str):
    """Display the detected intent as a colored badge."""
    colors = {
        "greeting": Fore.BLUE,
        "inquiry": Fore.YELLOW,
        "high_intent": Fore.RED,
    }
    color = colors.get(intent, Fore.WHITE)
    print(f"  {color}[Intent: {intent.upper()}]{Style.RESET_ALL}")


def print_lead_status(state: dict):
    """Display current lead collection status."""
    if state.get("lead_captured"):
        print(f"  {Fore.GREEN}✅ Lead has been successfully captured!{Style.RESET_ALL}")
        return

    if state.get("high_intent_detected"):
        collected = []
        missing = []
        if state.get("lead_name"):
            collected.append(f"Name: {state['lead_name']}")
        else:
            missing.append("Name")
        if state.get("lead_email"):
            collected.append(f"Email: {state['lead_email']}")
        else:
            missing.append("Email")
        if state.get("lead_platform"):
            collected.append(f"Platform: {state['lead_platform']}")
        else:
            missing.append("Platform")

        if collected:
            print(f"  {Fore.CYAN}📋 Collected: {', '.join(collected)}{Style.RESET_ALL}")
        if missing:
            print(f"  {Fore.YELLOW}⏳ Still need: {', '.join(missing)}{Style.RESET_ALL}")


def print_divider():
    print(f"{Fore.CYAN}{'─' * 62}{Style.RESET_ALL}")


# ── Main Conversation Loop ───────────────────────────────────────────────────

def run():
    """Run the interactive conversation loop."""
    # Validate API key
    hf_token = os.getenv("HF_API_TOKEN") or os.getenv("HUGGINGFACEHUB_API_TOKEN")
    if not hf_token:
        print(f"\n{Fore.RED}  ❌ ERROR: HuggingFace API token not found!{Style.RESET_ALL}")
        print(f"  {Fore.YELLOW}1. Get your token from: https://huggingface.co/settings/tokens")
        print(f"  2. Create a .env file with: HF_API_TOKEN=your_token_here")
        print(f"  3. Or set it directly: $env:HF_API_TOKEN='your_token'{Style.RESET_ALL}\n")
        sys.exit(1)

    print(BANNER)

    # Initialize conversation state
    state = get_initial_state()
    config = {"configurable": {"thread_id": "session_001"}}

    while True:
        try:
            # Get user input
            user_input = input(f"\n{Fore.MAGENTA}  👤 You: {Style.RESET_ALL}").strip()

            if not user_input:
                continue

            if user_input.lower() in ("exit", "quit", "bye", "q"):
                print(f"\n{Fore.GREEN}  🤖 Agent: Goodbye! Thanks for checking out AutoStream. 🎬{Style.RESET_ALL}")
                print_divider()
                break

            # Add user message to state
            state["messages"].append(HumanMessage(content=user_input))

            # Run the LangGraph workflow
            result = agent_graph.invoke(state, config)

            # Update state with results
            state = result

            # Display intent badge
            current_intent = state.get("current_intent", "unknown")
            print_intent_badge(current_intent)

            # Display the last AI response
            for msg in reversed(state["messages"]):
                if msg.type == "ai" and msg.content:
                    print_agent_response(msg.content)
                    break

            # Show lead collection status
            print_lead_status(state)

            print_divider()

        except KeyboardInterrupt:
            print(f"\n\n{Fore.YELLOW}  Session ended.{Style.RESET_ALL}")
            break
        except Exception as e:
            logger = logging.getLogger(__name__)
            logger.error(f"Error: {e}", exc_info=True)
            print(f"\n{Fore.RED}  ⚠️  Error: {e}{Style.RESET_ALL}")
            print(f"  {Fore.YELLOW}Please try again or type 'exit'.{Style.RESET_ALL}")
            print_divider()


# ── Entry Point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    setup_logging()
    run()
