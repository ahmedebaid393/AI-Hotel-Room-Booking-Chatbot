"""Lightweight terminal CLI for Grand Horizon Hotel booking chatbot."""

from __future__ import annotations

from src.dialogue.dialogue_manager import DialogueManager


def main() -> None:
    """Run an interactive CLI chat session."""
    manager = DialogueManager()
    print("=" * 60)
    print("  Grand Horizon Hotel — AI Booking Concierge (CLI)")
    print("  Type 'reset' for a new session or 'quit' to exit.")
    print("=" * 60)

    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBot: Goodbye!")
            break

        if not user_input:
            continue
        if user_input.lower() in {"quit", "exit"}:
            print("Bot: Thank you for visiting Grand Horizon Hotel. Goodbye!")
            break
        if user_input.lower() == "reset":
            manager.reset_session()
            print("Bot: Session reset. How may I assist you?")
            continue

        result = manager.handle_message(user_input)
        print(f"Bot: {result.reply}")


if __name__ == "__main__":
    main()
