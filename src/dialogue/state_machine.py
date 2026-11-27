"""Dialogue states and concierge FAQ knowledge base for Grand Horizon Hotel."""

from __future__ import annotations

from enum import Enum


class DialogueState(str, Enum):
    """Deterministic FSM states governing the hotel booking lifecycle."""

    IDLE = "IDLE"
    COLLECTING_NAME = "COLLECTING_NAME"
    COLLECTING_DATES = "COLLECTING_DATES"
    COLLECTING_PARTY_ROOM = "COLLECTING_PARTY_ROOM"
    COLLECTING_BREAKFAST = "COLLECTING_BREAKFAST"
    COLLECTING_PAYMENT = "COLLECTING_PAYMENT"
    AWAITING_CONFIRMATION = "AWAITING_CONFIRMATION"
    CONFIRMED = "CONFIRMED"
    AWAITING_RETRIEVE_ID = "AWAITING_RETRIEVE_ID"
    AWAITING_MODIFY_ID = "AWAITING_MODIFY_ID"
    AWAITING_MODIFY_DETAIL = "AWAITING_MODIFY_DETAIL"
    AWAITING_CANCEL_ID = "AWAITING_CANCEL_ID"
    AWAITING_CANCEL_CONFIRM = "AWAITING_CANCEL_CONFIRM"


FAQ_ANSWERS: dict[str, str] = {
    "faq_checkin_time": "Check-in starts at 3:00 PM, and check-out is until 11:00 AM.",
    "faq_parking": "Yes, complimentary underground parking is included for all hotel guests.",
    "faq_wifi": "Yes, free high-speed Wi-Fi is available throughout all rooms and public areas.",
    "faq_shuttle": "We offer an airport shuttle every 30 minutes from 6:00 AM to 11:00 PM (€12/trip).",
    "faq_pricing": (
        "Our nightly rates are: Single €90 (max 1), Deluxe Double €130 (max 2), "
        "Executive Suite €220 (max 4). Breakfast is €18 per guest per night."
    ),
}

SLOT_FILLING_STATES: set[DialogueState] = {
    DialogueState.COLLECTING_NAME,
    DialogueState.COLLECTING_DATES,
    DialogueState.COLLECTING_PARTY_ROOM,
    DialogueState.COLLECTING_BREAKFAST,
    DialogueState.COLLECTING_PAYMENT,
    DialogueState.AWAITING_CONFIRMATION,
}
