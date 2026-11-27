"""End-to-end and edge-case tests for DialogueManager FSM, CRUD, and FAQ interruptions."""

from datetime import date

from src.dialogue.dialogue_manager import DialogueManager
from src.dialogue.state_machine import DialogueState
from src.domain.models import BookingStatus, RoomType
from src.storage.repository import BookingRepository


def _make_manager(tmp_path) -> DialogueManager:
    repo = BookingRepository(tmp_path / "dialogue_test.db")
    return DialogueManager(repository=repo, reference_date=date(2026, 11, 20))


def test_canonical_10_turn_dialogue_script(tmp_path):
    """Verify the complete 10-turn reservation, FAQ interruption, and post-booking modification."""
    dm = _make_manager(tmp_path)

    # Turn 1
    r1 = dm.handle_message("Hi, I'd like to book a room at Grand Horizon Hotel for next month.")
    assert r1.state == DialogueState.COLLECTING_NAME

    # Turn 2
    r2 = dm.handle_message("My name is Alex Mercer.")
    assert r2.state == DialogueState.COLLECTING_DATES
    assert r2.booking.guest_name == "Alex Mercer"

    # Turn 3
    r3 = dm.handle_message("Check-in on December 12th, check-out on December 15th.")
    assert r3.state == DialogueState.COLLECTING_PARTY_ROOM
    assert r3.booking.nights == 3

    # Turn 4
    r4 = dm.handle_message("We are 2 adults. We would like a Deluxe Double room.")
    assert r4.state == DialogueState.COLLECTING_BREAKFAST
    assert r4.booking.num_guests == 2
    assert r4.booking.room_type == RoomType.DELUXE_DOUBLE

    # Turn 5: Multi-intent (breakfast + FAQ check-in time)
    r5 = dm.handle_message("Yes, please add breakfast. Also, what time is check-in?")
    assert "3:00 PM" in r5.reply
    assert r5.booking.breakfast_included is True
    assert r5.state == DialogueState.COLLECTING_PAYMENT

    # Turn 6: 3 nights * (€130 + 2*€18) = €498
    r6 = dm.handle_message("I will pay upon arrival at the hotel.")
    assert r6.state == DialogueState.AWAITING_CONFIRMATION
    assert r6.booking.total_price_eur == 498
    assert "€498" in r6.reply

    # Turn 7: Confirm & persist to SQLite
    r7 = dm.handle_message("Details look great, please confirm booking.")
    assert r7.state == DialogueState.CONFIRMED
    assert r7.booking.booking_id is not None
    assert r7.booking.status == BookingStatus.CONFIRMED
    ref_id = r7.booking.booking_id

    # Turn 8: Post-confirmation FAQ
    r8 = dm.handle_message("Does the hotel provide free parking for guests?")
    assert "parking" in r8.reply.lower()
    assert r8.state == DialogueState.CONFIRMED

    # Turn 9: Post-confirmation modification -> 4 nights * €166 = €664
    r9 = dm.handle_message("Actually, could we change the check-out date to December 16th?")
    assert r9.state == DialogueState.CONFIRMED
    assert r9.booking.nights == 4
    assert r9.booking.total_price_eur == 664
    assert r9.booking.status == BookingStatus.MODIFIED
    assert dm.repository.get(ref_id).total_price_eur == 664  # type: ignore[union-attr]

    # Turn 10: Goodbye
    r10 = dm.handle_message("Thank you so much! That is all. Goodbye!")
    assert "goodbye" in r10.reply.lower()
    assert r10.state == DialogueState.IDLE


def test_faq_interruption_preserves_slot_state(tmp_path):
    dm = _make_manager(tmp_path)
    dm.handle_message("I want to book a room")
    dm.handle_message("My name is Sarah Connor")
    assert dm.state == DialogueState.COLLECTING_DATES

    # Interrupt with Wi-Fi FAQ
    resp = dm.handle_message("Do you offer free high-speed wifi?")
    assert "wi-fi" in resp.reply.lower()
    assert dm.state == DialogueState.COLLECTING_DATES
    assert dm.booking.guest_name == "Sarah Connor"


def test_validation_guards_invalid_dates_and_capacity(tmp_path):
    dm = _make_manager(tmp_path)
    dm.handle_message("Book a room")
    dm.handle_message("John Doe")

    # Checkout before checkin
    r_bad_date = dm.handle_message("Check-in 2026-12-20, check-out 2026-12-18")
    assert dm.state == DialogueState.COLLECTING_DATES
    assert "after" in r_bad_date.reply.lower()

    # Valid dates
    dm.handle_message("Check-in 2026-12-18, check-out 2026-12-20")
    assert dm.state == DialogueState.COLLECTING_PARTY_ROOM

    # Capacity violation: 4 guests in a Single room
    r_bad_cap = dm.handle_message("4 adults in a Single room")
    assert dm.state == DialogueState.COLLECTING_PARTY_ROOM
    assert "Executive Suite" in r_bad_cap.reply


def test_retrieve_and_cancel_booking_flow(tmp_path):
    dm = _make_manager(tmp_path)
    dm.handle_message("Book a room")
    dm.handle_message("Jane Smith")
    dm.handle_message("2026-12-10 to 2026-12-12")
    dm.handle_message("1 adult, Single room")
    dm.handle_message("No breakfast please")
    dm.handle_message("Credit card")
    r_conf = dm.handle_message("Yes, confirm")
    ref_id = r_conf.booking.booking_id
    assert ref_id is not None

    # New session: Retrieve by ref ID
    dm.reset_session()
    r_ret = dm.handle_message(f"Check my booking {ref_id}")
    assert "Jane Smith" in r_ret.reply
    assert "€180" in r_ret.reply

    # Cancel with confirmation
    r_can1 = dm.handle_message(f"Please cancel booking {ref_id}")
    assert r_can1.state == DialogueState.AWAITING_CANCEL_CONFIRM
    r_can2 = dm.handle_message("Yes")
    assert "cancelled" in r_can2.reply.lower()
    assert dm.repository.get(ref_id).status == BookingStatus.CANCELLED  # type: ignore[union-attr]


def test_edge_cases_and_interactive_recovery(tmp_path):
    dm = _make_manager(tmp_path)

    # Empty input & greeting
    assert "please type" in dm.handle_message("   ").reply.lower()
    assert "welcome" in dm.handle_message("hello").reply.lower()

    # Step-by-step single-date entry & draft cancellation
    dm.handle_message("Book a room")
    assert "full name" in dm.handle_message("12345").reply.lower()
    dm.handle_message("Omar Ali")
    r_in = dm.handle_message("Check-in on 2026-12-10")
    assert "check-out" in r_in.reply.lower()
    dm.handle_message("Check-out on 2026-12-12")
    assert dm.state == DialogueState.COLLECTING_PARTY_ROOM
    dm.handle_message("2 guests")  # auto-suggests Deluxe Double
    assert dm.state == DialogueState.COLLECTING_BREAKFAST
    dm.handle_message("no")
    assert dm.state == DialogueState.COLLECTING_PAYMENT
    dm.handle_message("pay with credit card")
    assert dm.state == DialogueState.AWAITING_CONFIRMATION

    # Inline modification before confirming
    r_mod = dm.handle_message("modify check-out to 2026-12-13")
    assert dm.state == DialogueState.AWAITING_CONFIRMATION
    assert dm.booking.nights == 3

    # Abort draft before saving
    r_deny = dm.handle_message("no, don't confirm")
    assert dm.state == DialogueState.IDLE
    assert "discarded" in r_deny.reply.lower()

    # Retrieve & cancel missing reference IDs
    r_ret_ask = dm.handle_message("check my booking")
    assert r_ret_ask.state == DialogueState.AWAITING_RETRIEVE_ID
    r_ret_miss = dm.handle_message("#GH-9999")
    assert "couldn't find" in r_ret_miss.reply.lower()

    r_can_ask = dm.handle_message("cancel my booking")
    assert r_can_ask.state == DialogueState.AWAITING_CANCEL_ID
    r_can_miss = dm.handle_message("#GH-9999")
    assert "not found" in r_can_miss.reply.lower()


def test_conversational_edge_cases_refusal_and_flexible_dates(tmp_path):
    dm = _make_manager(tmp_path)
    dm.handle_message("I'd like to book a room")

    # Refusing name should NOT save "No Name" or "Don't Know" as guest_name
    r_no_name = dm.handle_message("no name")
    assert dm.booking.guest_name is None
    assert dm.state == DialogueState.COLLECTING_NAME
    assert "name" in r_no_name.reply.lower()

    r_idk = dm.handle_message("don't know!")
    assert dm.booking.guest_name is None
    assert dm.state == DialogueState.COLLECTING_NAME

    dm.handle_message("Ahmed Ebid")
    assert dm.state == DialogueState.COLLECTING_DATES

    # Flexible dates should suggest upcoming weekend and accept "yes"
    r_flex = dm.handle_message("flexible dates!")
    assert "flexible" in r_flex.reply.lower()
    assert dm.state == DialogueState.COLLECTING_DATES

    r_accept = dm.handle_message("yes")
    assert dm.state == DialogueState.COLLECTING_PARTY_ROOM
    assert dm.booking.nights == 2

    # Relative date phrase ("tomorrow for 3 nights")
    dm2 = _make_manager(tmp_path)
    dm2.handle_message("Book a room")
    dm2.handle_message("Ahmed Ebid")
    dm2.handle_message("tomorrow for 3 nights")
    assert dm2.state == DialogueState.COLLECTING_PARTY_ROOM
    assert dm2.booking.nights == 3


