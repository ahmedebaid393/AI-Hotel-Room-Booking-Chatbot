"""Dialogue Manager orchestrating NLU, deterministic FSM, CRUD, and FAQ interruptions."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Optional

from src.domain.models import BookingRecord, BookingStatus, PaymentMethod, RoomType
from src.domain.pricing import calculate_price, suggest_room_for_guests, validate_dates, validate_room_capacity
from src.nlu.classifier import IntentClassifier, IntentPrediction
from src.nlu.entity_extractor import EntityExtractor, ExtractedEntities
from src.storage.repository import BookingRepository

from .state_machine import DialogueState, FAQ_ANSWERS, SLOT_FILLING_STATES


@dataclass
class DialogueResponse:
    """Structured turn output returned to the presentation layer."""

    reply: str
    state: DialogueState
    booking: BookingRecord
    predictions: list[IntentPrediction] = field(default_factory=list)


class DialogueManager:
    """Stateful session orchestrator for Grand Horizon Hotel reservations.

    Design guarantees:
    - Zero hallucination: every transition, validation, and price uses deterministic logic.
    - Multi-intent support: answering a slot while asking an FAQ processes both cleanly.
    - State-preserving FAQs: side questions never wipe active booking slots.
    - Full CRUD: Create, Retrieve, Modify, and Cancel persisted in SQLite.
    """

    def __init__(
        self,
        repository: Optional[BookingRepository] = None,
        classifier: Optional[IntentClassifier] = None,
        extractor: Optional[EntityExtractor] = None,
        reference_date: Optional[date] = None,
    ) -> None:
        self.repository = repository or BookingRepository()
        self.classifier = classifier or IntentClassifier().train()
        self._reference_date = reference_date
        self.extractor = extractor or EntityExtractor(reference_date=reference_date)

        self.state: DialogueState = DialogueState.IDLE
        self.booking: BookingRecord = BookingRecord()
        self._pending_cancel_id: Optional[str] = None
        self._suggested_dates: Optional[tuple[date, date]] = None

    @property
    def reference_date(self) -> date:
        return self._reference_date or date.today()

    def reset_session(self) -> None:
        """Reset conversation state for a fresh booking session."""
        self.state = DialogueState.IDLE
        self.booking = BookingRecord()
        self._pending_cancel_id = None
        self._suggested_dates = None

    def handle_message(self, user_text: str) -> DialogueResponse:
        """Process one user turn and return the bot reply + updated live booking state."""
        text = user_text.strip()
        if not text:
            return self._respond("Please type a message so I can help you.", [])

        predictions = self.classifier.predict_clauses(text)
        entities = self.extractor.extract(
            text,
            expecting_name=(self.state == DialogueState.COLLECTING_NAME),
            expecting_guests=(self.state == DialogueState.COLLECTING_PARTY_ROOM),
        )

        # 1. Collect any FAQ interruptions from multi-clause utterances
        faq_intents = [p.intent for p in predictions if p.intent in FAQ_ANSWERS]
        non_faq_preds = [p for p in predictions if p.intent not in FAQ_ANSWERS]
        primary_intent = non_faq_preds[0].intent if non_faq_preds else (faq_intents[0] if faq_intents else "fallback")

        faq_prefix = " ".join(FAQ_ANSWERS[intent] for intent in dict.fromkeys(faq_intents))

        # 2. Pure FAQ interruption (no other actionable slots or intents)
        has_actionable_slots = self._has_slots_for_current_state(entities)
        if faq_intents and not non_faq_preds and not has_actionable_slots:
            if self.state in SLOT_FILLING_STATES:
                return self._respond(f"{faq_prefix} {self._prompt_for_state(self.state)}", predictions)
            return self._respond(faq_prefix, predictions)

        # 3. Global goodbye (outside active confirmation/slot-fill unless explicitly saying goodbye)
        if primary_intent == "goodbye" and not has_actionable_slots:
            msg = "Thank you for contacting Grand Horizon Hotel! Have a wonderful day. Goodbye!"
            if faq_prefix:
                msg = f"{faq_prefix} {msg}"
            self.state = DialogueState.IDLE
            return self._respond(msg, predictions)

        # 4. Route based on current FSM state
        reply = self._route_state(primary_intent, entities, non_faq_preds)
        if faq_prefix:
            reply = f"{faq_prefix} {reply}"
        return self._respond(reply, predictions)

    def _route_state(
        self,
        primary_intent: str,
        entities: ExtractedEntities,
        non_faq_preds: list[IntentPrediction],
    ) -> str:
        # Handle global CRUD commands from IDLE or CONFIRMED
        if self.state in (DialogueState.IDLE, DialogueState.CONFIRMED):
            if primary_intent == "retrieve_booking":
                return self._handle_retrieve(entities)
            if primary_intent == "modify_booking":
                return self._handle_modify_start(entities)
            if primary_intent == "cancel_booking":
                return self._handle_cancel_start(entities)
            if primary_intent == "book_room":
                self.booking = BookingRecord()
                self._apply_extracted_slots(entities)
                return self._advance_booking_flow()
            if primary_intent == "greet":
                return (
                    "Welcome to Grand Horizon Hotel! I can help you book a room, "
                    "check or modify a reservation, or answer hotel FAQs. How may I assist you?"
                )
            # If user directly supplies booking slots in IDLE, start booking automatically
            if any([entities.check_in, entities.num_guests, entities.room_type]):
                self.booking = BookingRecord()
                self._apply_extracted_slots(entities)
                return self._advance_booking_flow()
            return (
                "I can help you book a room, retrieve/modify/cancel a reservation, "
                "or answer questions about check-in, parking, Wi-Fi, and prices."
            )

        # Active slot-filling states
        if self.state == DialogueState.COLLECTING_NAME:
            if primary_intent == "cancel_booking":
                self.reset_session()
                return "Booking cancelled. Let me know whenever you'd like to start again!"
            if not entities.guest_name:
                if primary_intent == "deny":
                    return (
                        "I understand, though a guest name is required to hold a room reservation. "
                        "Please share your name, or type **cancel** to stop."
                    )
                return "Could you please share the full name for the reservation (e.g., *Alex Mercer*)?"
            self.booking.guest_name = entities.guest_name
            self._apply_extracted_slots(entities)
            return self._advance_booking_flow()

        if self.state == DialogueState.COLLECTING_DATES:
            if primary_intent == "cancel_booking":
                self.reset_session()
                return "Booking cancelled. Let me know if you'd like to start over!"
            if primary_intent == "confirm" and self._suggested_dates:
                self.booking.check_in, self.booking.check_out = self._suggested_dates
                self._suggested_dates = None
                return self._advance_booking_flow()
            if entities.flexible_dates and not (entities.check_in or entities.single_date):
                days_until_fri = (4 - self.reference_date.weekday()) % 7 or 7
                sug_in = self.reference_date + timedelta(days=days_until_fri)
                sug_out = sug_in + timedelta(days=2)
                self._suggested_dates = (sug_in, sug_out)
                return (
                    f"No problem! Since your dates are flexible, I can suggest our next weekend stay: "
                    f"**{sug_in.isoformat()} to {sug_out.isoformat()} (2 nights)**. "
                    "Reply **yes** to use these dates, or tell me any dates you prefer (e.g., *tomorrow for 3 nights*)."
                )
            err = self._apply_dates(entities)
            if err:
                return err
            self._suggested_dates = None
            self._apply_extracted_slots(entities)
            return self._advance_booking_flow()

        if self.state == DialogueState.COLLECTING_PARTY_ROOM:
            if entities.num_guests is not None:
                self.booking.num_guests = entities.num_guests
            if entities.room_type is not None:
                self.booking.room_type = entities.room_type
            if self.booking.num_guests is not None and self.booking.room_type is None:
                self.booking.room_type = suggest_room_for_guests(self.booking.num_guests)
            if self.booking.num_guests is None:
                if self.booking.room_type is not None:
                    return f"Got it—**{self.booking.room_type.value}**! How many guests will be staying?"
                return "How many guests will be staying, and which room type would you prefer (Single, Deluxe Double, or Executive Suite)?"
            ok, err = validate_room_capacity(self.booking.num_guests, self.booking.room_type)  # type: ignore[arg-type]
            if not ok:
                self.booking.room_type = None
                return err
            return self._advance_booking_flow()

        if self.state == DialogueState.COLLECTING_BREAKFAST:
            if entities.breakfast_included is not None:
                self.booking.breakfast_included = entities.breakfast_included
            elif primary_intent == "confirm":
                self.booking.breakfast_included = True
            elif primary_intent == "deny":
                self.booking.breakfast_included = False
            else:
                return "Would you like to include breakfast (€18 per guest/night)? Please reply yes or no."
            return self._advance_booking_flow()

        if self.state == DialogueState.COLLECTING_PAYMENT:
            if entities.payment_method is None:
                return "Please choose a payment method: **Credit Card (Pre-authorization)** or **Pay upon Arrival**."
            self.booking.payment_method = entities.payment_method
            return self._advance_booking_flow()

        if self.state == DialogueState.AWAITING_CONFIRMATION:
            if primary_intent == "confirm":
                self._recalculate_total()
                saved = self.repository.create(self.booking)
                self.booking = saved
                self.state = DialogueState.CONFIRMED
                return (
                    f"Booking confirmed! Your reservation reference is **{saved.booking_id}**.\n"
                    f"We look forward to welcoming you, {saved.guest_name}!"
                )
            if primary_intent == "deny" or primary_intent == "cancel_booking":
                self.reset_session()
                return "No problem—your draft booking has been discarded. Let me know if you'd like to start over."
            if primary_intent == "modify_booking" or any(
                [
                    entities.check_in,
                    entities.check_out,
                    entities.single_date,
                    entities.num_guests is not None,
                    entities.room_type is not None,
                    entities.breakfast_included is not None,
                    entities.payment_method is not None,
                ]
            ):
                return self._apply_inline_modification(entities)
            return "Please reply **confirm** to finalize your reservation, or let me know what you'd like to change."

        # CRUD sub-states
        if self.state == DialogueState.AWAITING_RETRIEVE_ID:
            return self._handle_retrieve(entities)
        if self.state == DialogueState.AWAITING_MODIFY_ID:
            return self._handle_modify_start(entities)
        if self.state == DialogueState.AWAITING_MODIFY_DETAIL:
            return self._apply_persisted_modification(entities, primary_intent)
        if self.state == DialogueState.AWAITING_CANCEL_ID:
            return self._handle_cancel_start(entities)
        if self.state == DialogueState.AWAITING_CANCEL_CONFIRM:
            return self._handle_cancel_confirm(primary_intent)

        return "How may I help you today?"

    def _apply_extracted_slots(self, entities: ExtractedEntities) -> None:
        """Populate any opportunistically extracted slots without overwriting valid ones unnecessarily."""
        if entities.guest_name and not self.booking.guest_name:
            self.booking.guest_name = entities.guest_name
        if entities.check_in and entities.check_out:
            ok, _ = validate_dates(entities.check_in, entities.check_out, self.reference_date)
            if ok:
                self.booking.check_in = entities.check_in
                self.booking.check_out = entities.check_out
        if entities.num_guests is not None and self.booking.num_guests is None:
            self.booking.num_guests = entities.num_guests
        if entities.room_type is not None and self.booking.room_type is None:
            self.booking.room_type = entities.room_type
        if entities.breakfast_included is not None and self.booking.breakfast_included is None:
            self.booking.breakfast_included = entities.breakfast_included
        if entities.payment_method is not None and self.booking.payment_method is None:
            self.booking.payment_method = entities.payment_method

    def _apply_dates(self, entities: ExtractedEntities) -> Optional[str]:
        if entities.check_in and entities.check_out:
            ok, err = validate_dates(entities.check_in, entities.check_out, self.reference_date)
            if not ok:
                return err
            self.booking.check_in = entities.check_in
            self.booking.check_out = entities.check_out
            return None

        if entities.single_date:
            if entities.date_target == "check_out" or (self.booking.check_in and not self.booking.check_out):
                if not self.booking.check_in:
                    self.booking.check_out = entities.single_date
                    return "Got the check-out date. What is your check-in date?"
                ok, err = validate_dates(self.booking.check_in, entities.single_date, self.reference_date)
                if not ok:
                    return err
                self.booking.check_out = entities.single_date
                return None
            # Treat as check-in date
            if entities.single_date < self.reference_date:
                return f"Check-in date ({entities.single_date.isoformat()}) is in the past. Please choose a future date."
            self.booking.check_in = entities.single_date
            return f"Check-in set to {entities.single_date.isoformat()}. What is your check-out date?"

        return "Please provide your check-in and check-out dates (e.g., December 12 to December 15)."

    def _advance_booking_flow(self) -> str:
        """Deterministically transition to the next missing slot or final confirmation."""
        if not self.booking.guest_name:
            self.state = DialogueState.COLLECTING_NAME
            return self._prompt_for_state(self.state)

        if not self.booking.check_in or not self.booking.check_out:
            self.state = DialogueState.COLLECTING_DATES
            return self._prompt_for_state(self.state)

        if self.booking.num_guests is None or self.booking.room_type is None:
            self.state = DialogueState.COLLECTING_PARTY_ROOM
            return self._prompt_for_state(self.state)

        ok, err = validate_room_capacity(self.booking.num_guests, self.booking.room_type)
        if not ok:
            self.booking.room_type = None
            self.state = DialogueState.COLLECTING_PARTY_ROOM
            return err

        if self.booking.breakfast_included is None:
            self.state = DialogueState.COLLECTING_BREAKFAST
            return self._prompt_for_state(self.state)

        if self.booking.payment_method is None:
            self.state = DialogueState.COLLECTING_PAYMENT
            return self._prompt_for_state(self.state)

        self._recalculate_total()
        self.state = DialogueState.AWAITING_CONFIRMATION
        return self._format_summary(self.booking, ask_confirm=True)

    def _handle_retrieve(self, entities: ExtractedEntities) -> str:
        ref = entities.booking_id or self.booking.booking_id
        if not ref:
            self.state = DialogueState.AWAITING_RETRIEVE_ID
            return "Please share your booking reference ID (e.g., `#GH-8821`)."
        found = self.repository.get(ref)
        if not found:
            self.state = DialogueState.IDLE
            return f"I couldn't find a reservation with reference **{ref}**. Please double-check the code."
        self.booking = found
        self.state = DialogueState.CONFIRMED if found.status != BookingStatus.CANCELLED else DialogueState.IDLE
        return self._format_summary(found, ask_confirm=False)

    def _handle_modify_start(self, entities: ExtractedEntities) -> str:
        ref = entities.booking_id or self.booking.booking_id
        if not ref:
            self.state = DialogueState.AWAITING_MODIFY_ID
            return "Which reservation would you like to modify? Please provide your booking reference (e.g., `#GH-8821`)."
        existing = self.repository.get(ref)
        if not existing:
            self.state = DialogueState.IDLE
            return f"Reservation **{ref}** was not found."
        if existing.status == BookingStatus.CANCELLED:
            self.state = DialogueState.IDLE
            return f"Reservation **{ref}** is already cancelled and cannot be modified."

        self.booking = existing
        # If the user already specified the change in the same sentence (e.g., Turn 9)
        if any(
            [
                entities.check_in,
                entities.check_out,
                entities.single_date,
                entities.num_guests is not None,
                entities.room_type is not None,
                entities.breakfast_included is not None,
                entities.payment_method is not None,
            ]
        ):
            return self._apply_persisted_modification(entities, "modify_booking")

        self.state = DialogueState.AWAITING_MODIFY_DETAIL
        return (
            f"Found reservation **{existing.booking_id}** for {existing.guest_name}. "
            "What would you like to change (dates, guests/room, breakfast, or payment method)?"
        )

    def _apply_persisted_modification(self, entities: ExtractedEntities, primary_intent: str) -> str:
        changed = False
        new_in = entities.check_in or self.booking.check_in
        new_out = entities.check_out or self.booking.check_out

        if entities.single_date:
            if entities.date_target == "check_in":
                new_in = entities.single_date
            else:
                new_out = entities.single_date

        if new_in != self.booking.check_in or new_out != self.booking.check_out:
            ok, err = validate_dates(new_in, new_out, self.reference_date)  # type: ignore[arg-type]
            if not ok:
                return err
            self.booking.check_in = new_in
            self.booking.check_out = new_out
            changed = True

        new_guests = entities.num_guests if entities.num_guests is not None else self.booking.num_guests
        new_room = entities.room_type if entities.room_type is not None else self.booking.room_type
        if new_guests != self.booking.num_guests or new_room != self.booking.room_type:
            ok, err = validate_room_capacity(new_guests, new_room)  # type: ignore[arg-type]
            if not ok:
                return err
            self.booking.num_guests = new_guests
            self.booking.room_type = new_room
            changed = True

        if entities.breakfast_included is not None:
            self.booking.breakfast_included = entities.breakfast_included
            changed = True
        if entities.payment_method is not None:
            self.booking.payment_method = entities.payment_method
            changed = True

        if not changed:
            return "Please specify what to update (e.g., 'change check-out to December 16th' or 'remove breakfast')."

        self._recalculate_total()
        updated = self.repository.update(self.booking)
        self.booking = updated
        self.state = DialogueState.CONFIRMED
        return (
            f"Reservation **{updated.booking_id}** updated! "
            f"New stay: {updated.check_in} to {updated.check_out} ({updated.nights} nights), "
            f"{updated.num_guests} guest(s), {updated.room_type.value}, "  # type: ignore[union-attr]
            f"Breakfast: {'Yes' if updated.breakfast_included else 'No'}. "
            f"Updated total: **€{updated.total_price_eur}**."
        )

    def _apply_inline_modification(self, entities: ExtractedEntities) -> str:
        if entities.check_in and entities.check_out:
            ok, err = validate_dates(entities.check_in, entities.check_out, self.reference_date)
            if not ok:
                return err
            self.booking.check_in = entities.check_in
            self.booking.check_out = entities.check_out
        elif entities.single_date:
            if entities.date_target == "check_in":
                self.booking.check_in = entities.single_date
            else:
                self.booking.check_out = entities.single_date
        if entities.num_guests is not None:
            self.booking.num_guests = entities.num_guests
        if entities.room_type is not None:
            self.booking.room_type = entities.room_type
        if entities.breakfast_included is not None:
            self.booking.breakfast_included = entities.breakfast_included
        if entities.payment_method is not None:
            self.booking.payment_method = entities.payment_method
        return self._advance_booking_flow()

    def _handle_cancel_start(self, entities: ExtractedEntities) -> str:
        ref = entities.booking_id or self.booking.booking_id
        if not ref:
            self.state = DialogueState.AWAITING_CANCEL_ID
            return "Please provide the booking reference ID you wish to cancel (e.g., `#GH-8821`)."
        existing = self.repository.get(ref)
        if not existing:
            self.state = DialogueState.IDLE
            return f"Reservation **{ref}** was not found."
        if existing.status == BookingStatus.CANCELLED:
            self.state = DialogueState.IDLE
            return f"Reservation **{ref}** is already cancelled."

        self.booking = existing
        self._pending_cancel_id = existing.booking_id
        self.state = DialogueState.AWAITING_CANCEL_CONFIRM
        return f"Are you sure you want to cancel reservation **{existing.booking_id}** for {existing.guest_name}? (yes/no)"

    def _handle_cancel_confirm(self, primary_intent: str) -> str:
        if primary_intent == "confirm" and self._pending_cancel_id:
            cancelled = self.repository.cancel(self._pending_cancel_id)
            if cancelled:
                self.booking = cancelled
            self._pending_cancel_id = None
            self.state = DialogueState.IDLE
            return f"Reservation **{self.booking.booking_id}** has been cancelled."
        if primary_intent == "deny":
            self._pending_cancel_id = None
            self.state = DialogueState.CONFIRMED
            return f"Cancellation aborted. Reservation **{self.booking.booking_id}** remains active."
        return "Please reply **yes** to confirm cancellation or **no** to keep your booking."

    def _recalculate_total(self) -> None:
        if (
            self.booking.room_type
            and self.booking.check_in
            and self.booking.check_out
            and self.booking.num_guests
            and self.booking.breakfast_included is not None
        ):
            breakdown = calculate_price(
                room_type=self.booking.room_type,
                check_in=self.booking.check_in,
                check_out=self.booking.check_out,
                num_guests=self.booking.num_guests,
                breakfast_included=self.booking.breakfast_included,
            )
            self.booking.total_price_eur = breakdown.total_eur

    def _has_slots_for_current_state(self, entities: ExtractedEntities) -> bool:
        if self.state == DialogueState.COLLECTING_NAME:
            return entities.guest_name is not None
        if self.state == DialogueState.COLLECTING_DATES:
            return any([entities.check_in, entities.check_out, entities.single_date])
        if self.state == DialogueState.COLLECTING_PARTY_ROOM:
            return entities.num_guests is not None or entities.room_type is not None
        if self.state == DialogueState.COLLECTING_BREAKFAST:
            return entities.breakfast_included is not None
        if self.state == DialogueState.COLLECTING_PAYMENT:
            return entities.payment_method is not None
        return False

    @staticmethod
    def _prompt_for_state(state: DialogueState) -> str:
        prompts: dict[DialogueState, str] = {
            DialogueState.COLLECTING_NAME: "I'd be happy to help! May I have your full name?",
            DialogueState.COLLECTING_DATES: "Great! What are your check-in and check-out dates?",
            DialogueState.COLLECTING_PARTY_ROOM: (
                "How many guests will be staying, and which room type do you prefer "
                "(Single €90, Deluxe Double €130, or Executive Suite €220)?"
            ),
            DialogueState.COLLECTING_BREAKFAST: "Would you like to add breakfast (€18 per guest/night)?",
            DialogueState.COLLECTING_PAYMENT: "How would you like to pay: **Credit Card (Pre-authorization)** or **Pay upon Arrival**?",
            DialogueState.AWAITING_CONFIRMATION: "Would you like me to confirm this booking?",
        }
        return prompts.get(state, "How can I help you?")

    @staticmethod
    def _format_summary(booking: BookingRecord, ask_confirm: bool) -> str:
        header = "Here is your booking summary:" if ask_confirm else f"Reservation **{booking.booking_id}** ({booking.status.value}):"
        footer = "\n\nShall I confirm this reservation?" if ask_confirm else ""
        return (
            f"{header}\n"
            f"- **Guest:** {booking.guest_name}\n"
            f"- **Dates:** {booking.check_in} to {booking.check_out} ({booking.nights} nights)\n"
            f"- **Party & Room:** {booking.num_guests} guest(s) — {booking.room_type.value if booking.room_type else '-'}\n"
            f"- **Breakfast:** {'Included (€18/guest/night)' if booking.breakfast_included else 'Not included'}\n"
            f"- **Payment:** {booking.payment_method.value if booking.payment_method else '-'}\n"
            f"- **Total Price:** **€{booking.total_price_eur}**"
            f"{footer}"
        )

    def _respond(self, reply: str, predictions: list[IntentPrediction]) -> DialogueResponse:
        return DialogueResponse(
            reply=reply,
            state=self.state,
            booking=self.booking,
            predictions=predictions,
        )
