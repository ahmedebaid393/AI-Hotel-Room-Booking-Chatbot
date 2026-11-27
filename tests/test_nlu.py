"""Unit tests for NLU intent classification, clause splitting, and entity extraction."""

from datetime import date

from src.domain.models import PaymentMethod, RoomType
from src.nlu.classifier import IntentClassifier, split_clauses
from src.nlu.entity_extractor import EntityExtractor


def test_split_clauses_multi_intent():
    clauses = split_clauses("Yes, please add breakfast. Also, what time is check-in?")
    assert len(clauses) == 2
    assert "breakfast" in clauses[0].lower()
    assert "check-in" in clauses[1].lower()


def test_classifier_predictions_and_multi_intent():
    clf = IntentClassifier(model_type="linearsvc").train()
    assert clf.predict_single("I'd like to book a room at Grand Horizon Hotel").intent == "book_room"
    assert clf.predict_single("Does the hotel provide free parking for guests?").intent == "faq_parking"
    assert clf.predict_single("cancel my booking #GH-8821").intent == "cancel_booking"
    assert clf.predict_single("").intent == "fallback"

    preds = clf.predict_clauses("Yes, please add breakfast. Also, what time is check-in?")
    intents = [p.intent for p in preds]
    assert "faq_checkin_time" in intents


def test_classifier_logreg_variant():
    clf = IntentClassifier(model_type="logreg").train()
    assert clf.predict_single("hello there").intent == "greet"


def test_entity_extractor_dates_formats():
    ext = EntityExtractor(reference_date=date(2026, 11, 20))
    # Natural English dates
    e1 = ext.extract("Check-in on December 12th, check-out on December 15th.")
    assert e1.check_in == date(2026, 12, 12)
    assert e1.check_out == date(2026, 12, 15)

    # ISO dates
    e2 = ext.extract("from 2027-01-10 to 2027-01-14")
    assert e2.check_in == date(2027, 1, 10)
    assert e2.check_out == date(2027, 1, 14)

    # European dates
    e3 = ext.extract("15.02.2027 until 18.02.2027")
    assert e3.check_in == date(2027, 2, 15)
    assert e3.check_out == date(2027, 2, 18)

    # Year rollover when month already passed
    e4 = ext.extract("change check-out to January 5th")
    assert e4.single_date == date(2027, 1, 5)
    assert e4.date_target == "check_out"


def test_entity_extractor_slots():
    ext = EntityExtractor(reference_date=date(2026, 11, 20))
    e = ext.extract("My name is Alex Mercer. We are 2 adults and 1 child in an Executive Suite.")
    assert e.guest_name == "Alex Mercer"
    assert e.num_guests == 3
    assert e.room_type == RoomType.EXECUTIVE_SUITE

    assert ext.extract("I will pay upon arrival").payment_method == PaymentMethod.ON_ARRIVAL
    assert ext.extract("Pay with credit card").payment_method == PaymentMethod.CREDIT_CARD
    assert ext.extract("Look up booking gh-8821").booking_id == "#GH-8821"
    assert ext.extract("No breakfast please").breakfast_included is False
    assert ext.extract("Yes, add breakfast").breakfast_included is True
    assert ext.extract("Sarah Connor", expecting_name=True).guest_name == "Sarah Connor"

    # Shorthand guest+room combinations during COLLECTING_PARTY_ROOM
    e_combo1 = ext.extract("2, Deluxe Double", expecting_guests=True)
    assert e_combo1.num_guests == 2 and e_combo1.room_type == RoomType.DELUXE_DOUBLE
    e_combo2 = ext.extract("2 and Deluxe Double", expecting_guests=True)
    assert e_combo2.num_guests == 2 and e_combo2.room_type == RoomType.DELUXE_DOUBLE
    e_combo3 = ext.extract("2, 1 infant", expecting_guests=True)
    assert e_combo3.num_guests == 3
