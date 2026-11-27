"""Unit tests for domain models, validation guards, and deterministic pricing."""

from datetime import date

import pytest

from src.domain.models import BookingRecord, PaymentMethod, RoomType
from src.domain.pricing import calculate_price, suggest_room_for_guests, validate_dates, validate_room_capacity


def test_validate_dates_valid_range():
    ok, msg = validate_dates(date(2026, 12, 12), date(2026, 12, 15), reference_date=date(2026, 11, 20))
    assert ok is True
    assert msg == ""


def test_validate_dates_rejects_past_checkin():
    ok, msg = validate_dates(date(2026, 11, 10), date(2026, 11, 15), reference_date=date(2026, 11, 20))
    assert ok is False
    assert "past" in msg.lower()


def test_validate_dates_rejects_checkout_before_checkin():
    ok, msg = validate_dates(date(2026, 12, 15), date(2026, 12, 12), reference_date=date(2026, 11, 20))
    assert ok is False
    assert "after" in msg.lower()


def test_validate_dates_rejects_over_30_nights():
    ok, msg = validate_dates(date(2026, 12, 1), date(2027, 1, 15), reference_date=date(2026, 11, 20))
    assert ok is False
    assert "30 nights" in msg


def test_validate_room_capacity_violations():
    ok, msg = validate_room_capacity(4, RoomType.SINGLE)
    assert ok is False
    assert "Executive Suite" in msg

    ok_zero, _ = validate_room_capacity(0, RoomType.SINGLE)
    assert ok_zero is False

    ok_five, _ = validate_room_capacity(5, RoomType.EXECUTIVE_SUITE)
    assert ok_five is False


def test_suggest_room_for_guests():
    assert suggest_room_for_guests(1) == RoomType.SINGLE
    assert suggest_room_for_guests(2) == RoomType.DELUXE_DOUBLE
    assert suggest_room_for_guests(3) == RoomType.EXECUTIVE_SUITE


def test_calculate_price_deluxe_double_with_breakfast():
    # 3 nights * (€130 + 2 * €18) = 3 * €166 = €498
    breakdown = calculate_price(
        room_type=RoomType.DELUXE_DOUBLE,
        check_in=date(2026, 12, 12),
        check_out=date(2026, 12, 15),
        num_guests=2,
        breakfast_included=True,
    )
    assert breakdown.nights == 3
    assert breakdown.room_subtotal == 390
    assert breakdown.breakfast_subtotal == 108
    assert breakdown.total_eur == 498


def test_calculate_price_invalid_inputs():
    with pytest.raises(ValueError):
        calculate_price(RoomType.SINGLE, date(2026, 12, 15), date(2026, 12, 15), 1, False)
    with pytest.raises(ValueError):
        calculate_price(RoomType.SINGLE, date(2026, 12, 12), date(2026, 12, 14), 0, False)


def test_booking_record_completeness():
    draft = BookingRecord(guest_name="Alex Mercer")
    assert draft.is_complete() is False
    assert draft.nights is None

    complete = BookingRecord(
        guest_name="Alex Mercer",
        check_in=date(2026, 12, 12),
        check_out=date(2026, 12, 15),
        num_guests=2,
        room_type=RoomType.DELUXE_DOUBLE,
        breakfast_included=True,
        payment_method=PaymentMethod.ON_ARRIVAL,
    )
    assert complete.is_complete() is True
    assert complete.nights == 3
