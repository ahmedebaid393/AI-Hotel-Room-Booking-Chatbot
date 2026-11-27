"""Unit tests for embedded SQLite BookingRepository CRUD operations."""

from datetime import date

import pytest

from src.domain.models import BookingRecord, BookingStatus, PaymentMethod, RoomType
from src.storage.repository import BookingRepository


def _sample_booking() -> BookingRecord:
    return BookingRecord(
        guest_name="Alex Mercer",
        check_in=date(2026, 12, 12),
        check_out=date(2026, 12, 15),
        num_guests=2,
        room_type=RoomType.DELUXE_DOUBLE,
        breakfast_included=True,
        payment_method=PaymentMethod.ON_ARRIVAL,
        total_price_eur=498,
    )


def test_crud_lifecycle(tmp_path):
    repo = BookingRepository(tmp_path / "test_bookings.db")

    # Create
    created = repo.create(_sample_booking())
    assert created.booking_id is not None
    assert created.booking_id.startswith("#GH-")
    assert created.status == BookingStatus.CONFIRMED

    # Read (case-insensitive & without '#')
    fetched = repo.get(created.booking_id.lstrip("#").lower())
    assert fetched is not None
    assert fetched.guest_name == "Alex Mercer"
    assert fetched.total_price_eur == 498

    # Update
    fetched.check_out = date(2026, 12, 16)
    fetched.total_price_eur = 664
    updated = repo.update(fetched)
    assert updated.status == BookingStatus.MODIFIED
    assert repo.get(created.booking_id).total_price_eur == 664  # type: ignore[union-attr]

    # List all
    all_records = repo.list_all()
    assert len(all_records) == 1

    # Cancel (soft delete)
    cancelled = repo.cancel(created.booking_id)
    assert cancelled is not None
    assert cancelled.status == BookingStatus.CANCELLED
    assert repo.cancel("#GH-0000") is None


def test_update_missing_booking_raises(tmp_path):
    repo = BookingRepository(tmp_path / "test_missing.db")
    missing = _sample_booking()
    missing.booking_id = "#GH-9999"
    with pytest.raises(KeyError):
        repo.update(missing)
