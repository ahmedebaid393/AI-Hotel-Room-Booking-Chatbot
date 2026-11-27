"""Deterministic validation guards and pricing engine for Grand Horizon Hotel."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Optional

from .models import (
    BREAKFAST_RATE_EUR_PER_GUEST_NIGHT,
    ROOM_CATALOG,
    RoomType,
)


@dataclass(frozen=True)
class PriceBreakdown:
    """Itemized reservation price calculation in EUR."""

    nights: int
    room_rate_per_night: int
    room_subtotal: int
    breakfast_per_night: int
    breakfast_subtotal: int
    total_eur: int


def validate_dates(
    check_in: date,
    check_out: date,
    reference_date: Optional[date] = None,
) -> tuple[bool, str]:
    """Validate booking dates against chronological and horizon constraints.

    Rules:
    - check_in cannot be in the past relative to reference_date (defaults to today).
    - check_out must be strictly after check_in (minimum 1 night).
    - Stay length cannot exceed 30 nights for standard online reservations.
    """
    today = reference_date or date.today()
    if check_in < today:
        return False, f"Check-in date ({check_in.isoformat()}) is in the past. Please choose a future date."
    if check_out <= check_in:
        return False, "Check-out date must be after the check-in date (at least 1 night)."
    nights = (check_out - check_in).days
    if nights > 30:
        return False, "Online bookings are limited to 30 nights. Please contact our front desk for longer stays."
    return True, ""


def validate_room_capacity(num_guests: int, room_type: RoomType) -> tuple[bool, str]:
    """Ensure the selected room category can accommodate the party size."""
    if num_guests < 1:
        return False, "Please specify at least 1 guest."
    if num_guests > 4:
        return False, "Our largest room (Executive Suite) accommodates up to 4 guests per booking."
    spec = ROOM_CATALOG[room_type]
    if num_guests > spec.max_guests:
        suggested = suggest_room_for_guests(num_guests)
        return (
            False,
            f"A {spec.room_type.value} room holds up to {spec.max_guests} guest(s). "
            f"For {num_guests} guests, we recommend our {suggested.value} (€{ROOM_CATALOG[suggested].nightly_rate_eur}/night).",
        )
    return True, ""


def suggest_room_for_guests(num_guests: int) -> RoomType:
    """Return the most economical room category fitting the given guest count."""
    if num_guests <= 1:
        return RoomType.SINGLE
    if num_guests <= 2:
        return RoomType.DELUXE_DOUBLE
    return RoomType.EXECUTIVE_SUITE


def calculate_price(
    room_type: RoomType,
    check_in: date,
    check_out: date,
    num_guests: int,
    breakfast_included: bool,
) -> PriceBreakdown:
    """Deterministically calculate total stay price in EUR.

    Formula:
        nights = (check_out - check_in).days
        room_subtotal = nights * room_nightly_rate
        breakfast_subtotal = nights * num_guests * 18 (if breakfast_included else 0)
        total = room_subtotal + breakfast_subtotal
    """
    nights = (check_out - check_in).days
    if nights <= 0:
        raise ValueError("check_out must be strictly after check_in")
    if num_guests < 1:
        raise ValueError("num_guests must be at least 1")

    room_rate = ROOM_CATALOG[room_type].nightly_rate_eur
    room_subtotal = nights * room_rate
    breakfast_per_night = num_guests * BREAKFAST_RATE_EUR_PER_GUEST_NIGHT if breakfast_included else 0
    breakfast_subtotal = nights * breakfast_per_night
    total = room_subtotal + breakfast_subtotal

    return PriceBreakdown(
        nights=nights,
        room_rate_per_night=room_rate,
        room_subtotal=room_subtotal,
        breakfast_per_night=breakfast_per_night,
        breakfast_subtotal=breakfast_subtotal,
        total_eur=total,
    )
