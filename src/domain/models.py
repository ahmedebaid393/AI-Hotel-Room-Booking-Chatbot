"""Typed domain models for Grand Horizon Hotel reservations."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from enum import Enum
from typing import Optional


class RoomType(str, Enum):
    """Supported room categories at Grand Horizon Hotel."""

    SINGLE = "Single"
    DELUXE_DOUBLE = "Deluxe Double"
    EXECUTIVE_SUITE = "Executive Suite"


class PaymentMethod(str, Enum):
    """Supported guest payment options."""

    CREDIT_CARD = "Credit Card (Pre-authorization)"
    ON_ARRIVAL = "Pay upon Arrival"


class BookingStatus(str, Enum):
    """Reservation lifecycle states."""

    PENDING = "PENDING"
    CONFIRMED = "CONFIRMED"
    MODIFIED = "MODIFIED"
    CANCELLED = "CANCELLED"


@dataclass(frozen=True)
class RoomSpec:
    """Immutable specification for a hotel room category."""

    room_type: RoomType
    nightly_rate_eur: int
    max_guests: int
    description: str


ROOM_CATALOG: dict[RoomType, RoomSpec] = {
    RoomType.SINGLE: RoomSpec(
        room_type=RoomType.SINGLE,
        nightly_rate_eur=90,
        max_guests=1,
        description="Cozy single room with queen bed and workspace (max 1 guest).",
    ),
    RoomType.DELUXE_DOUBLE: RoomSpec(
        room_type=RoomType.DELUXE_DOUBLE,
        nightly_rate_eur=130,
        max_guests=2,
        description="Spacious king/twin room with city view (max 2 guests).",
    ),
    RoomType.EXECUTIVE_SUITE: RoomSpec(
        room_type=RoomType.EXECUTIVE_SUITE,
        nightly_rate_eur=220,
        max_guests=4,
        description="Luxury suite with living area and panoramic view (max 4 guests).",
    ),
}

BREAKFAST_RATE_EUR_PER_GUEST_NIGHT: int = 18


@dataclass
class BookingRecord:
    """Mutable reservation draft or persisted booking record."""

    booking_id: Optional[str] = None
    guest_name: Optional[str] = None
    check_in: Optional[date] = None
    check_out: Optional[date] = None
    num_guests: Optional[int] = None
    room_type: Optional[RoomType] = None
    breakfast_included: Optional[bool] = None
    payment_method: Optional[PaymentMethod] = None
    total_price_eur: Optional[int] = None
    status: BookingStatus = BookingStatus.PENDING
    created_at: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    updated_at: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))

    @property
    def nights(self) -> Optional[int]:
        """Return number of nights if both dates are set and valid."""
        if self.check_in and self.check_out and self.check_out > self.check_in:
            return (self.check_out - self.check_in).days
        return None

    def is_complete(self) -> bool:
        """Return True when all mandatory and optional booking slots are filled."""
        return all(
            [
                self.guest_name,
                self.check_in is not None,
                self.check_out is not None,
                self.num_guests is not None,
                self.room_type is not None,
                self.breakfast_included is not None,
                self.payment_method is not None,
            ]
        )
