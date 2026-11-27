"""Embedded SQLite repository implementing full CRUD for hotel reservations."""

from __future__ import annotations

import random
import sqlite3
from datetime import date, datetime
from pathlib import Path
from typing import Optional

from src.domain.models import BookingRecord, BookingStatus, PaymentMethod, RoomType


class BookingRepository:
    """Zero-config SQLite persistence adapter for Grand Horizon Hotel bookings."""

    def __init__(self, db_path: str | Path = "hotel_booking.db") -> None:
        self.db_path = str(db_path)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS bookings (
                    booking_id TEXT PRIMARY KEY,
                    guest_name TEXT NOT NULL,
                    check_in TEXT NOT NULL,
                    check_out TEXT NOT NULL,
                    num_guests INTEGER NOT NULL,
                    room_type TEXT NOT NULL,
                    breakfast_included INTEGER NOT NULL,
                    payment_method TEXT NOT NULL,
                    total_price_eur INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def generate_booking_id(self) -> str:
        """Generate a unique human-friendly reference code like #GH-8821."""
        for _ in range(50):
            candidate = f"#GH-{random.randint(1000, 9999)}"
            if self.get(candidate) is None:
                return candidate
        raise RuntimeError("Failed to generate a unique booking reference ID.")

    def create(self, booking: BookingRecord) -> BookingRecord:
        """Persist a new confirmed booking and return the stored record."""
        if not booking.booking_id:
            booking.booking_id = self.generate_booking_id()
        now = datetime.now().isoformat(timespec="seconds")
        booking.created_at = now
        booking.updated_at = now
        booking.status = BookingStatus.CONFIRMED

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO bookings (
                    booking_id, guest_name, check_in, check_out, num_guests,
                    room_type, breakfast_included, payment_method, total_price_eur,
                    status, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    booking.booking_id,
                    booking.guest_name,
                    booking.check_in.isoformat() if booking.check_in else "",
                    booking.check_out.isoformat() if booking.check_out else "",
                    booking.num_guests,
                    booking.room_type.value if booking.room_type else "",
                    int(bool(booking.breakfast_included)),
                    booking.payment_method.value if booking.payment_method else "",
                    booking.total_price_eur or 0,
                    booking.status.value,
                    booking.created_at,
                    booking.updated_at,
                ),
            )
            conn.commit()
        return booking

    def get(self, booking_id: str) -> Optional[BookingRecord]:
        """Retrieve a reservation by reference code (case-insensitive, optional '#')."""
        normalized = self.normalize_id(booking_id)
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM bookings WHERE UPPER(booking_id) = UPPER(?)",
                (normalized,),
            ).fetchone()
        return self._row_to_booking(row) if row else None

    def update(self, booking: BookingRecord) -> BookingRecord:
        """Update an existing reservation and mark its status as MODIFIED."""
        if not booking.booking_id:
            raise ValueError("Cannot update a booking without booking_id.")
        booking.updated_at = datetime.now().isoformat(timespec="seconds")
        if booking.status != BookingStatus.CANCELLED:
            booking.status = BookingStatus.MODIFIED

        with self._connect() as conn:
            cursor = conn.execute(
                """
                UPDATE bookings
                SET guest_name = ?,
                    check_in = ?,
                    check_out = ?,
                    num_guests = ?,
                    room_type = ?,
                    breakfast_included = ?,
                    payment_method = ?,
                    total_price_eur = ?,
                    status = ?,
                    updated_at = ?
                WHERE UPPER(booking_id) = UPPER(?)
                """,
                (
                    booking.guest_name,
                    booking.check_in.isoformat() if booking.check_in else "",
                    booking.check_out.isoformat() if booking.check_out else "",
                    booking.num_guests,
                    booking.room_type.value if booking.room_type else "",
                    int(bool(booking.breakfast_included)),
                    booking.payment_method.value if booking.payment_method else "",
                    booking.total_price_eur or 0,
                    booking.status.value,
                    booking.updated_at,
                    booking.booking_id,
                ),
            )
            conn.commit()
            if cursor.rowcount == 0:
                raise KeyError(f"Booking {booking.booking_id} not found.")
        return booking

    def cancel(self, booking_id: str) -> Optional[BookingRecord]:
        """Mark an existing reservation as CANCELLED (soft delete for auditability)."""
        existing = self.get(booking_id)
        if existing is None:
            return None
        existing.status = BookingStatus.CANCELLED
        existing.updated_at = datetime.now().isoformat(timespec="seconds")
        with self._connect() as conn:
            conn.execute(
                "UPDATE bookings SET status = ?, updated_at = ? WHERE UPPER(booking_id) = UPPER(?)",
                (existing.status.value, existing.updated_at, existing.booking_id),
            )
            conn.commit()
        return existing

    def list_all(self) -> list[BookingRecord]:
        """Return all persisted bookings ordered by most recently updated."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM bookings ORDER BY updated_at DESC"
            ).fetchall()
        return [self._row_to_booking(row) for row in rows]

    @staticmethod
    def normalize_id(booking_id: str) -> str:
        """Normalize user-provided reference IDs (e.g. 'gh-8821' -> '#GH-8821')."""
        cleaned = booking_id.strip().upper()
        if not cleaned.startswith("#"):
            cleaned = f"#{cleaned}"
        return cleaned

    @staticmethod
    def _row_to_booking(row: sqlite3.Row) -> BookingRecord:
        return BookingRecord(
            booking_id=row["booking_id"],
            guest_name=row["guest_name"],
            check_in=date.fromisoformat(row["check_in"]),
            check_out=date.fromisoformat(row["check_out"]),
            num_guests=int(row["num_guests"]),
            room_type=RoomType(row["room_type"]),
            breakfast_included=bool(row["breakfast_included"]),
            payment_method=PaymentMethod(row["payment_method"]),
            total_price_eur=int(row["total_price_eur"]),
            status=BookingStatus(row["status"]),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )
