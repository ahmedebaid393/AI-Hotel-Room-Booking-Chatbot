"""Deterministic entity/slot extraction using regex and python-dateutil."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Optional

from dateutil import parser as date_parser

from src.domain.models import PaymentMethod, RoomType

_NON_NAME_WORDS = {
    "hi", "hello", "hey", "yes", "no", "nope", "nah", "cancel", "help", "bye",
    "goodbye", "none", "skip", "anonymous", "unknown", "nothing", "whatever",
    "flexible", "anytime", "name", "n/a", "na", "never", "mind", "pass", "secret",
    "don't", "dont", "doesn't", "didn't", "can't", "won't", "isn't", "aren't",
    "know", "idk", "not", "sure", "maybe", "later", "wait", "why", "what", "who",
    "where", "when", "how", "can", "could", "would", "should", "want", "need",
    "book", "room", "hotel", "please", "thanks", "thank", "you", "me", "my",
    "the", "for", "about", "just", "test", "testing", "guest", "user", "anyone",
}
_CONTRACTION_PATTERN = re.compile(r"\b\w+(?:n't|'re|'ve|'ll|'m|'d)\b", flags=re.IGNORECASE)
_NIGHTS_PATTERN = re.compile(r"\bfor\s+(\d{1,2})\s+nights?\b", flags=re.IGNORECASE)

# Patterns for dates: ISO (2026-12-12), EU (12.12.2026 / 12/12/2026), natural ("December 12th", "Dec 12, 2026")
_MONTH_NAMES = (
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
)
_DATE_TOKEN_PATTERN = re.compile(
    rf"(?:"
    rf"\b\d{{4}}-\d{{1,2}}-\d{{1,2}}\b|"
    rf"\b\d{{1,2}}[./]\d{{1,2}}[./]\d{{2,4}}\b|"
    rf"\b{_MONTH_NAMES}\s+\d{{1,2}}(?:st|nd|rd|th)?(?:,?\s*\d{{4}})?\b|"
    rf"\b\d{{1,2}}(?:st|nd|rd|th)?\s+(?:of\s+)?{_MONTH_NAMES}(?:,?\s*\d{{4}})?\b"
    rf")",
    flags=re.IGNORECASE,
)

_BOOKING_ID_PATTERN = re.compile(r"#?GH-\d{4}", flags=re.IGNORECASE)

_GUEST_COUNT_PATTERN = re.compile(
    r"\b(\d+)\s*(?:guests?|adults?|people|persons?|travelers?|travellers?|pax)\b",
    flags=re.IGNORECASE,
)
_CHILDREN_COUNT_PATTERN = re.compile(
    r"\b(\d+)\s*(?:children|kids?|child|infants?|bab(?:y|ies))\b",
    flags=re.IGNORECASE,
)
_WORD_NUMBERS = {"one": 1, "two": 2, "three": 3, "four": 4, "solo": 1, "couple": 2}
_NAME_INTRO_PATTERN = re.compile(
    r"(?:my name is|i am|i'm|name(?:\s+is)?[:\s]+|it(?:'s| is)\s+for|under the name)\s+([A-Za-z][A-Za-z'\-]+(?:\s+[A-Za-z][A-Za-z'\-]+){0,3})",
    flags=re.IGNORECASE,
)


@dataclass
class ExtractedEntities:
    """Structured slots extracted deterministically from a user utterance."""

    guest_name: Optional[str] = None
    check_in: Optional[date] = None
    check_out: Optional[date] = None
    single_date: Optional[date] = None
    date_target: Optional[str] = None  # "check_in" | "check_out" | None
    flexible_dates: bool = False
    num_guests: Optional[int] = None
    room_type: Optional[RoomType] = None
    breakfast_included: Optional[bool] = None
    payment_method: Optional[PaymentMethod] = None
    booking_id: Optional[str] = None


class EntityExtractor:
    """Rule-based deterministic extractor for hotel booking entities."""

    def __init__(self, reference_date: Optional[date] = None) -> None:
        self._reference_date = reference_date

    @property
    def reference_date(self) -> date:
        return self._reference_date or date.today()

    def extract(self, text: str, expecting_name: bool = False, expecting_guests: bool = False) -> ExtractedEntities:
        """Extract all recognizable hotel booking entities from raw user text."""
        entities = ExtractedEntities()
        entities.booking_id = self.extract_booking_id(text)
        entities.room_type = self.extract_room_type(text)
        entities.num_guests = self.extract_guest_count(text, expecting_guests=expecting_guests)
        entities.payment_method = self.extract_payment_method(text)
        entities.breakfast_included = self.extract_breakfast(text)
        entities.guest_name = self.extract_name(text, expecting_name=expecting_name)

        check_in, check_out, single_date, target = self.extract_dates(text)
        entities.check_in = check_in
        entities.check_out = check_out
        entities.single_date = single_date
        entities.date_target = target
        entities.flexible_dates = any(
            kw in text.lower() for kw in ("flexible", "anytime", "any time", "whenever", "doesn't matter", "open dates")
        )
        return entities

    def extract_booking_id(self, text: str) -> Optional[str]:
        match = _BOOKING_ID_PATTERN.search(text)
        if not match:
            return None
        code = match.group(0).upper()
        return code if code.startswith("#") else f"#{code}"

    def extract_room_type(self, text: str) -> Optional[RoomType]:
        lowered = text.lower()
        if "executive" in lowered or "suite" in lowered:
            return RoomType.EXECUTIVE_SUITE
        if "deluxe" in lowered or "double" in lowered:
            return RoomType.DELUXE_DOUBLE
        if "single" in lowered:
            return RoomType.SINGLE
        return None

    def extract_guest_count(self, text: str, expecting_guests: bool = False) -> Optional[int]:
        adults = sum(int(m) for m in _GUEST_COUNT_PATTERN.findall(text))
        children = sum(int(m) for m in _CHILDREN_COUNT_PATTERN.findall(text))

        # Handle mixed shorthand like "2, 1 infant" (unlabeled leading adult count + labeled child/infant)
        if expecting_guests and adults == 0 and children > 0:
            leading = re.match(r"^\s*(\d{1,2})\s*(?:[,+&]|and\b)", text.strip(), flags=re.IGNORECASE)
            if leading:
                adults = int(leading.group(1))

        total = adults + children
        if total > 0:
            return total

        # Fallback: standalone digit like "2" or "for 3"
        standalone = re.fullmatch(r"\s*(?:for\s+)?(\d{1,2})\s*", text.strip(), flags=re.IGNORECASE)
        if standalone:
            return int(standalone.group(1))

        # When actively asking for guests/room, accept bare numbers alongside room names
        # e.g., "2, Deluxe Double", "2 and Deluxe Double", "two in a double"
        if expecting_guests:
            bare_num = re.search(r"\b(\d{1,2})\b", text)
            if bare_num:
                return int(bare_num.group(1))
            for word, val in _WORD_NUMBERS.items():
                if re.search(rf"\b{word}\b", text, flags=re.IGNORECASE):
                    return val
        return None

    def extract_payment_method(self, text: str) -> Optional[PaymentMethod]:
        lowered = text.lower()
        if any(kw in lowered for kw in ("credit", "card", "visa", "mastercard", "pre-auth", "preauth", "online")):
            return PaymentMethod.CREDIT_CARD
        if any(kw in lowered for kw in ("arrival", "at the hotel", "on-site", "onsite", "cash", "reception", "front desk")):
            return PaymentMethod.ON_ARRIVAL
        return None

    def extract_breakfast(self, text: str) -> Optional[bool]:
        lowered = text.lower()
        if "breakfast" in lowered:
            if any(neg in lowered for neg in ("no breakfast", "without breakfast", "skip breakfast", "remove breakfast", "exclude")):
                return False
            if any(pos in lowered for pos in ("add breakfast", "with breakfast", "include breakfast", "yes", "please")):
                return True
        return None

    def extract_name(self, text: str, expecting_name: bool = False) -> Optional[str]:
        match = _NAME_INTRO_PATTERN.search(text)
        if match:
            return self._clean_name(match.group(1))

        if expecting_name:
            # Accept direct name replies like "Alex Mercer" or "O'Connor",
            # while rejecting refusals, contractions ("don't know"), and non-name phrases.
            stripped = text.strip().strip(".!,?")
            if _CONTRACTION_PATTERN.search(stripped):
                return None
            if re.fullmatch(r"[A-Za-z][A-Za-z'\-]+(?:\s+[A-Za-z][A-Za-z'\-]+){0,3}", stripped):
                words = {w.lower() for w in stripped.split()}
                if not words.intersection(_NON_NAME_WORDS):
                    return self._clean_name(stripped)
        return None

    def extract_dates(self, text: str) -> tuple[Optional[date], Optional[date], Optional[date], Optional[str]]:
        """Extract check-in/check-out dates, relative phrases ('tomorrow for 3 nights'), or single dates."""
        lowered = text.lower()
        ref = self.reference_date

        # Relative date phrases (e.g., "tomorrow for 3 nights", "next weekend", "next week")
        nights_match = _NIGHTS_PATTERN.search(lowered)
        nights_count = int(nights_match.group(1)) if nights_match else None

        if "next weekend" in lowered:
            days_until_fri = (4 - ref.weekday()) % 7
            if days_until_fri == 0:
                days_until_fri = 7
            fri = ref + timedelta(days=days_until_fri)
            return fri, fri + timedelta(days=nights_count or 2), None, None

        if "tomorrow" in lowered:
            start = ref + timedelta(days=1)
            if nights_count:
                return start, start + timedelta(days=nights_count), None, None
            return None, None, start, "check_in"

        if "next week" in lowered:
            start = ref + timedelta(days=7)
            if nights_count:
                return start, start + timedelta(days=nights_count), None, None
            return start, start + timedelta(days=2), None, None

        raw_matches = _DATE_TOKEN_PATTERN.findall(text)
        parsed_dates: list[date] = []

        for token in raw_matches:
            parsed = self._parse_date_token(token, ref)
            if parsed is not None:
                parsed_dates.append(parsed)

        target: Optional[str] = None
        if any(kw in lowered for kw in ("check-out", "checkout", "check out", "leaving", "departure", "until")):
            target = "check_out"
        elif any(kw in lowered for kw in ("check-in", "checkin", "check in", "arriving", "arrival", "from")):
            target = "check_in"

        if len(parsed_dates) >= 2:
            return parsed_dates[0], parsed_dates[1], None, None
        if len(parsed_dates) == 1:
            if nights_count:
                return parsed_dates[0], parsed_dates[0] + timedelta(days=nights_count), None, None
            return None, None, parsed_dates[0], target
        return None, None, None, target

    @staticmethod
    def _parse_date_token(token: str, ref: date) -> Optional[date]:
        has_year = bool(re.search(r"\b\d{4}\b", token))
        dayfirst = bool(re.match(r"^\d{1,2}[./]\d{1,2}[./]\d{2,4}$", token.strip()))
        try:
            default_dt = datetime(ref.year, 1, 1)
            dt = date_parser.parse(token, default=default_dt, dayfirst=dayfirst)
            result = dt.date()
            # Year rollover: if user omitted year and date already passed this year, roll to next year
            if not has_year and result < ref:
                result = result.replace(year=ref.year + 1)
            return result
        except (ValueError, OverflowError):
            return None

    @staticmethod
    def _clean_name(raw_name: str) -> str:
        return " ".join(part.capitalize() for part in raw_name.strip().split())
