"""Polished two-column Streamlit Web UI for Grand Horizon Hotel Booking Chatbot.

Launch locally:
    streamlit run src/presentation/app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure project root is importable when launched via `streamlit run src/presentation/app.py`
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from src.dialogue.dialogue_manager import DialogueManager
from src.domain.models import BookingStatus

STATUS_BADGE_COLORS: dict[BookingStatus, tuple[str, str]] = {
    BookingStatus.PENDING: ("#FEF3C7", "#92400E"),
    BookingStatus.CONFIRMED: ("#D1FAE5", "#065F46"),
    BookingStatus.MODIFIED: ("#DBEAFE", "#1E40AF"),
    BookingStatus.CANCELLED: ("#FEE2E2", "#991B1B"),
}


def init_session() -> None:
    if "manager" not in st.session_state:
        st.session_state.manager = DialogueManager()
    if "messages" not in st.session_state:
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": (
                    "Welcome to **Grand Horizon Hotel**! I can help you book a room, "
                    "check/modify/cancel an existing reservation, or answer hotel FAQs."
                ),
            }
        ]


def render_live_booking_card(manager: DialogueManager) -> None:
    booking = manager.booking
    bg, fg = STATUS_BADGE_COLORS.get(booking.status, ("#E2E8F0", "#334155"))

    st.markdown(
        f"""
        <div style="border:1px solid #CBD5E1; border-radius:10px; padding:16px; background:#F8FAFC;">
          <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:10px;">
            <span style="font-size:1.05rem; font-weight:700; color:#1B365D;">Live Booking Card</span>
            <span style="background:{bg}; color:{fg}; padding:3px 10px; border-radius:12px; font-size:0.75rem; font-weight:700;">
              {booking.status.value}
            </span>
          </div>
          <hr style="margin:6px 0 10px 0; border:none; border-top:1px solid #E2E8F0;"/>
          <p style="margin:4px 0;"><strong>Ref ID:</strong> {booking.booking_id or "—"}</p>
          <p style="margin:4px 0;"><strong>Guest:</strong> {booking.guest_name or "—"}</p>
          <p style="margin:4px 0;"><strong>Check-in:</strong> {booking.check_in.isoformat() if booking.check_in else "—"}</p>
          <p style="margin:4px 0;"><strong>Check-out:</strong> {booking.check_out.isoformat() if booking.check_out else "—"}</p>
          <p style="margin:4px 0;"><strong>Nights:</strong> {booking.nights if booking.nights else "—"}</p>
          <p style="margin:4px 0;"><strong>Guests:</strong> {booking.num_guests if booking.num_guests else "—"}</p>
          <p style="margin:4px 0;"><strong>Room:</strong> {booking.room_type.value if booking.room_type else "—"}</p>
          <p style="margin:4px 0;"><strong>Breakfast:</strong> {"Included" if booking.breakfast_included else ("No" if booking.breakfast_included is False else "—")}</p>
          <p style="margin:4px 0;"><strong>Payment:</strong> {booking.payment_method.value if booking.payment_method else "—"}</p>
          <hr style="margin:10px 0 8px 0; border:none; border-top:1px solid #E2E8F0;"/>
          <p style="margin:0; font-size:1.1rem; font-weight:700; color:#0F766E;">
            Total: {f"€{booking.total_price_eur}" if booking.total_price_eur is not None else "—"}
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.caption(f"FSM State: `{manager.state.value}`")

    if st.button("New Booking / Reset Session", use_container_width=True):
        manager.reset_session()
        st.session_state.messages = [
            {"role": "assistant", "content": "Session reset. How may I assist you at Grand Horizon Hotel?"}
        ]
        st.rerun()

    with st.expander("Stored Reservations (SQLite)", expanded=False):
        records = manager.repository.list_all()
        if not records:
            st.write("No bookings saved yet.")
        else:
            for rec in records[:5]:
                st.markdown(
                    f"**{rec.booking_id}** · {rec.guest_name} · "
                    f"{rec.check_in}→{rec.check_out} · €{rec.total_price_eur} (`{rec.status.value}`)"
                )


def main() -> None:
    st.set_page_config(page_title="Grand Horizon Hotel — AI Concierge", page_icon="🏨", layout="wide")
    init_session()
    manager: DialogueManager = st.session_state.manager

    st.markdown("### Grand Horizon Hotel — Conversational AI Booking Concierge")
    st.caption("Offline Hybrid ML (TF-IDF + LinearSVC) · Deterministic FSM · Embedded SQLite")

    col_chat, col_card = st.columns([2.2, 1.0], gap="large")

    with col_card:
        render_live_booking_card(manager)

    with col_chat:
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        if prompt := st.chat_input("Type your message (e.g., 'I'd like to book a room')..."):
            st.session_state.messages.append({"role": "user", "content": prompt})
            response = manager.handle_message(prompt)
            st.session_state.messages.append({"role": "assistant", "content": response.reply})
            st.rerun()


if __name__ == "__main__":
    main()
