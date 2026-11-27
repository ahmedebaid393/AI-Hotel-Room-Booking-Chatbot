"""Polished two-column Streamlit Web UI for Grand Horizon Hotel Booking Chatbot.

Theme-adaptive design (high contrast in both Dark Mode and Light Mode).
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
from src.nlu.classifier import IntentClassifier

STATUS_BADGE_STYLES: dict[BookingStatus, tuple[str, str, str]] = {
    BookingStatus.PENDING: ("#FEF3C7", "#92400E", "#F59E0B"),
    BookingStatus.CONFIRMED: ("#D1FAE5", "#065F46", "#10B981"),
    BookingStatus.MODIFIED: ("#DBEAFE", "#1E40AF", "#3B82F6"),
    BookingStatus.CANCELLED: ("#FEE2E2", "#991B1B", "#EF4444"),
}


@st.cache_resource(show_spinner=False)
def load_trained_classifier() -> IntentClassifier:
    """Train and cache the offline NLU model once per server lifecycle."""
    return IntentClassifier().train()


def init_session() -> None:
    if "manager" not in st.session_state:
        placeholder = st.empty()
        with placeholder.container():
            with st.spinner("Starting Grand Horizon Hotel AI Concierge — loading offline NLU model & SQLite database..."):
                classifier = load_trained_classifier()
                st.session_state.manager = DialogueManager(classifier=classifier)
        placeholder.empty()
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


def inject_custom_css() -> None:
    """Inject theme-aware CSS that renders with crisp contrast in Dark & Light modes."""
    st.markdown(
        """
        <style>
        .gh-card {
            background: var(--secondary-background-color);
            border: 1px solid rgba(148, 163, 184, 0.28);
            border-radius: 12px;
            padding: 18px 20px;
            margin-bottom: 12px;
            box-shadow: 0 4px 14px rgba(0, 0, 0, 0.12);
        }
        .gh-card-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding-bottom: 12px;
            margin-bottom: 12px;
            border-bottom: 1px solid rgba(148, 163, 184, 0.24);
        }
        .gh-card-title {
            font-size: 1.05rem;
            font-weight: 700;
            color: var(--text-color);
            letter-spacing: 0.01em;
        }
        .gh-row {
            display: flex;
            justify-content: space-between;
            align-items: baseline;
            padding: 6px 0;
            border-bottom: 1px dashed rgba(148, 163, 184, 0.18);
            font-size: 0.9rem;
        }
        .gh-row:last-of-type {
            border-bottom: none;
        }
        .gh-label {
            color: var(--text-color);
            opacity: 0.68;
            font-weight: 500;
        }
        .gh-val {
            color: var(--text-color);
            font-weight: 600;
            text-align: right;
        }
        .gh-total-box {
            margin-top: 14px;
            padding: 12px 14px;
            border-radius: 8px;
            background: rgba(15, 118, 110, 0.16);
            border: 1px solid rgba(20, 184, 166, 0.45);
            display: flex;
            justify-content: space-between;
            align-items: center;
        }
        .gh-total-label {
            font-size: 0.92rem;
            font-weight: 600;
            color: var(--text-color);
        }
        .gh-total-amount {
            font-size: 1.25rem;
            font-weight: 800;
            color: #14B8A6;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_live_booking_card(manager: DialogueManager) -> None:
    booking = manager.booking
    bg, fg, border = STATUS_BADGE_STYLES.get(booking.status, ("#E2E8F0", "#334155", "#94A3B8"))

    breakfast_str = (
        "Included (€18/guest/night)"
        if booking.breakfast_included is True
        else ("Not included" if booking.breakfast_included is False else "—")
    )
    rows = [
        ("Reference ID", booking.booking_id or "—"),
        ("Guest", booking.guest_name or "—"),
        ("Check-in", booking.check_in.isoformat() if booking.check_in else "—"),
        ("Check-out", booking.check_out.isoformat() if booking.check_out else "—"),
        ("Duration", f"{booking.nights} night(s)" if booking.nights else "—"),
        ("Guests", str(booking.num_guests) if booking.num_guests else "—"),
        ("Room Type", booking.room_type.value if booking.room_type else "—"),
        ("Breakfast", breakfast_str),
        ("Payment", booking.payment_method.value if booking.payment_method else "—"),
    ]
    rows_html = "".join(
        f'<div class="gh-row"><span class="gh-label">{label}</span><span class="gh-val">{value}</span></div>'
        for label, value in rows
    )
    total_str = f"€{booking.total_price_eur}" if booking.total_price_eur is not None else "—"

    st.markdown(
        f"""
        <div class="gh-card">
          <div class="gh-card-header">
            <span class="gh-card-title">Live Booking Summary</span>
            <span style="background:{bg}; color:{fg}; border:1px solid {border}; padding:2px 10px; border-radius:999px; font-size:0.74rem; font-weight:700;">
              {booking.status.value}
            </span>
          </div>
          {rows_html}
          <div class="gh-total-box">
            <span class="gh-total-label">Estimated Total</span>
            <span class="gh-total-amount">{total_str}</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.caption(f"FSM State: `{manager.state.value}`")

    if st.button("New Booking / Reset Session", use_container_width=True, type="primary"):
        manager.reset_session()
        st.session_state.messages = [
            {"role": "assistant", "content": "Session reset. How may I assist you at Grand Horizon Hotel?"}
        ]
        st.rerun()

    with st.expander("Stored Reservations (SQLite)", expanded=False):
        records = manager.repository.list_all()
        if not records:
            st.caption("No confirmed bookings saved yet.")
        else:
            for rec in records[:6]:
                st.markdown(
                    f"**{rec.booking_id}** · {rec.guest_name}  \n"
                    f"`{rec.check_in} → {rec.check_out}` · **€{rec.total_price_eur}** · `{rec.status.value}`"
                )
                st.divider()


def send_user_message(manager: DialogueManager, text: str) -> None:
    st.session_state.messages.append({"role": "user", "content": text})
    response = manager.handle_message(text)
    st.session_state.messages.append({"role": "assistant", "content": response.reply})
    st.rerun()


def main() -> None:
    st.set_page_config(page_title="Grand Horizon Hotel — AI Concierge", page_icon="🏨", layout="wide")
    inject_custom_css()

    # Render title immediately so the page is never blank during first-run model init
    st.markdown("## 🏨 Grand Horizon Hotel — Conversational AI Concierge")
    st.caption("100% Offline Hybrid ML (Word+Char TF-IDF + LinearSVC) · Deterministic FSM · Embedded SQLite")

    init_session()
    manager: DialogueManager = st.session_state.manager

    col_chat, col_card = st.columns([2.1, 1.05], gap="large")

    with col_card:
        render_live_booking_card(manager)

    with col_chat:
        # Quick demo prompt chips
        q1, q2, q3 = st.columns(3)
        if q1.button("Book a room", use_container_width=True):
            send_user_message(manager, "I'd like to book a room at Grand Horizon Hotel.")
        if q2.button("Check-in time?", use_container_width=True):
            send_user_message(manager, "What time is check-in and check-out?")
        if q3.button("Room prices?", use_container_width=True):
            send_user_message(manager, "What are your room rates?")

        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        if prompt := st.chat_input("Type your message (e.g., 'I'd like to book a room')..."):
            send_user_message(manager, prompt)


if __name__ == "__main__":
    main()
