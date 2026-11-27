# Grand Horizon Hotel — Conversational AI Booking Chatbot

**Course:** DLMAIPAIUC01 — Project: AI Use Case (IU International University of Applied Sciences)  
**Student:** Ahmed Ibrahim Ahmed Ebid (`IU14171988`)

## Overview
A 100% offline, locally executable conversational AI chatbot for hotel room reservations featuring:
- **Hybrid Lightweight NLU (`src/nlu/`):** Clause splitter for multi-intent inputs + `scikit-learn` TF-IDF + LinearSVC/LogisticRegression intent classifier + deterministic regex/`dateutil` entity extractors.
- **Deterministic Dialogue FSM (`src/dialogue/`):** Slot-filling state machine with chronological & room-capacity guards, full booking CRUD (Create, Retrieve, Modify, Cancel), and state-preserving FAQ interruptions.
- **Domain & Pricing Engine (`src/domain/`):** Deterministic EUR pricing (Single €90, Deluxe Double €130, Executive Suite €220/night; Breakfast €18/guest/night).
- **Embedded SQLite Persistence (`src/storage/`):** Zero-config `hotel_booking.db` with unique reference IDs (`#GH-XXXX`).
- **Two-Column Streamlit UI & CLI (`src/presentation/`):** Chat stream paired with a real-time **Live Booking Card**.

## Quick Start (CPU, Offline, <15 seconds)
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Launch Streamlit Web UI
streamlit run src/presentation/app.py

# Or launch Terminal CLI
python -m src.presentation.cli
```

## Automated Testing & ML Benchmarking
```bash
# Run full pytest suite with coverage report
pytest --cov=src --cov-report=term-missing

# Run 5-fold stratified CV benchmark & generate plots
python evaluation/benchmark.py
```
