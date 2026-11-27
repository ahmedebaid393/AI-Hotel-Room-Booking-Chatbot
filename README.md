# 🏨 Grand Horizon Hotel — Conversational AI Booking Chatbot

![Python](https://img.shields.io/badge/Python-3.11%2B-1B365D?style=flat-square&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/NLU-scikit--learn-2B6CB0?style=flat-square&logo=scikit-learn&logoColor=white)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-0F766E?style=flat-square&logo=streamlit&logoColor=white)
![SQLite](https://img.shields.io/badge/Database-SQLite-4A5568?style=flat-square&logo=sqlite&logoColor=white)
![Tests](https://img.shields.io/badge/pytest-21%2F21%20passed-16A34A?style=flat-square)
![Coverage](https://img.shields.io/badge/Core%20Coverage-90%25-0F766E?style=flat-square)
![Macro-F1](https://img.shields.io/badge/5--Fold%20CV%20Macro--F1-86.2%25-D97706?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-334155?style=flat-square)

A **100% offline, locally executable conversational AI chatbot** for hotel room reservations built with a **Hybrid Lightweight ML + Deterministic Finite State Machine (FSM)** architecture. Designed to deliver natural multi-turn conversations with **zero pricing or date hallucinations**, full **SQLite CRUD persistence**, and a real-time **Streamlit Live Booking Card**.

> **Context:** Built as an end-to-end applied AI engineering showcase for **Project: AI Use Case (DLMAIPAIUC01)**, M.Sc. in Artificial Intelligence at IU International University of Applied Sciences.

---

## Why Hybrid Lightweight ML + Deterministic FSM?

| Design Goal | Pure Cloud LLM / SaaS | Heavy Local 7B LLM | **This Architecture (Hybrid ML + FSM)** |
| :--- | :---: | :---: | :---: |
| **100% Offline & Reproducible** | No (API keys / costs) | Partial (GPU / 8+ GB RAM) | **Yes (CPU, <15s `pip install`)** |
| **Zero Date/Price Hallucinations** | No | No | **Yes (deterministic guards & pricing)** |
| **Multi-Intent & Paraphrasing** | High | High | **High (`Word + Char-wb` TF-IDF + LinearSVC)** |
| **Rigorous ML Benchmarking** | Opaque | Hard to reproduce | **5-Fold Stratified CV, Macro-F1, Confusion Matrix** |

---

## Core Capabilities

- **Mandatory & Optional Slot Collection:** Conversationally captures *Guest Name*, *Check-in/Check-out Dates*, *Number of Guests*, *Room Category*, *Breakfast Option*, and *Payment Method* (`Credit Card Pre-authorization` or `Pay upon Arrival`).
- **Multi-Intent Clause Splitting:** Handles compound turns in one message (e.g., *"Yes, please add breakfast. Also, what time is check-in?"*) by splitting clauses before intent classification.
- **State-Preserving FAQ Concierge:** Answers side questions (*check-in/out hours, free underground parking, Wi-Fi, airport shuttle, room rates*) mid-booking without losing any captured slots.
- **Full Booking Lifecycle (SQLite CRUD):**
  - **Create:** Generates unique booking reference codes (e.g., `#GH-8821`) and persists to `hotel_booking.db`.
  - **Retrieve:** Look up any booking by reference ID across sessions.
  - **Modify:** Inline pre-confirmation edits or post-booking modifications with automatic price recalculation (`MODIFIED`).
  - **Cancel:** Two-step confirmed soft-cancellation (`CANCELLED`).
- **Deterministic Validation & Pricing Engine:** Enforces future check-in dates, `check_out > check_in`, 30-night cap, and strict room capacity guards.

| Room Category | Nightly Rate | Max Guests | Breakfast Surcharge |
| :--- | :---: | :---: | :---: |
| **Single** | €90 / night | 1 | €18 / guest / night |
| **Deluxe Double** | €130 / night | 2 | €18 / guest / night |
| **Executive Suite** | €220 / night | 4 | €18 / guest / night |

---

## System Architecture

```mermaid
flowchart LR
    Guest["Hotel Guest"] -->|Utterance| UI["Presentation Layer\nStreamlit UI + Live Card / CLI"]
    UI -->|Reply + Live State| Guest
    UI -->|Raw Text| NLU["NLU Layer\nClause Splitter + Word/Char TF-IDF + LinearSVC\nRegex & python-dateutil Extractors"]
    NLU -->|Intents + Slots| DM["Dialogue Manager\n13-State Deterministic FSM\n+ FAQ Interrupt Stack"]
    DM <-->|Validate / Price| Domain["Domain Service\nDate & Capacity Guards\nDeterministic EUR Pricing"]
    DM <-->|CRUD| Repo["Persistence Layer\nSQLite Repository (sqlite3)"]
    Repo <--> DB[("hotel_booking.db")]
    DM -.->|Response + Booking Record| UI
```

---

## NLU Evaluation & Iterative Optimization

Evaluated on **280 balanced utterances across 14 domain intents** (20 utterances/intent) using **5-fold Stratified Cross-Validation** (`evaluation/benchmark.py`):

| Model | Accuracy | Macro Precision | Macro Recall | **Macro-F1** |
| :--- | :---: | :---: | :---: | :---: |
| Baseline 1: Keyword Matcher | 73.6% | 86.4% | 73.6% | 72.6% |
| Baseline 2: Word TF-IDF (1–2) + Logistic Regression | 80.4% | 81.3% | 80.4% | 80.4% |
| **Proposed: Word (1–2) + Char-wb (3–5) TF-IDF + LinearSVC** | **86.4%** | **87.0%** | **86.4%** | **86.2%** |

> **Iterative Optimization Gain:** Expanding the dataset from 211 → 280 utterances and introducing a `FeatureUnion` of word `(1,2)` + character-wb `(3,5)` n-grams lifted Macro-F1 from **72.0% → 86.2% (+14.2 pp)** while handling hyphenation (`wi-fi`/`wifi`, `check-in`/`checkin`) and typos.

<p align="center">
  <img src="evaluation/model_comparison.png" alt="NLU Model Comparison (5-Fold Stratified CV)" width="49%" />
  <img src="evaluation/confusion_matrix.png" alt="5-Fold Stratified CV Confusion Matrix" width="49%" />
</p>

---

## Verified 10-Turn Conversation Flow

| Turn | Guest Input | System Action & State |
| :---: | :--- | :--- |
| 1 | *"Hi, I'd like to book a room at Grand Horizon Hotel for next month."* | Intent `book_room` → `COLLECTING_NAME` |
| 2 | *"My name is Alex Mercer."* | Saved `guest_name` → `COLLECTING_DATES` |
| 3 | *"Check-in on December 12th, check-out on December 15th."* | Validated 3 nights → `COLLECTING_PARTY_ROOM` |
| 4 | *"We are 2 adults. We would like a Deluxe Double room."* | Capacity OK (2/2) → `COLLECTING_BREAKFAST` |
| 5 | *"Yes, please add breakfast. Also, what time is check-in?"* | **Multi-intent:** FAQ (3:00 PM) + Breakfast=`True` → `COLLECTING_PAYMENT` |
| 6 | *"I will pay upon arrival at the hotel."* | Calculated **€498** (`3 × (€130 + 2×€18)`) → `AWAITING_CONFIRMATION` |
| 7 | *"Details look great, please confirm booking."* | Persisted to SQLite (`#GH-XXXX`) → `CONFIRMED` |
| 8 | *"Does the hotel provide free parking for guests?"* | FAQ Concierge answered; booking state preserved |
| 9 | *"Actually, could we change the check-out date to December 16th?"* | SQLite `UPDATE` → 4 nights, recalculated **€664** (`MODIFIED`) |
| 10 | *"Thank you so much! That is all. Goodbye!"* | Polite closing → `IDLE` |

---

## Project Structure

```text
hotel_chatbot/
├── src/
│   ├── domain/
│   │   ├── models.py            # Typed dataclasses, enums, room catalog
│   │   └── pricing.py           # Date/capacity validation guards & EUR pricing engine
│   ├── nlu/
│   │   ├── dataset.json         # 280 curated utterances across 14 balanced intents
│   │   ├── classifier.py        # Clause splitter + Word/Char TF-IDF + Calibrated LinearSVC
│   │   └── entity_extractor.py  # Deterministic regex + python-dateutil slot extraction
│   ├── dialogue/
│   │   ├── state_machine.py     # 13 FSM states & hotel FAQ knowledge base
│   │   └── dialogue_manager.py  # Stateful orchestrator (booking, CRUD, FAQ stack)
│   ├── storage/
│   │   └── repository.py        # Embedded SQLite CRUD adapter (hotel_booking.db)
│   └── presentation/
│       ├── app.py               # Two-column Streamlit UI (Chat + Live Booking Card)
│       └── cli.py               # Interactive terminal CLI
├── evaluation/
│   ├── benchmark.py             # 5-fold Stratified CV benchmark & plot generator
│   ├── results.json             # Reproducible evaluation metrics
│   ├── model_comparison.png     # Model comparison bar chart
│   └── confusion_matrix.png     # 14×14 CV confusion matrix heatmap
├── tests/
│   ├── test_domain.py           # Pricing & validation guard tests
│   ├── test_nlu.py              # Classifier, clause splitter & extractor tests
│   ├── test_storage.py          # SQLite CRUD persistence tests
│   └── test_dialogue.py         # Full 10-turn E2E, FAQ, CRUD & recovery tests
├── requirements.txt
└── README.md
```

---

## Quick Start

```bash
# 1. Clone and enter the project
git clone git@github.com:ahmedebaid393/AI-Hotel-Room-Booking-Chatbot.git
cd AI-Hotel-Room-Booking-Chatbot

# 2. Create a virtual environment and install dependencies (<15s on CPU)
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 3. Launch the Streamlit Web UI (Chat + Live Booking Card)
streamlit run src/presentation/app.py

# Or launch the terminal CLI
python -m src.presentation.cli
```

---

## Testing & Benchmarking

```bash
# Run full automated test suite with coverage report (21/21 passing, 90% core coverage)
PYTHONPATH=. pytest --cov=src --cov-report=term-missing

# Reproduce 5-fold Stratified CV benchmark & regenerate plots
PYTHONPATH=. python evaluation/benchmark.py
```

---

## References

- Jurafsky, D., & Martin, J. H. (2024). *Speech and language processing* (3rd ed., Ch. 15: Chatbots & Dialogue Systems). Stanford University.
- Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
- Streamlit Inc. (2024). *Streamlit documentation*. https://docs.streamlit.io/
- SQLite Consortium. (2024). *SQLite documentation*. https://www.sqlite.org/docs.html

---

## Author

**Ahmed Ebid** — Senior Software Engineer & M.Sc. AI Candidate  
Released under the [MIT License](LICENSE).
