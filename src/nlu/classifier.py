"""Lightweight offline intent classifier with clause splitting for multi-intent inputs.

Implements a scikit-learn TF-IDF + LinearSVC/LogisticRegression pipeline trained on
`dataset.json`, plus a rule-based keyword baseline for academic benchmarking.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

DEFAULT_DATASET_PATH = Path(__file__).parent / "dataset.json"
DEFAULT_CONFIDENCE_THRESHOLD = 0.28


@dataclass(frozen=True)
class IntentPrediction:
    """Predicted intent label, calibrated confidence score, and source clause."""

    intent: str
    confidence: float
    clause: str


def split_clauses(text: str) -> list[str]:
    """Split a multi-sentence/multi-intent utterance into individual clauses.

    Example:
        "Yes, please add breakfast. Also, what time is check-in?"
        -> ["Yes, please add breakfast", "what time is check-in?"]
    """
    cleaned = text.strip()
    if not cleaned:
        return []

    # Split on sentence-ending punctuation or explicit transition phrases like "Also," / "And also"
    raw_parts = re.split(r"(?<=[.!?])\s+|\b(?:also|and also|by the way)\b[,\s]*", cleaned, flags=re.IGNORECASE)
    clauses = [part.strip(" ,;") for part in raw_parts if part and part.strip(" ,;")]
    return clauses or [cleaned]


def load_dataset(dataset_path: Path | str = DEFAULT_DATASET_PATH) -> tuple[list[str], list[str]]:
    """Load utterance texts and intent labels from dataset.json."""
    with open(dataset_path, "r", encoding="utf-8") as fh:
        payload = json.load(fh)

    texts: list[str] = []
    labels: list[str] = []
    for intent, utterances in payload["intents"].items():
        for utterance in utterances:
            texts.append(utterance)
            labels.append(intent)
    return texts, labels


class IntentClassifier:
    """Offline ML intent classifier powered by TF-IDF + LogisticRegression or LinearSVC."""

    def __init__(
        self,
        model_type: Literal["logreg", "linearsvc"] = "linearsvc",
        dataset_path: Path | str = DEFAULT_DATASET_PATH,
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    ) -> None:
        self.model_type = model_type
        self.dataset_path = Path(dataset_path)
        self.confidence_threshold = confidence_threshold
        self.pipeline: Pipeline = self._build_pipeline(model_type)
        self.is_trained: bool = False

    @staticmethod
    def _build_pipeline(model_type: Literal["logreg", "linearsvc"]) -> Pipeline:
        # Combine word (1-2) and character-wb (3-5) TF-IDF features to handle
        # short utterances, hyphenation (wi-fi/wifi, check-in/checkin), and typos.
        features = FeatureUnion(
            [
                (
                    "word_tfidf",
                    TfidfVectorizer(
                        lowercase=True,
                        ngram_range=(1, 2),
                        sublinear_tf=True,
                        strip_accents="unicode",
                    ),
                ),
                (
                    "char_tfidf",
                    TfidfVectorizer(
                        lowercase=True,
                        analyzer="char_wb",
                        ngram_range=(3, 5),
                        sublinear_tf=True,
                    ),
                ),
            ]
        )
        if model_type == "logreg":
            clf = LogisticRegression(C=5.0, max_iter=1000, random_state=42)
        else:
            # Wrap LinearSVC in CalibratedClassifierCV so predict_proba is available
            clf = CalibratedClassifierCV(
                LinearSVC(C=1.0, random_state=42),
                cv=3,
                method="sigmoid",
            )
        return Pipeline([("features", features), ("clf", clf)])

    def train(self) -> "IntentClassifier":
        """Train the intent pipeline on the local JSON dataset."""
        texts, labels = load_dataset(self.dataset_path)
        self.pipeline.fit(texts, labels)
        self.is_trained = True
        return self

    def predict_single(self, text: str) -> IntentPrediction:
        """Predict the top intent and confidence for a single clause."""
        if not self.is_trained:
            self.train()

        cleaned = text.strip()
        if not cleaned:
            return IntentPrediction(intent="fallback", confidence=0.0, clause="")

        probs = self.pipeline.predict_proba([cleaned])[0]
        best_idx = int(np.argmax(probs))
        best_conf = float(probs[best_idx])
        best_intent = str(self.pipeline.classes_[best_idx])

        if best_conf < self.confidence_threshold:
            return IntentPrediction(intent="fallback", confidence=best_conf, clause=cleaned)
        return IntentPrediction(intent=best_intent, confidence=best_conf, clause=cleaned)

    def predict_clauses(self, text: str) -> list[IntentPrediction]:
        """Split a user utterance into clauses and predict an intent for each clause."""
        clauses = split_clauses(text)
        return [self.predict_single(clause) for clause in clauses]
