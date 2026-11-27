"""Academic ML evaluation benchmark for Grand Horizon Hotel NLU models.

Compares three intent classification models using 5-fold Stratified Cross-Validation:
  1. Baseline 1: Rule-based Keyword Matcher
  2. Baseline 2: TF-IDF (1-2 grams) + Logistic Regression
  3. Proposed:   TF-IDF (1-2 grams) + LinearSVC

Generates:
  - evaluation/results.json (exact metrics)
  - evaluation/confusion_matrix.png (publication-grade heatmap for Phase 2 slides)
  - evaluation/model_comparison.png (Macro-F1 / Accuracy / Precision / Recall chart)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from src.nlu.classifier import load_dataset

KEYWORD_RULES: dict[str, tuple[str, ...]] = {
    "greet": ("hi", "hello", "hey", "good morning", "good afternoon", "good evening", "greetings", "howdy"),
    "book_room": ("book", "reserve", "reservation", "stay", "accommodation"),
    "retrieve_booking": ("check my", "show my", "look up", "retrieve", "find my", "view my", "status", "pull up", "display"),
    "modify_booking": ("change", "modify", "update", "edit", "reschedule", "switch", "extend"),
    "cancel_booking": ("cancel", "delete", "abort", "remove my", "call off", "void"),
    "confirm": ("yes", "confirm", "correct", "agreed", "absolutely", "sure", "yep"),
    "deny": ("no", "nope", "without", "decline", "skip", "nah", "negative", "never mind"),
    "faq_checkin_time": ("check-in", "check in", "check-out", "checkout", "hours", "deadline", "schedule"),
    "faq_parking": ("parking", "park", "garage"),
    "faq_wifi": ("wifi", "wi-fi", "internet", "wireless"),
    "faq_shuttle": ("shuttle", "airport", "transfer", "pickup", "transport"),
    "faq_pricing": ("price", "prices", "rate", "rates", "cost", "how much", "charge"),
    "provide_info": ("my name", "adults", "guests", "credit card", "arrival", "deluxe", "suite", "single"),
    "goodbye": ("bye", "goodbye", "exit", "quit", "see you", "take care", "that is all", "that's everything"),
}


def keyword_predict(texts: list[str]) -> list[str]:
    """Simple rule-based keyword baseline."""
    preds: list[str] = []
    for text in texts:
        lowered = text.lower()
        best_intent = "provide_info"
        best_hits = 0
        for intent, keywords in KEYWORD_RULES.items():
            hits = sum(1 for kw in keywords if kw in lowered)
            if hits > best_hits:
                best_hits = hits
                best_intent = intent
        preds.append(best_intent)
    return preds


def evaluate_predictions(y_true: list[str], y_pred: list[str]) -> dict[str, float]:
    acc = float(accuracy_score(y_true, y_pred))
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    return {
        "accuracy": round(acc, 4),
        "macro_precision": round(float(prec), 4),
        "macro_recall": round(float(rec), 4),
        "macro_f1": round(float(f1), 4),
    }


def plot_confusion_matrix(y_true: list[str], y_pred: list[str], labels: list[str], out_path: Path) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(8.2, 6.4), dpi=200)
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=8)

    short_labels = [lbl.replace("faq_", "faq:").replace("_booking", "") for lbl in labels]
    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(short_labels, rotation=42, ha="right", fontsize=8)
    ax.set_yticklabels(short_labels, fontsize=8)
    ax.set_xlabel("Predicted Intent", fontsize=9.5, fontweight="bold", color="#1B365D")
    ax.set_ylabel("True Intent", fontsize=9.5, fontweight="bold", color="#1B365D")
    ax.set_title("5-Fold Stratified CV Confusion Matrix (TF-IDF + LinearSVC)", fontsize=10.5, fontweight="bold", color="#1B365D", pad=10)

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = cm[i, j]
            if val > 0:
                ax.text(
                    j, i, str(val),
                    ha="center", va="center", fontsize=7.5,
                    color="white" if val > thresh else "#1B365D",
                    fontweight="bold" if i == j else "normal",
                )

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_model_comparison(results: dict[str, dict[str, float]], out_path: Path) -> None:
    models = list(results.keys())
    metrics = ["accuracy", "macro_precision", "macro_recall", "macro_f1"]
    metric_labels = ["Accuracy", "Macro Precision", "Macro Recall", "Macro F1"]
    colors = ["#1B365D", "#2B6CB0", "#0F766E", "#D97706"]

    x = np.arange(len(models))
    width = 0.19

    fig, ax = plt.subplots(figsize=(7.6, 3.8), dpi=200)
    for idx, (m, lbl, color) in enumerate(zip(metrics, metric_labels, colors)):
        vals = [results[model][m] * 100 for model in models]
        bars = ax.bar(x + (idx - 1.5) * width, vals, width, label=lbl, color=color, edgecolor="white")
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center", va="bottom", fontsize=7, color="#334155",
            )

    ax.set_ylim(0, 112)
    ax.set_ylabel("Score (%)", fontsize=9, fontweight="bold", color="#1B365D")
    ax.set_title("NLU Intent Classification Benchmark (5-Fold Stratified CV)", fontsize=10, fontweight="bold", color="#1B365D")
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=8.5, fontweight="bold", color="#1B365D")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.01), fontsize=8)

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def run_benchmark() -> dict[str, dict[str, float]]:
    texts, labels = load_dataset()
    unique_labels = sorted(set(labels))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # Baseline 1: Keyword matching
    kw_preds = keyword_predict(texts)

    # Baseline 2: Word TF-IDF + Logistic Regression
    logreg_pipe = Pipeline(
        [
            ("tfidf", TfidfVectorizer(lowercase=True, ngram_range=(1, 2), sublinear_tf=True)),
            ("clf", LogisticRegression(C=4.0, max_iter=1000, random_state=42)),
        ]
    )
    logreg_preds = cross_val_predict(logreg_pipe, texts, labels, cv=cv).tolist()

    # Proposed (Optimized): Word + Char-wb TF-IDF FeatureUnion + LinearSVC
    svc_pipe = Pipeline(
        [
            (
                "features",
                FeatureUnion(
                    [
                        ("word", TfidfVectorizer(lowercase=True, ngram_range=(1, 2), sublinear_tf=True)),
                        ("char", TfidfVectorizer(lowercase=True, analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
                    ]
                ),
            ),
            ("clf", LinearSVC(C=1.0, random_state=42)),
        ]
    )
    svc_preds = cross_val_predict(svc_pipe, texts, labels, cv=cv).tolist()

    results = {
        "Keyword Baseline": evaluate_predictions(labels, kw_preds),
        "Word TF-IDF + LogReg": evaluate_predictions(labels, logreg_preds),
        "Word+Char TF-IDF + LinearSVC": evaluate_predictions(labels, svc_preds),
    }

    out_dir = Path(__file__).parent
    with open(out_dir / "results.json", "w", encoding="utf-8") as fh:
        json.dump(
            {
                "num_samples": len(texts),
                "num_intents": len(unique_labels),
                "cv_folds": 5,
                "models": results,
            },
            fh,
            indent=2,
        )

    plot_confusion_matrix(labels, svc_preds, unique_labels, out_dir / "confusion_matrix.png")
    plot_model_comparison(results, out_dir / "model_comparison.png")

    print(f"Evaluated {len(texts)} utterances across {len(unique_labels)} intents (5-fold Stratified CV):")
    for model_name, metrics in results.items():
        print(
            f"  {model_name:<20} | Acc: {metrics['accuracy']*100:5.1f}% "
            f"| Prec: {metrics['macro_precision']*100:5.1f}% "
            f"| Rec: {metrics['macro_recall']*100:5.1f}% "
            f"| Macro-F1: {metrics['macro_f1']*100:5.1f}%"
        )
    return results


if __name__ == "__main__":
    run_benchmark()
