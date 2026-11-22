#!/usr/bin/env python3
"""
Evaluation Script for Multilingual Profanity Filter on test set.

Calculates overall and per-language metrics (Precision, Recall, F1, ROC-AUC).
"""

import sys
import argparse
import logging
from pathlib import Path

import pandas as pd
import numpy as np
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
from tqdm import tqdm

from classifier import MultilingualProfanityClassifier

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("EvaluateProfanity")

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"
HEAD_PATH = MODELS_DIR / "logistic_head.joblib"


def evaluate():
    parser = argparse.ArgumentParser(description="Evaluate Profanity Classifier on Test Set")
    parser.add_argument("--test-data", type=str, default=str(DATA_DIR / "test.parquet"), help="Test parquet/csv path")
    parser.add_argument("--head-path", type=str, default=str(HEAD_PATH), help="Trained head path")
    parser.add_argument("--max-samples", type=int, default=None, help="Max test samples to evaluate (default: all)")
    parser.add_argument("--threshold", type=float, default=0.5, help="Probability threshold")
    parser.add_argument("--batch-size", type=int, default=128, help="Inference batch size")
    args = parser.parse_args()

    head = args.head_path if Path(args.head_path).exists() else None
    classifier = MultilingualProfanityClassifier(logistic_head_path=head)

    test_file = Path(args.test_data)
    if not test_file.exists():
        test_file = test_file.with_suffix(".csv")
    df = pd.read_parquet(test_file) if test_file.suffix == ".parquet" else pd.read_csv(test_file)

    if args.max_samples and len(df) > args.max_samples:
        pos = df[df["label"] == 1].sample(n=min(args.max_samples // 2, (df["label"] == 1).sum()), random_state=42)
        neg = df[df["label"] == 0].sample(n=min(args.max_samples // 2, (df["label"] == 0).sum()), random_state=42)
        df = pd.concat([pos, neg]).sample(frac=1.0, random_state=42).reset_index(drop=True)

    logger.info(f"Evaluating {len(df):,} samples across {df['language'].nunique()} languages...")

    results = classifier.batch_predict(df["text"].tolist(), threshold=args.threshold, batch_size=args.batch_size)
    y_true = df["label"].values
    y_pred = [1 if r["is_profane"] else 0 for r in results]
    y_prob = [r["probability"] for r in results]

    print("\n" + "=" * 65)
    print("                 OVERALL EVALUATION RESULTS")
    print("=" * 65)
    try:
        roc_auc = roc_auc_score(y_true, y_prob)
        print(f"ROC-AUC:   {roc_auc:.4f}")
    except Exception as e:
        print(f"ROC-AUC:   N/A ({e})")

    print(classification_report(y_true, y_pred, target_names=["Clean", "Profane/Toxic"], digits=4))

    # Per-language breakdown
    print("=" * 65)
    print("                 PER-LANGUAGE BREAKDOWN")
    print("=" * 65)
    df["pred"] = y_pred
    for lang, group in df.groupby("language"):
        acc = (group["label"] == group["pred"]).mean()
        n = len(group)
        n_pos = (group["label"] == 1).sum()
        print(f"Language [{lang:10}]: Accuracy: {acc * 100:5.1f}% | Samples: {n:5d} (Profane: {n_pos:5d}, Clean: {n - n_pos:5d})")
    print("=" * 65)


if __name__ == "__main__":
    evaluate()
