#!/usr/bin/env python3
"""
Full-Scale Training Pipeline for Multilingual Profanity Classifier.

Fits the Logistic Regression classification head on top of the Zero-Shot NLI
transformer representations across the entire raw dataset (~370k samples).
"""

import os
import sys
import json
import logging
import argparse
from pathlib import Path

import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
from tqdm import tqdm

from classifier import MultilingualProfanityClassifier

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("TrainProfanityHead")

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"
CACHE_DIR = DATA_DIR / "cache"
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def parse_args():
    parser = argparse.ArgumentParser(description="Train Logistic Regression Head on Zero-Shot Classifier")
    parser.add_argument("--train-data", type=str, default=str(DATA_DIR / "train.parquet"), help="Path to train parquet/csv")
    parser.add_argument("--val-data", type=str, default=str(DATA_DIR / "val.parquet"), help="Path to val parquet/csv")
    parser.add_argument("--test-data", type=str, default=str(DATA_DIR / "test.parquet"), help="Path to test parquet/csv")
    parser.add_argument("--output-head", type=str, default=str(MODELS_DIR / "logistic_head.joblib"), help="Output model path")
    parser.add_argument("--batch-size", type=int, default=128, help="Batch size for transformer inference")
    parser.add_argument("--c-reg", type=float, default=1.0, help="L2 Regularization parameter C")
    parser.add_argument("--max-train-samples", type=int, default=None, help="Optional max train samples")
    parser.add_argument("--max-val-samples", type=int, default=None, help="Optional max val samples")
    parser.add_argument("--force-recompute", action="store_true", help="Force recomputing cached features")
    return parser.parse_args()


def load_dataset(path_str: str) -> pd.DataFrame:
    path = Path(path_str)
    if not path.exists():
        # Fallback to .csv if .parquet not found
        csv_path = path.with_suffix(".csv")
        if csv_path.exists():
            return pd.read_csv(csv_path)
        raise FileNotFoundError(f"Could not find dataset at {path} or {csv_path}")
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def extract_or_load_features(classifier, df: pd.DataFrame, split_name: str, batch_size: int, force: bool = False):
    feat_file = CACHE_DIR / f"X_{split_name}_{len(df)}.npy"
    label_file = CACHE_DIR / f"y_{split_name}_{len(df)}.npy"

    if not force and feat_file.exists() and label_file.exists():
        logger.info(f"Loading cached features for '{split_name}' from {feat_file.name}...")
        X = np.load(feat_file)
        y = np.load(label_file)
        return X, y

    logger.info(f"Extracting features for '{split_name}' ({len(df)} samples) with batch_size={batch_size}...")
    texts = df["text"].tolist()
    y = df["label"].values.astype(np.int64)

    # Process in chunks with tqdm
    all_chunks = []
    chunk_size = batch_size * 10
    total_chunks = (len(texts) + chunk_size - 1) // chunk_size

    with tqdm(total=len(texts), desc=f"FeatExtract [{split_name}]", unit="texts") as pbar:
        for i in range(0, len(texts), chunk_size):
            chunk_texts = texts[i : i + chunk_size]
            chunk_feats = classifier.predict_features_only(chunk_texts, batch_size=batch_size)
            all_chunks.append(chunk_feats)
            pbar.update(len(chunk_texts))

    X = np.vstack(all_chunks)
    np.save(feat_file, X)
    np.save(label_file, y)
    logger.info(f"Saved feature cache: {feat_file.name} ({X.nbytes / 1024 / 1024:.2f} MB)")
    return X, y


def train():
    args = parse_args()

    logger.info("==========================================================")
    logger.info("   Full-Scale Multilingual Profanity Model Training       ")
    logger.info("==========================================================")

    # 1. Load datasets
    train_df = load_dataset(args.train_data)
    val_df = load_dataset(args.val_data)
    logger.info(f"Loaded Train: {len(train_df):,} rows | Val: {len(val_df):,} rows")

    if args.max_train_samples and len(train_df) > args.max_train_samples:
        logger.info(f"Subsampling train set to {args.max_train_samples} samples...")
        train_df = train_df.sample(n=args.max_train_samples, random_state=42).reset_index(drop=True)

    if args.max_val_samples and len(val_df) > args.max_val_samples:
        logger.info(f"Subsampling val set to {args.max_val_samples} samples...")
        val_df = val_df.sample(n=args.max_val_samples, random_state=42).reset_index(drop=True)

    # 2. Initialize classifier
    classifier = MultilingualProfanityClassifier()

    # 3. Extract features for Train and Val
    X_train, y_train = extract_or_load_features(
        classifier, train_df, "train", args.batch_size, force=args.force_recompute
    )
    X_val, y_val = extract_or_load_features(
        classifier, val_df, "val", args.batch_size, force=args.force_recompute
    )

    logger.info(f"Training features shape: {X_train.shape} | Val features shape: {X_val.shape}")

    # 4. Train Logistic Regression Head
    logger.info(f"Training Logistic Regression Head (C={args.c_reg}, class_weight='balanced', solver='lbfgs')...")
    clf = LogisticRegression(
        C=args.c_reg,
        class_weight="balanced",
        max_iter=1000,
        random_state=42,
        solver="lbfgs",
        n_jobs=-1,
    )
    clf.fit(X_train, y_train)

    # 5. Evaluate on Validation Set
    val_preds = clf.predict(X_val)
    val_probs = clf.predict_proba(X_val)[:, 1]

    roc_auc = roc_auc_score(y_val, val_probs)
    report = classification_report(y_val, val_preds, target_names=["Clean", "Profane/Toxic"], output_dict=True)
    conf_matrix = confusion_matrix(y_val, val_preds)

    logger.info("----------------------------------------------------------")
    logger.info("                 VALIDATION METRICS                       ")
    logger.info("----------------------------------------------------------")
    logger.info(f"ROC-AUC:   {roc_auc:.4f}")
    logger.info(f"Accuracy:  {report['accuracy']:.4f}")
    logger.info(f"Precision: {report['Profane/Toxic']['precision']:.4f}")
    logger.info(f"Recall:    {report['Profane/Toxic']['recall']:.4f}")
    logger.info(f"F1-Score:  {report['Profane/Toxic']['f1-score']:.4f}")
    logger.info(f"Confusion Matrix:\n{conf_matrix}")
    logger.info("----------------------------------------------------------")

    # 6. Save model and metadata
    classifier.logistic_head = clf
    classifier.save_logistic_head(args.output_head)

    metrics_path = MODELS_DIR / "training_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump({
            "n_train_samples": len(X_train),
            "n_val_samples": len(X_val),
            "feature_dim": int(X_train.shape[1]),
            "roc_auc": float(roc_auc),
            "accuracy": float(report["accuracy"]),
            "classification_report": report,
            "confusion_matrix": conf_matrix.tolist(),
            "coefficients": clf.coef_[0].tolist(),
            "intercept": float(clf.intercept_[0]),
            "c_reg": args.c_reg,
        }, f, indent=2)

    logger.info(f"Trained head saved to: {args.output_head}")
    logger.info(f"Metrics saved to: {metrics_path}")


if __name__ == "__main__":
    train()
