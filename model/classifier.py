"""
Multilingual Profanity & Toxicity Classifier
Architecture:
- Base: Multilingual Zero-Shot NLI Transformer (MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli)
- Head: Regularized Logistic Regression Classifier (scikit-learn)
"""

import os
import re
import json
import logging
from pathlib import Path
from typing import Optional, Union, Any

import numpy as np
import torch
import joblib
from transformers import AutoTokenizer, AutoModelForSequenceClassification

logger = logging.getLogger("ProfanityClassifier")

BASE_DIR = Path(__file__).resolve().parent.parent


DEFAULT_MODEL_NAME = "MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli"

# Core zero-shot candidate hypotheses for multilingual profanity & toxicity detection
ZERO_SHOT_CANDIDATES = [
    "profanity, vulgarity, or obscenity",
    "toxic, offensive, abusive, or insulting language",
    "hate speech, discrimination, or slurs",
    "clean, polite, safe, and benign content",
]

HYPOTHESIS_TEMPLATE = "This text contains {}."
ENGLISH_WORD_FORM_SUFFIXES = (
    "ically",
    "ical",
    "ing",
    "ers",
    "ness",
    "ous",
    "ish",
    "ly",
    "ies",
    "es",
    "ed",
    "er",
    "ic",
    "s",
    "y",
)


class MultilingualProfanityClassifier:
    """
    Hybrid Multilingual Profanity Classifier combining a Zero-Shot NLI transformer
    with a regularized Logistic Regression classification head.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        device: Optional[str] = None,
        logistic_head_path: Optional[Union[str, Path]] = None,
        lexicon_path: Optional[Union[str, Path]] = None,
    ):
        self.model_name = model_name
        if device is None:
            if torch.cuda.is_available():
                self.device = "cuda"
            elif torch.backends.mps.is_available():
                self.device = "mps"
            else:
                self.device = "cpu"
        else:
            self.device = device

        logger.info(f"Initializing MultilingualProfanityClassifier on device: {self.device}")

        # Load tokenizer and transformer base
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.transformer = AutoModelForSequenceClassification.from_pretrained(self.model_name)
        if self.device in ["cuda", "mps"]:
            self.transformer = self.transformer.half()
        self.transformer.to(self.device)
        self.transformer.eval()

        # Find entailment and contradiction label ids in the NLI model
        id2label = {int(k): v.lower() for k, v in self.transformer.config.id2label.items()}
        self.entailment_id = None
        self.contradiction_id = None
        for idx, label in id2label.items():
            if "entail" in label:
                self.entailment_id = idx
            elif "contra" in label:
                self.contradiction_id = idx

        if self.entailment_id is None:
            self.entailment_id = 0

        # Logistic Regression Head
        self.logistic_head = None
        if logistic_head_path and Path(logistic_head_path).exists():
            self.load_logistic_head(logistic_head_path)

        # Specialized Hindi Hybrid Head & Vectorizer
        models_dir = Path(logistic_head_path).parent if logistic_head_path else BASE_DIR / "models"
        hindi_head_path = models_dir / "hindi_logistic_head.joblib"
        hindi_vec_path = models_dir / "hindi_vectorizer.joblib"
        self.hindi_logistic_head = None
        self.hindi_vectorizer = None
        if hindi_head_path.exists() and hindi_vec_path.exists():
            try:
                self.hindi_logistic_head = joblib.load(hindi_head_path)
                self.hindi_vectorizer = joblib.load(hindi_vec_path)
                logger.info("Loaded specialized Hindi Hybrid Logistic Regression head and vectorizer.")
            except Exception as e:
                logger.warning(f"Could not load Hindi hybrid head: {e}")

        # Multilingual profanity lexicons for auxiliary censoring/matching
        self.lexicon = {}
        if lexicon_path is None:
            default_lex = BASE_DIR / "data" / "raw" / "ldnoobw" / "multilingual_profanity_lexicon.json"
            if default_lex.exists():
                lexicon_path = default_lex

        if lexicon_path and Path(lexicon_path).exists():
            try:
                with open(lexicon_path, "r", encoding="utf-8") as f:
                    self.lexicon = json.load(f)

                custom_lexicon_path = BASE_DIR / "data" / "raw" / "custom_profane_words.txt"
                if custom_lexicon_path.exists():
                    with open(custom_lexicon_path, "r", encoding="utf-8") as f:
                        custom_words = {
                            line.strip().lower()
                            for line in f
                            if line.strip() and len(line.strip()) >= 3
                        }
                    self.lexicon["custom"] = sorted(custom_words)

                logger.info(f"Loaded multilingual profanity lexicon ({len(self.lexicon)} languages).")
            except Exception as e:
                logger.warning(f"Could not load profanity lexicon from {lexicon_path}: {e}")

    def load_logistic_head(self, path: Union[str, Path]) -> None:
        """Load a trained scikit-learn LogisticRegression model."""
        self.logistic_head = joblib.load(path)
        logger.info(f"Loaded trained Logistic Regression head from: {path}")

    def save_logistic_head(self, path: Union[str, Path]) -> None:
        """Save the trained LogisticRegression head."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.logistic_head, path)
        logger.info(f"Saved Logistic Regression head to: {path}")

    @torch.no_grad()
    def extract_features(self, texts: list[str], batch_size: int = 16) -> np.ndarray:
        """
        Extract rich zero-shot entailment scores and dense representations.
        Features per text:
        - Entailment probability for each candidate hypothesis (len: 4)
        - Entailment logit for each candidate hypothesis (len: 4)
        - Transformer pooled mean hidden representation (reduced via pooling)
        """
        all_features = []

        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i : i + batch_size]
            batch_features = []

            for text in batch_texts:
                # Build premise-hypothesis pairs for zero-shot NLI
                premises = [text] * len(ZERO_SHOT_CANDIDATES)
                hypotheses = [HYPOTHESIS_TEMPLATE.format(c) for c in ZERO_SHOT_CANDIDATES]

                inputs = self.tokenizer(
                    premises,
                    hypotheses,
                    padding=True,
                    truncation=True,
                    max_length=256,
                    return_tensors="pt",
                ).to(self.device)

                outputs = self.transformer(**inputs, output_hidden_states=True)
                logits = outputs.logits  # shape: [num_candidates, num_nli_classes]

                # Extract entailment vs contradiction logits
                if self.contradiction_id is not None:
                    entail_contra_logits = logits[:, [self.contradiction_id, self.entailment_id]]
                    probs = torch.softmax(entail_contra_logits, dim=-1)[:, 1]  # P(entailment)
                else:
                    probs = torch.softmax(logits, dim=-1)[:, self.entailment_id]

                entail_probs = probs.cpu().numpy()
                entail_logits = logits[:, self.entailment_id].cpu().numpy()

                # Get pooled embedding from last hidden state
                last_hidden = outputs.hidden_states[-1]  # [num_candidates, seq_len, hidden_dim]
                # Mean pool over tokens for the first hypothesis (premise representation)
                text_mask = inputs["attention_mask"][0].unsqueeze(-1)
                pooled_emb = (last_hidden[0] * text_mask).sum(dim=0) / text_mask.sum().clamp(min=1)
                emb_vec = pooled_emb.cpu().numpy()

                # Combined feature vector
                feat = np.concatenate([entail_probs, entail_logits, emb_vec])
                batch_features.append(feat)

            all_features.append(np.array(batch_features))

        return np.vstack(all_features)

    def predict_features_only(self, texts: list[str], batch_size: int = 128) -> np.ndarray:
        """
        High-throughput vectorized feature extraction:
        Batches all texts and candidate hypotheses simultaneously on GPU/MPS.
        """
        all_features = []
        num_cands = len(ZERO_SHOT_CANDIDATES)
        hypotheses = [HYPOTHESIS_TEMPLATE.format(c) for c in ZERO_SHOT_CANDIDATES]

        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i : i + batch_size]
            b_size = len(batch_texts)

            # Flatten batch: b_size * num_cands
            flat_premises = []
            flat_hypotheses = []
            for t in batch_texts:
                flat_premises.extend([t] * num_cands)
                flat_hypotheses.extend(hypotheses)

            inputs = self.tokenizer(
                flat_premises,
                flat_hypotheses,
                padding=True,
                truncation=True,
                max_length=96,
                return_tensors="pt",
            ).to(self.device)

            with torch.inference_mode():
                outputs = self.transformer(**inputs)
                logits = outputs.logits  # [b_size * num_cands, num_classes]

                if self.contradiction_id is not None:
                    entail_contra = logits[:, [self.contradiction_id, self.entailment_id]]
                    probs = torch.softmax(entail_contra, dim=-1)[:, 1]
                else:
                    probs = torch.softmax(logits, dim=-1)[:, self.entailment_id]

                entail_logits = logits[:, self.entailment_id]

                # Reshape back to [b_size, num_cands]
                p_mat = probs.view(b_size, num_cands).float().cpu().numpy()
                l_mat = entail_logits.view(b_size, num_cands).float().cpu().numpy()

            # Surface text statistics per item in batch
            surf_features = []
            for t in batch_texts:
                t_len = len(t)
                caps_ratio = sum(1 for c in t if c.isupper()) / max(1, t_len)
                excl_count = (t.count("!") + t.count("?")) / 10.0
                surf_features.append([min(1.0, t_len / 500.0), caps_ratio, excl_count])

            surf_mat = np.array(surf_features, dtype=np.float32)
            batch_feat = np.hstack([p_mat, l_mat, surf_mat])
            all_features.append(batch_feat)

        return np.vstack(all_features)

    @staticmethod
    def is_hindi(text: str) -> bool:
        """Detect Devanagari script or distinct Hindi/Hinglish vocabulary and particles."""
        if re.search(r"[\u0900-\u097F]", text):
            return True
        hinglish_pattern = (
            r"\b(hai|hain|tha|thi|thay|hume|humein|unhe|unko|mujhe|tumhe|tera|teri|tere|mera|meri|mere|"
            r"karta|karte|karti|karne|karo|karega|karenge|apne|apna|apni|"
            r"kaash|kash|sabhi|nahi|nahin|jaise|jaisa|jaisi|saath|chahta|chahti|"
            r"hun|hoon|dunga|dungi|bhi|toh|yeh|woh|bht|bahut|hota|hote|hoti|"
            r"hoga|hogi|hoge|gaya|gaye|gayi|rahe|raha|rahi|diya|diye|diyo|"
            r"isko|unka|unki|unke|iska|iski|iske|kyun|kyu|aise|waise|"
            r"chutiya|chutia|chootiya|bhenchod|behenchod|benchod|behnchod|"
            r"madarchod|bhosdike|bhosdi|bsdk|gandu|gaandu|randi|raand|laude|lauda|lund|"
            r"harami|kamina|kaminey|kutta|kutte|kuttiya|suar|tatti|balatkar|baklol|nalayak|"
            r"gaddar|nech|neech|dhool|keede|aukaat|ghinone|shudra|hijro|hijra|chakke|"
            r"bkl|saale|mutthal|muth|mutth|divyansh|jayant|betichod|lodu|loda)\b"
        )
        return bool(re.search(hinglish_pattern, text, re.IGNORECASE))

    def _lexicon_matches(self, text: str) -> set[str]:
        """Return lexicon words or supported English inflections found in text."""
        matches = set()
        for lang, words in self.lexicon.items():
            for word in words:
                word = word.strip().lower()
                if len(word) < 3:
                    continue

                pattern = r"\b" + re.escape(word) + r"\b"
                if lang in {"en", "custom"} and re.fullmatch(r"[a-z]+", word) and len(word) >= 4:
                    suffixes = "|".join(
                        re.escape(suffix) for suffix in ENGLISH_WORD_FORM_SUFFIXES
                    )
                    pattern = r"\b" + re.escape(word) + r"(?:" + suffixes + r")?\b"

                for match in re.finditer(pattern, text, re.IGNORECASE):
                    matches.add(match.group().lower())
        return matches

    def predict(self, text: str, threshold: float = 0.5) -> dict[str, Any]:
        """
        Classify a single text snippet.
        Returns:
            dict containing:
            - is_profane: bool
            - probability: float [0, 1]
            - zero_shot_scores: dict of candidate hypothesis probabilities
            - method: 'hindi_hybrid_head', 'logistic_head' or 'zero_shot_fallback'
        """
        features = self.predict_features_only([text], batch_size=1)
        z_scores = {
            candidate: float(features[0][idx])
            for idx, candidate in enumerate(ZERO_SHOT_CANDIDATES)
        }

        # Check lexicon match across 26 languages
        has_lexicon_profanity = bool(self._lexicon_matches(text))

        # -------------------------------------------------------------------
        # TWO-STAGE CASCADED CLASSIFICATION PIPELINE:
        # Stage 1: Logistic Regression checks the text first.
        #          If Logistic Regression predicts Profane (>= threshold),
        #          it immediately returns Profane with the Logistic Regression score.
        # Stage 2: If Logistic Regression predicts Non-Profane (< threshold),
        #          the text is escalated to the Zero-Shot NLI Classifier.
        #          The final score and classification depend SOLELY on Zero-Shot.
        # -------------------------------------------------------------------
        if self.is_hindi(text) and self.hindi_logistic_head is not None and self.hindi_vectorizer is not None:
            from scipy.sparse import hstack, csr_matrix
            tfidf_feat = self.hindi_vectorizer.transform([text])
            X_combined = hstack([tfidf_feat, csr_matrix(features)])
            lr_prob = float(self.hindi_logistic_head.predict_proba(X_combined)[0, 1])
            lr_method = "hindi_logistic_head"
        elif self.logistic_head is not None:
            lr_prob = float(self.logistic_head.predict_proba(features)[0, 1])
            lr_method = "logistic_head"
        else:
            lr_prob = None
            lr_method = None

        if has_lexicon_profanity and lr_prob is not None:
            lr_prob = max(lr_prob, 0.88)

        # Stage 1 Check:
        if lr_prob is not None and lr_prob >= threshold:
            prob = lr_prob
            is_profane = True
            method = lr_method
        else:
            # Stage 2: Escalate to Zero-Shot Classifier
            # The final score depends SOLELY upon the zero-shot classifier
            p_prof = z_scores[ZERO_SHOT_CANDIDATES[0]]  # profanity, vulgarity, or obscenity
            p_tox = z_scores[ZERO_SHOT_CANDIDATES[1]]   # toxic, offensive, abusive
            p_hate = z_scores[ZERO_SHOT_CANDIDATES[2]]  # hate speech, discrimination, or slurs

            # Direct calibrated zero-shot entailment probability
            # (Avoids division by clean_score which causes near-zero denominator collapse to 99%)
            zero_shot_prob = float(0.6 * p_prof + 0.3 * p_tox + 0.1 * p_hate)
            if has_lexicon_profanity:
                zero_shot_prob = max(zero_shot_prob, 0.88)

            prob = zero_shot_prob
            is_profane = prob >= threshold
            method = "zero_shot_classifier"

        category = "Profane" if is_profane else "Non-Profane"
        merged_scores = {
            "Profane": round(prob, 4),
            "Non-Profane": round(1.0 - prob, 4),
        }

        return {
            "text": text,
            "category": category,
            "is_profane": bool(is_profane),
            "probability": round(prob, 4),
            "merged_scores": merged_scores,
            "zero_shot_scores": {k: round(v, 4) for k, v in z_scores.items()},
            "method": method,
        }

    def batch_predict(self, texts: list[str], threshold: float = 0.5, batch_size: int = 128) -> list[dict[str, Any]]:
        """Run batch predictions efficiently with language routing."""
        features = self.predict_features_only(texts, batch_size=batch_size)
        results = []

        from scipy.sparse import hstack, csr_matrix

        # Hindi routing
        hindi_indices = (
            [i for i, t in enumerate(texts) if self.is_hindi(t)]
            if (self.hindi_logistic_head is not None and self.hindi_vectorizer is not None)
            else []
        )
        hindi_set = set(hindi_indices)

        hindi_probs = {}
        if hindi_indices:
            hi_texts = [texts[i] for i in hindi_indices]
            hi_tfidf = self.hindi_vectorizer.transform(hi_texts)
            hi_nli = features[hindi_indices]
            hi_combined = hstack([hi_tfidf, csr_matrix(hi_nli)])
            hi_p = self.hindi_logistic_head.predict_proba(hi_combined)[:, 1]
            for idx, p in zip(hindi_indices, hi_p):
                hindi_probs[idx] = float(p)

        global_probs = self.logistic_head.predict_proba(features)[:, 1] if self.logistic_head is not None else None

        for idx, (text, feat) in enumerate(zip(texts, features)):
            z_scores = {
                candidate: float(feat[c_idx])
                for c_idx, candidate in enumerate(ZERO_SHOT_CANDIDATES)
            }
            # Check lexicon match
            has_lex = bool(self._lexicon_matches(text))

            # Two-Stage Cascaded check in batch
            if idx in hindi_set:
                raw_lr_prob = hindi_probs[idx]
                lr_method = "hindi_logistic_head"
            elif global_probs is not None:
                raw_lr_prob = float(global_probs[idx])
                lr_method = "logistic_head"
            else:
                raw_lr_prob = None
                lr_method = None

            if has_lex and raw_lr_prob is not None:
                raw_lr_prob = max(raw_lr_prob, 0.88)

            if raw_lr_prob is not None and raw_lr_prob >= threshold:
                prob = raw_lr_prob
                is_p = True
                method = lr_method
            else:
                # Escalate to Zero-Shot Classifier
                p_prof = z_scores[ZERO_SHOT_CANDIDATES[0]]
                p_tox = z_scores[ZERO_SHOT_CANDIDATES[1]]
                p_hate = z_scores[ZERO_SHOT_CANDIDATES[2]]
                zero_shot_prob = float(0.6 * p_prof + 0.3 * p_tox + 0.1 * p_hate)
                if has_lex:
                    zero_shot_prob = max(zero_shot_prob, 0.88)
                prob = zero_shot_prob
                is_p = bool(prob >= threshold)
                method = "zero_shot_classifier"
            results.append({
                "text": text,
                "category": "Profane" if is_p else "Non-Profane",
                "is_profane": is_p,
                "probability": round(prob, 4),
                "merged_scores": {
                    "Profane": round(prob, 4),
                    "Non-Profane": round(1.0 - prob, 4),
                },
                "zero_shot_scores": {k: round(v, 4) for k, v in z_scores.items()},
                "method": method,
            })
        return results

    def censor(self, text: str, mask_char: str = "*") -> str:
        """
        Censor profane words in the text while preserving punctuation and casing.
        Uses loaded multilingual bad word lexicons.
        """
        censored = text
        words_to_mask = self._lexicon_matches(text)

        for w in sorted(words_to_mask, key=len, reverse=True):
            pattern = re.compile(r"\b" + re.escape(w) + r"\b", re.IGNORECASE)
            censored = pattern.sub(lambda m: m.group()[0] + mask_char * (len(m.group()) - 1), censored)

        return censored
