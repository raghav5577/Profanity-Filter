# Multilingual Profanity Filter

A production-ready multilingual profanity and toxicity filtering system combining a **Multilingual Zero-Shot NLI Transformer** (`MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli`) with a regularized **Logistic Regression Classification Head**.

---

## Architecture Overview

```
                      ┌───────────────────────────────────────┐
                      │ Input Text (Multilingual 100+ Langs)  │
                      └──────────────────┬────────────────────┘
                                         │
                                         ▼
                      ┌───────────────────────────────────────┐
                      │ Multilingual Zero-Shot NLI Base Model │
                      │ (MiniLMv2-L6-mnli-xnli / Cross-Encoder│
                      └──────────────────┬────────────────────┘
                                         │
                 ┌───────────────────────┴───────────────────────┐
                 │                                               │
                 ▼                                               ▼
   ┌───────────────────────────┐                   ┌───────────────────────────┐
   │ Zero-Shot Entailment Prob │                   │ Dense Representation &    │
   │ & Logits across 4 Nuanced │                   │ Surface Feature Vectors   │
   │ Abusive/Clean Hypotheses  │                   └─────────────┬─────────────┘
   └─────────────┬─────────────┘                                 │
                 └───────────────────────┬───────────────────────┘
                                         │
                                         ▼
                      ┌───────────────────────────────────────┐
                      │ Calibrated Logistic Regression Head   │
                      │ (scikit-learn with L2 & class balance)│
                      └──────────────────┬────────────────────┘
                                         │
                                         ▼
                      ┌───────────────────────────────────────┐
                      │ Output: is_profane, probability,      │
                      │ zero_shot_scores, & censored text     │
                      └───────────────────────────────────────┘
```

### Why this hybrid architecture?
1. **Multilingual Zero-Shot Generalization**: Leverages cross-lingual representations across 100+ languages without needing labeled data in every single dialect.
2. **Precision & Calibration via Logistic Regression Head**: Zero-shot models often have uncalibrated cross-lingual threshold shifts. A regularized Logistic Regression head trained on multilingual datasets provides exact probability calibration, minimal false positives, and ultra-fast inference.
3. **Graceful Fallback**: If the logistic head is not loaded or during cold-start, the model automatically falls back to raw zero-shot inference.

---

## Datasets

The repository includes pre-downloaded, processed, and balanced datasets covering **375,000+ raw examples** from premier research corpora:

1. **Google Jigsaw Toxic Comment Classification Challenge** (`data/raw/google_jigsaw/`):
   - 159,100 examples with annotations for profanity, obscenity, insults, and toxicity.
2. **Google Jigsaw Finnish Toxicity Dataset** (`data/raw/jigsaw_multilingual_fi/`):
   - 159,571 examples in Finnish translated and validated from Jigsaw.
3. **Multilingual HateCheck (M-HateCheck)** (`data/raw/m_hatecheck/`):
   - 40,499 examples across 11 languages: English (`en`), German (`de`), Spanish (`es`), French (`fr`), Italian (`it`), Portuguese (`pt`), Hindi (`hi`), Arabic (`ar`), Mandarin Chinese (`zh`), Dutch (`nl`), Polish (`pl`).
4. **TweetEval Offensive Language Dataset** (`data/raw/tweeteval_offensive/`):
   - 11,916 examples from SemEval / CardiffNLP.
5. **HASOC Indo-European Dataset** (`data/raw/hasoc_hindi/`):
   - 4,914 examples of hate speech and offensive content in Hindi / Devanagari.
6. **LDNOOBW (List of Dirty, Naughty, Obscene, and Otherwise Bad Words)** (`data/raw/ldnoobw/`):
   - 26 languages of curated profanity and obscenity lexicons.
7. **Curated Rental & Review Benchmarks**:
   - Realistic user reviews, host interactions, and challenging false-positive traps across 12 languages.

### Processed Full-Scale Corpus (370,847 deduplicated samples)
- **Full Corpus**: 370,847 samples (`multilingual_profanity_corpus.parquet` / `.csv`)
- **Train split (80%)**: 296,677 samples (`train.parquet` / `train.csv`)
- **Validation split (10%)**: 37,085 samples (`val.parquet` / `val.csv`)
- **Test split (10%)**: 37,085 samples (`test.parquet` / `test.csv`)

Class balance across the full corpus:
- Clean: 311,579 (84.0%)
- Profane / Toxic / Abusive: 59,268 (16.0%)
The training script automatically applies `class_weight='balanced'` to prevent bias toward the majority class.

---

## Interactive Web Application

A full-stack web application is included to test, benchmark, and demonstrate the model in real time.

### Starting the Web App

```bash
cd profanity_filter
.venv/bin/uvicorn app:app --host 127.0.0.1 --port 8000 --reload
```

Open your browser to: **[http://127.0.0.1:8000](http://127.0.0.1:8000)**

### Web Features:
- **Interactive Playground**: Real-time toxicity scoring, confidence gauge, and automatic masking/censoring.
- **Multilingual 1-Click Presets**: Test samples in 11 languages (English, Spanish, French, German, Italian, Portuguese, Hindi, Arabic, Chinese, Japanese, Russian) with clean reviews, abusive comments, and innocent homonym edge cases.
- **Sensitivity Threshold Slider**: Adjust decision threshold dynamically from 10% to 90%.
- **Zero-Shot Multi-Aspect Breakdown**: Visual progress bars across Profanity, Toxicity, Hate Speech, and Clean content.
- **Batch Evaluation & CSV Export**: Paste multi-line texts or reviews and export flagged results.
- **Model Analytics Dashboard**: View live test ROC-AUC (0.8503), training corpus stats (370k samples), and per-language accuracy breakdown.

### REST API Documentation

- `POST /api/analyze`: Analyze a single text snippet (`{"text": "...", "threshold": 0.5}`)
- `POST /api/batch`: Analyze up to 100 texts in a vectorized batch pass
- `GET /api/samples`: Retrieve multilingual preset test sentences
- `GET /api/metrics`: Retrieve training and test set metrics
- `GET /api/health`: Model status, device acceleration (`mps`/`cuda`), and loaded components
- Swagger UI Documentation: **[http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)**

---

## Training on Full Data

To train the Logistic Regression head on top of the Zero-Shot classifier across all 296,677 samples:

```bash
cd profanity_filter
.venv/bin/python model/train.py --batch-size 128
```

### Training Options
- `--batch-size <N>`: Transformer inference batch size (default: 128, optimized for Apple Silicon MPS and CUDA)
- `--c-reg <float>`: L2 regularization parameter (default: 1.0)
- `--force-recompute`: Ignore cached `.npy` feature files and re-extract from scratch
- `--max-train-samples <N>`: Optional limit if debugging on a subset

Trained weights and evaluation metrics are saved to `models/logistic_head.joblib` and `models/training_metrics.json`. Feature vectors are cached to `data/processed/cache/` for instant reloading.

---

## Inference & Usage

### 1. Command Line Inference
```bash
.venv/bin/python model/infer.py --text "Cet appartement était dégueulasse, c'est de la merde" --censor
```

Output:
```
============================================================
Input:         Cet appartement était dégueulasse, c'est de la merde
Is Profane:    🚨 YES
Confidence:    98.74%
Method:        logistic_head
Zero-Shot Breakdown:
  - profanity, vulgarity, or obscenity: 96.8%
  - toxic, offensive, abusive, or insulting language: 91.2%
  - hate speech, discrimination, or slurs: 24.1%
  - clean, polite, safe, and benign content: 1.3%
Censored:      Cet appartement était dégueulasse, c'est de la m****
============================================================
```

### 2. Interactive Testing Mode
```bash
.venv/bin/python model/infer.py --interactive
```

### 3. Full Test Set Evaluation
```bash
.venv/bin/python model/evaluate.py --max-samples 500
```

### 4. Programmatic Python API
```python
from profanity_filter.service import ProfanityFilterService

service = ProfanityFilterService.get_instance()

# Boolean check
if service.is_profane("You are an asshole!"):
    print("Blocked!")

# Full analysis
analysis = service.analyze("This place was fantastic and very clean.")
print(analysis["is_profane"])  # False
print(analysis["probability"])  # 0.02
```
