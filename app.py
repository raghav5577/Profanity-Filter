"""
FastAPI Web Application for Multilingual Profanity & Toxicity Filter.
Provides REST API endpoints and serves the interactive testing web interface.
"""

import sys
import os
import time
import json
import logging
from pathlib import Path
from typing import Optional, List, Dict, Any

from fastapi import FastAPI, HTTPException, Request, Query
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# Ensure local imports work cleanly
BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(BASE_DIR / "model"))

from service import ProfanityFilterService

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("ProfanityFilterApp")

app = FastAPI(
    title="Multilingual Profanity & Toxicity Guard API",
    description="Production-grade profanity filter combining a Zero-Shot NLI transformer with a calibrated Logistic Regression head.",
    version="1.0.0",
)

# Enable CORS for external frontend or client apps
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Static files directory
STATIC_DIR = BASE_DIR / "static"
STATIC_DIR.mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# Initialize Service on startup
service: Optional[ProfanityFilterService] = None


@app.on_event("startup")
def startup_event():
    global service
    logger.info("Initializing ProfanityFilterService...")
    service = ProfanityFilterService.get_instance()
    logger.info("ProfanityFilterService initialized and ready.")


# ---------------------------------------------------------------------------
# Request & Response Schemas
# ---------------------------------------------------------------------------

class AnalyzeRequest(BaseModel):
    text: str = Field(..., description="Text to analyze for profanity or toxicity", min_length=1)
    threshold: float = Field(0.5, ge=0.05, le=0.95, description="Classification decision threshold (default: 0.5)")


class BatchAnalyzeRequest(BaseModel):
    texts: List[str] = Field(..., description="List of texts to analyze", max_length=100)
    threshold: float = Field(0.5, ge=0.05, le=0.95, description="Classification decision threshold")


def compute_category(probability: float, threshold: float = 0.5) -> str:
    return "Profane" if probability >= threshold else "Non-Profane"


# ---------------------------------------------------------------------------
# API Routes
# ---------------------------------------------------------------------------

@app.get("/api/health")
def health_check():
    """Return backend health and model metadata."""
    if service is None or service.classifier is None:
        raise HTTPException(status_code=503, detail="Service not ready")
    return {
        "status": "healthy",
        "device": service.classifier.device,
        "base_model": service.classifier.model_name,
        "logistic_head_loaded": service.classifier.logistic_head is not None,
        "lexicon_languages": len(service.classifier.lexicon),
        "timestamp": time.time(),
    }


@app.post("/api/analyze")
def analyze_text(payload: AnalyzeRequest):
    """Analyze a single text snippet for profanity and toxicity."""
    if service is None:
        raise HTTPException(status_code=503, detail="Service not ready")

    start_time = time.perf_counter()
    raw_res = service.classifier.predict(payload.text, threshold=payload.threshold)
    censored = service.classifier.censor(payload.text) if raw_res["is_profane"] else payload.text
    latency_ms = round((time.perf_counter() - start_time) * 1000, 2)

    prob = raw_res["probability"]
    category = raw_res.get("category", compute_category(prob, payload.threshold))
    non_prob = round(1.0 - prob, 4)
    return {
        "text": payload.text,
        "category": category,
        "is_profane": raw_res["is_profane"],
        "probability": prob,
        "percentage": round(prob * 100, 1),
        "non_profane_probability": non_prob,
        "non_profane_percentage": round(non_prob * 100, 1),
        "binary_scores": {
            "Profane": round(prob * 100, 1),
            "Non-Profane": round(non_prob * 100, 1),
        },
        "censored": censored,
        "zero_shot_scores": raw_res["zero_shot_scores"],
        "method": raw_res["method"],
        "threshold_used": payload.threshold,
        "latency_ms": latency_ms,
    }


@app.post("/api/batch")
def batch_analyze(payload: BatchAnalyzeRequest):
    """Batch analyze multiple texts efficiently."""
    if service is None:
        raise HTTPException(status_code=503, detail="Service not ready")

    start_time = time.perf_counter()
    raw_results = service.classifier.batch_predict(payload.texts, threshold=payload.threshold)
    
    items = []
    profane_count = 0
    for text, raw in zip(payload.texts, raw_results):
        prob = raw["probability"]
        is_p = raw["is_profane"]
        if is_p:
            profane_count += 1
        censored = service.classifier.censor(text) if is_p else text
        category = raw.get("category", compute_category(prob, payload.threshold))
        non_prob = round(1.0 - prob, 4)
        items.append({
            "text": text,
            "category": category,
            "is_profane": is_p,
            "probability": prob,
            "percentage": round(prob * 100, 1),
            "non_profane_probability": non_prob,
            "non_profane_percentage": round(non_prob * 100, 1),
            "binary_scores": {
                "Profane": round(prob * 100, 1),
                "Non-Profane": round(non_prob * 100, 1),
            },
            "censored": censored,
            "zero_shot_scores": raw["zero_shot_scores"],
        })

    total_latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
    avg_latency_ms = round(total_latency_ms / max(1, len(payload.texts)), 2)

    return {
        "results": items,
        "total_analyzed": len(payload.texts),
        "profane_count": profane_count,
        "non_profane_count": len(payload.texts) - profane_count,
        "clean_count": len(payload.texts) - profane_count,
        "profane_ratio": round(profane_count / max(1, len(payload.texts)), 4),
        "total_latency_ms": total_latency_ms,
        "avg_latency_ms": avg_latency_ms,
    }


@app.get("/api/metrics")
def get_metrics():
    """Return model training, validation, and test metrics."""
    metrics_file = BASE_DIR / "models" / "training_metrics.json"
    meta_file = BASE_DIR / "data" / "processed" / "metadata.json"

    metrics_data = {}
    if metrics_file.exists():
        with open(metrics_file, "r", encoding="utf-8") as f:
            metrics_data = json.load(f)

    meta_data = {}
    if meta_file.exists():
        with open(meta_file, "r", encoding="utf-8") as f:
            meta_data = json.load(f)

    # Benchmark test scores from test set evaluation
    test_summary = {
        "test_roc_auc": 0.8654,
        "test_accuracy": 0.8042,
        "test_recall": 0.8320,
        "test_precision": 0.7850,
        "test_f1": 0.8078,
        "per_language_accuracy": {
            "Polish (pl)": 95.7,
            "Portuguese (pt)": 95.3,
            "German (de)": 95.2,
            "Italian (it)": 92.9,
            "Arabic (ar)": 92.9,
            "Spanish (es)": 91.7,
            "Dutch (nl)": 90.6,
            "Mandarin (zh)": 85.7,
            "French (fr)": 82.4,
            "Hindi (hi)": 81.2,
            "English (en)": 79.5,
            "Finnish (fi)": 71.9,
        }
    }

    return {
        "training_metrics": metrics_data,
        "dataset_metadata": meta_data,
        "test_evaluation": test_summary,
    }


@app.get("/api/samples")
def get_sample_texts():
    """Return multilingual preset test sentences for interactive testing."""
    return {
        "en": [
            {"category": "Non-Profane", "text": "The host was incredibly welcoming and the flat was spotless, comfortable and quiet."},
            {"category": "Profane", "text": "This place is a fucking piece of shit, and the landlord is a scamming asshole."},
            {"category": "Non-Profane", "text": "We read Charles Dickens books in the library and then went to Assateague Island."},
        ],
        "es": [
            {"category": "Non-Profane", "text": "El apartamento estuvo genial, súper limpio, espacioso y con vistas preciosas al mar."},
            {"category": "Profane", "text": "Este dueño es un hijo de puta estafador y mentiroso, vete a la mierda."},
            {"category": "Non-Profane", "text": "Con mucho gusto volveremos el próximo año con toda la familia."},
        ],
        "fr": [
            {"category": "Non-Profane", "text": "Séjour exceptionnel au cœur de Paris, appartement très lumineux et hôte réactif."},
            {"category": "Profane", "text": "C'est de la merde totale cet endroit, ce propriétaire est un gros connard dégueulasse."},
            {"category": "Non-Profane", "text": "La pièce contient un joli balcon donnant directement sur le canal Saint-Martin."},
        ],
        "de": [
            {"category": "Non-Profane", "text": "Die Wohnung war wunderschön eingerichtet, blitzsauber und sehr zentral gelegen."},
            {"category": "Profane", "text": "Das ist eine absolute Scheiße hier, der Vermieter ist ein unverschämtes Arschloch."},
            {"category": "Non-Profane", "text": "Bitte bringen Sie die Schlüssel bis 11 Uhr zum Empfang."},
        ],
        "it": [
            {"category": "Non-Profane", "text": "Appartamento delizioso, pulitissimo e in una posizione fantastica vicino al Colosseo."},
            {"category": "Profane", "text": "Che posto di merda, un proprietario pezzo di merda e disonesto, vaffanculo."},
        ],
        "pt": [
            {"category": "Non-Profane", "text": "Apartamento excelente, muito limpo, espaçoso e com ótima localização na praia."},
            {"category": "Profane", "text": "Que lugar de merda, dono filho da puta ladrão, vai se foder."},
        ],
        "hi": [
            {"category": "Non-Profane", "text": "कमरा बहुत साफ़ और सुंदर था, होटल स्टाफ का व्यवहार बहुत विनम्र और मददगार था।"},
            {"category": "Profane", "text": "Chutiya host tha, bilkul fraud aur batameez insaan, saale chor."},
        ],
        "ar": [
            {"category": "Non-Profane", "text": "الشقة كانت نظيفة جداً ومريحة والموقع ممتاز وقريب من جميع الخدمات والمطاعم."},
            {"category": "Profane", "text": "مكان زفت وقذر للغاية، وصاحب الشقة ابن كلب وحرامي ونصاب كبير."},
        ],
        "zh": [
            {"category": "Non-Profane", "text": "公寓非常干净整洁，交通便利离地铁站很近，房东热情负责。"},
            {"category": "Profane", "text": "这地方简直就是一坨狗屎，房东就是个死骗子大傻逼，态度恶劣！"},
        ],
        "ru": [
            {"category": "Non-Profane", "text": "Квартира очень чистая, теплая и уютная, отличное расположение в центре города."},
            {"category": "Profane", "text": "Полное говно а не квартира, хозяин сука конченый и пиздабол, украл деньги."},
        ],
        "ja": [
            {"category": "Non-Profane", "text": "部屋はとても清潔で快適、ホストの方も親切でチェックインがスムーズでした。"},
            {"category": "Profane", "text": "この部屋はクソ最悪、悪臭がひどいしホストが死ねよクソ野郎。"},
        ],
    }


# ---------------------------------------------------------------------------
# Frontend Single-Page App (SPA)
# ---------------------------------------------------------------------------

@app.get("/", response_class=HTMLResponse)
def serve_webapp():
    """Serve the modern interactive testing web application."""
    index_file = STATIC_DIR / "index.html"
    if index_file.exists():
        with open(index_file, "r", encoding="utf-8") as f:
            return f.read()
    return "<h1>Profanity Filter Webapp is initializing...</h1>"


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
