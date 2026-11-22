"""
ProfanityFilterService: Production-grade service ready to plug into
FastAPI routers, Celery/RabbitMQ workers, or standalone scripts.
"""

from pathlib import Path
from typing import Optional, Union, Any

from model.classifier import MultilingualProfanityClassifier

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_HEAD_PATH = BASE_DIR / "models" / "logistic_head.joblib"
DEFAULT_LEXICON_PATH = BASE_DIR / "data" / "raw" / "ldnoobw" / "multilingual_profanity_lexicon.json"


class ProfanityFilterService:
    """Singleton-style or instantiable service for checking and masking profanity."""

    _instance: Optional["ProfanityFilterService"] = None

    def __init__(
        self,
        logistic_head_path: Optional[Union[str, Path]] = DEFAULT_HEAD_PATH,
        lexicon_path: Optional[Union[str, Path]] = DEFAULT_LEXICON_PATH,
        threshold: float = 0.5,
    ):
        self.threshold = threshold
        head = str(logistic_head_path) if logistic_head_path and Path(logistic_head_path).exists() else None
        lexicon = str(lexicon_path) if lexicon_path and Path(lexicon_path).exists() else None
        self.classifier = MultilingualProfanityClassifier(
            logistic_head_path=head,
            lexicon_path=lexicon,
        )

    @classmethod
    def get_instance(cls) -> "ProfanityFilterService":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def is_profane(self, text: str) -> bool:
        """Quick boolean check if text contains profanity or abusive language."""
        if not text or not text.strip():
            return False
        return self.classifier.predict(text, threshold=self.threshold)["is_profane"]

    def analyze(self, text: str) -> dict[str, Any]:
        """Full analysis with score, breakdown, and suggested masked version."""
        if not text or not text.strip():
            return {
                "text": text,
                "is_profane": False,
                "probability": 0.0,
                "censored": text,
                "zero_shot_scores": {},
            }
        result = self.classifier.predict(text, threshold=self.threshold)
        result["censored"] = self.classifier.censor(text) if result["is_profane"] else text
        return result

    def censor(self, text: str, mask_char: str = "*") -> str:
        """Censor bad words in text."""
        return self.classifier.censor(text, mask_char=mask_char)
