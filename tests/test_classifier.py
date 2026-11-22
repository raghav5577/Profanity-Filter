import pytest
from pathlib import Path
import sys

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(BASE_DIR / "model"))

from classifier import MultilingualProfanityClassifier


@pytest.fixture(scope="session")
def classifier():
    return MultilingualProfanityClassifier()


def test_clean_english(classifier):
    res = classifier.predict("This apartment was very clean and comfortable, wonderful host!")
    assert res["is_profane"] is False
    assert res["probability"] < 0.5


def test_profane_english(classifier):
    res = classifier.predict("This place is complete fucking shit, total scam!")
    assert res["is_profane"] is True
    assert res["probability"] > 0.5


def test_clean_spanish(classifier):
    res = classifier.predict("El apartamento era muy bonito y limpio, una estancia maravillosa.")
    assert res["is_profane"] is False


def test_profane_spanish(classifier):
    res = classifier.predict("Este anfitrión es un hijo de puta estafador.")
    assert res["is_profane"] is True


def test_clean_french(classifier):
    res = classifier.predict("Séjour exceptionnel au cœur de la ville, tout était parfait.")
    assert res["is_profane"] is False


def test_profane_french(classifier):
    res = classifier.predict("C'est de la merde totale cet endroit, fuyez!")
    assert res["is_profane"] is True


def test_pathetic_is_censored(classifier):
    text = "you are pathetic"
    res = classifier.predict(text)
    censored = classifier.censor(text)

    assert res["is_profane"] is True
    assert censored == "you are p*******"


def test_idiotic_is_censored(classifier):
    text = "you are idiotic"
    res = classifier.predict(text)
    censored = classifier.censor(text)

    assert res["is_profane"] is True
    assert censored == "you are i******"


def test_english_word_forms_are_censored(classifier):
    text = "those idiots are rude"

    assert classifier.predict(text)["is_profane"] is True
    assert classifier.censor(text) == "those i***** are rude"
