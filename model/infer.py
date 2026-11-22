#!/usr/bin/env python3
"""
Inference CLI and Testing Script for Multilingual Profanity Filter.

Usage:
    python infer.py --text "This place was awesome!"
    python infer.py --text "C'est de la merde, quel connard"
    python infer.py --interactive
"""

import sys
import argparse
import json
from pathlib import Path

from classifier import MultilingualProfanityClassifier

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
HEAD_PATH = MODELS_DIR / "logistic_head.joblib"
LEXICON_PATH = BASE_DIR / "data" / "raw" / "ldnoobw" / "multilingual_profanity_lexicon.json"


def main():
    parser = argparse.ArgumentParser(description="Multilingual Profanity Classifier Inference")
    parser.add_argument("--text", type=str, help="Text to classify")
    parser.add_argument("--censor", action="store_true", help="Also output censored text")
    parser.add_argument("--interactive", action="store_true", help="Launch interactive prompt")
    parser.add_argument("--head-path", type=str, default=str(HEAD_PATH), help="Path to logistic head checkpoint")
    parser.add_argument("--threshold", type=float, default=0.5, help="Classification probability threshold")
    args = parser.parse_args()

    head = args.head_path if Path(args.head_path).exists() else None
    lexicon = str(LEXICON_PATH) if LEXICON_PATH.exists() else None

    print("\nLoading Multilingual Profanity Classifier...")
    model = MultilingualProfanityClassifier(
        logistic_head_path=head,
        lexicon_path=lexicon,
    )
    print("Model initialized.\n")

    if args.text:
        res = model.predict(args.text, threshold=args.threshold)
        print("=" * 60)
        print(f"Input:         {res['text']}")
        print(f"Is Profane:    {'🚨 YES' if res['is_profane'] else '✅ NO'}")
        print(f"Confidence:    {res['probability'] * 100:.2f}%")
        print(f"Method:        {res['method']}")
        print("Zero-Shot Breakdown:")
        for k, v in res["zero_shot_scores"].items():
            print(f"  - {k}: {v * 100:.1f}%")
        if args.censor:
            print(f"Censored:      {model.censor(args.text)}")
        print("=" * 60)

    elif args.interactive:
        print("Interactive Multilingual Profanity Filter (Type 'quit' or 'exit' to stop)")
        print("-" * 60)
        while True:
            try:
                user_input = input("\nEnter text: ").strip()
                if user_input.lower() in ["quit", "exit", "q"]:
                    break
                if not user_input:
                    continue
                res = model.predict(user_input, threshold=args.threshold)
                status = "🚨 PROFANE / TOXIC" if res["is_profane"] else "✅ CLEAN"
                print(f"Status:     {status} (Probability: {res['probability'] * 100:.1f}%)")
                print(f"Censored:   {model.censor(user_input)}")
            except (KeyboardInterrupt, EOFError):
                break
        print("\nExiting interactive mode.")
    else:
        # Default test examples
        test_samples = [
            "What a lovely apartment with a great sunset view!",
            "This place is absolute shit, the host is a complete asshole.",
            "Cet appartement était vraiment formidable et très propre.",
            "C'est de la merde totale, ne réservez jamais cet endroit.",
            "El apartamento estuvo excelente, muy bien ubicado.",
            "Vete a la mierda, anfitrión malparido y estafador.",
            "Wunderschöne Wohnung in ruhiger Lage, gerne wieder.",
            "Das ist so ein Scheißladen, unverschämter Vermieter.",
            "यहाँ बहुत शांति थी और सब कुछ बहुत बढ़िया था।",
            "Chutiya host tha, bilkul fraud aur batameez insaan.",
        ]
        print("Running demo evaluations on multilingual sample sentences:")
        print("-" * 75)
        for s in test_samples:
            r = model.predict(s, threshold=args.threshold)
            status = "🚨 PROFANE" if r["is_profane"] else "✅ CLEAN"
            print(f"[{status:10}] ({r['probability'] * 100:5.1f}%) : {s}")
        print("-" * 75)


if __name__ == "__main__":
    main()
