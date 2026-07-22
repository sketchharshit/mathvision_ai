"""
OCR Module — MathVision AI
============================
Extracts text from an uploaded image of a math problem using Tesseract
OCR (local, no API key, no internet). Includes preprocessing to improve
accuracy on typical math-problem photos/screenshots (handwriting is much
harder for Tesseract — this works best on printed/typed problems, phone
screenshots, or clearly-written problems).

Requirements:
    pip install pytesseract pillow
    Tesseract binary must be installed on the system:
      - Ubuntu/Debian: sudo apt-get install tesseract-ocr
      - Windows: install from https://github.com/UB-Mannheim/tesseract/wiki
                 and set pytesseract.pytesseract.tesseract_cmd to its path
      - Mac: brew install tesseract
"""

from __future__ import annotations

import re
from pathlib import Path

import pytesseract
from PIL import Image, ImageFilter, ImageOps


def normalize_ocr_math(text: str) -> str:
    """
    Fix common OCR misreadings specific to math exponents. Scoped ONLY to
    OCR output (never applied to text someone typed directly), because
    these heuristics assume the input is noisy in specific, predictable
    ways that a real "*" a person typed would not be.

    Two patterns handled:
      1. "x2" (letter immediately followed by a digit, no operator) — this
         is what Tesseract typically produces when it reads a real
         superscript exponent like x² but drops the superscript formatting.
         -> normalized to "x^2".
      2. "x*2" (letter, then *, then digit) — Tesseract sometimes misreads
         a "^" character as "*". Real typed multiplication almost always
         puts the number first ("2*x", "2x"), so letter-star-digit in this
         exact order is a safe signal it was actually meant as an exponent.
         -> normalized to "x^2".
    """
    text = re.sub(r"([a-zA-Z])\*(\d)\b", r"\1^\2", text)
    text = re.sub(r"([a-zA-Z])(\d)\b", r"\1^\2", text)
    return text


def preprocess_image(image: Image.Image) -> Image.Image:
    """Basic preprocessing that noticeably helps OCR accuracy on math
    problems: grayscale, contrast boost, and light sharpening."""
    gray = ImageOps.grayscale(image)
    # Upscale small images — OCR does much better with more pixels per character
    if gray.width < 1000:
        scale = 1000 / gray.width
        gray = gray.resize((int(gray.width * scale), int(gray.height * scale)))
    gray = ImageOps.autocontrast(gray)
    sharpened = gray.filter(ImageFilter.SHARPEN)
    return sharpened


def extract_text_from_image(image_path: str | Path) -> str:
    """Read an image file and return the OCR'd text."""
    image = Image.open(image_path)
    processed = preprocess_image(image)
    # psm 6 = "assume a single uniform block of text", works well for a
    # single math problem in a photo/screenshot
    config = "--psm 6"
    text = pytesseract.image_to_string(processed, config=config)
    return normalize_ocr_math(text.strip())


def extract_text_from_bytes(image_bytes: bytes) -> str:
    """Same as extract_text_from_image but takes raw bytes (e.g. from a
    web upload) instead of a file path."""
    import io
    image = Image.open(io.BytesIO(image_bytes))
    processed = preprocess_image(image)
    config = "--psm 6"
    text = pytesseract.image_to_string(processed, config=config)
    return normalize_ocr_math(text.strip())


def check_tesseract_installed() -> tuple[bool, str]:
    """Verify Tesseract is installed and reachable. Call this at startup
    so a missing installation gives a clear message instead of a cryptic
    error the first time someone uploads an image."""
    try:
        version = pytesseract.get_tesseract_version()
        return True, f"Tesseract OCR {version} is available."
    except Exception as e:
        return False, (
            "Tesseract OCR is not installed or not on PATH. Install it:\n"
            "  Ubuntu/Debian: sudo apt-get install tesseract-ocr\n"
            "  Mac: brew install tesseract\n"
            "  Windows: https://github.com/UB-Mannheim/tesseract/wiki\n"
            f"(Error: {e})"
        )


if __name__ == "__main__":
    ok, msg = check_tesseract_installed()
    print(msg)
