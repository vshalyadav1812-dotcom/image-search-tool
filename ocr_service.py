import os
import shutil

import numpy as np
import pytesseract
from PIL import Image, ImageOps

try:
    import cv2
except ImportError:  # pragma: no cover - optional fallback if OpenCV is absent
    cv2 = None


class OCRService:
    def __init__(self):
        # Auto-detect Tesseract on Windows if not already in PATH
        if not shutil.which("tesseract") and os.name == "nt":
            for candidate in (
                r"C:\Program Files\Tesseract-OCR\tesseract.exe",
                r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
            ):
                if os.path.isfile(candidate):
                    pytesseract.pytesseract.tesseract_cmd = candidate
                    break

    def _preprocess_for_ocr(self, image: Image.Image) -> Image.Image:
        """Normalize orientation, upscale small text, invert dark backgrounds, and boost contrast."""
        rgb = ImageOps.exif_transpose(image).convert("RGB")
        if cv2 is None:
            return rgb

        gray = cv2.cvtColor(np.array(rgb), cv2.COLOR_RGB2GRAY)
        height, width = gray.shape[:2]
        min_dim = min(height, width)
        max_dim = max(height, width)

        if 0 < min_dim < 900 and max_dim < 1800:
            scale = min(2.0, 1800.0 / max_dim)
            if scale > 1.05:
                gray = cv2.resize(
                    gray,
                    (int(round(width * scale)), int(round(height * scale))),
                    interpolation=cv2.INTER_CUBIC,
                )

        # Invert dark-mode UI screenshots / terminals so Tesseract sees dark text on light background
        if float(np.median(gray)) < 115.0:
            gray = 255 - gray

        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        return Image.fromarray(enhanced)

    def extract_text(self, image_path: str) -> str:
        """Extract text from an image file using preprocessed Tesseract OCR."""
        try:
            with Image.open(image_path) as image:
                processed = self._preprocess_for_ocr(image)
            text = pytesseract.image_to_string(processed, config="--oem 3 --psm 6").strip()
            if not text:
                text = pytesseract.image_to_string(processed, config="--oem 3 --psm 3").strip()
            return text
        except Exception as e:
            print(f"Error extracting text from {image_path}: {e}")
            return ""
