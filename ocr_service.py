import os
import shutil
import pytesseract
from PIL import Image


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

    def extract_text(self, image_path: str) -> str:
        """Extract text from an image file using Tesseract OCR."""
        try:
            with Image.open(image_path) as image:
                text = pytesseract.image_to_string(image)
            return text.strip()
        except Exception as e:
            print(f"Error extracting text from {image_path}: {e}")
            return ""
