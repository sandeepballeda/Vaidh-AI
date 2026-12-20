from pathlib import Path

import pymupdf as fitz
import pytesseract
from PIL import Image


def extract_page(
    pdf_path: str | Path,
    page_number: int,
    language: str = "eng",
    force_ocr: bool = False,
) -> dict:

    pdf_path = Path(pdf_path)

    if not pdf_path.exists():
        raise FileNotFoundError(pdf_path)

    with fitz.open(pdf_path) as document:

        if not 1 <= page_number <= len(document):
            raise ValueError("Invalid page number")

        page = document[page_number - 1]

        text = page.get_text("text").strip()
        method = "native"

        if force_ocr or not text:
            pixmap = page.get_pixmap(
                matrix=fitz.Matrix(3, 3),
                alpha=False,
            )

            image = Image.frombytes(
                "RGB",
                (pixmap.width, pixmap.height),
                pixmap.samples,
            )

            text = pytesseract.image_to_string(
                image,
                lang=language,
            ).strip()

            method = "ocr"

        return {
            "source": str(pdf_path),
            "page": page_number,
            "method": method,
            "language": language,
            "text": text,
        }