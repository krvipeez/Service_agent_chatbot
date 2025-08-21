from __future__ import annotations
import os
from typing import List, Dict

try:
    import fitz  # PyMuPDF
    HAVE_PYMUPDF = True
except Exception:
    from PyPDF2 import PdfReader
    HAVE_PYMUPDF = False

from ..rag.cleaning import basic_clean

def extract_pdf_pages(path: str) -> List[Dict]:
    pages: List[Dict] = []
    if HAVE_PYMUPDF:
        doc = fitz.open(path)
        for i, page in enumerate(doc):
            try:
                text = page.get_text("text") or ""
            except Exception:
                text = ""
            text = basic_clean(text)
            pages.append({
                "file_path": path,
                "file_name": os.path.basename(path),
                "page_num": i + 1,
                "text": text,
                "note": None,
                "url": f"file://{path}",
            })
        doc.close()
    else:
        with open(path, "rb") as f:
            reader = PdfReader(f)
            for i, page in enumerate(reader.pages):
                try:
                    text = page.extract_text() or ""
                except Exception:
                    text = ""
                text = basic_clean(text)
                pages.append({
                    "file_path": path,
                    "file_name": os.path.basename(path),
                    "page_num": i + 1,
                    "text": text,
                    "note": None,
                    "url": f"file://{path}",
                })
    return pages
