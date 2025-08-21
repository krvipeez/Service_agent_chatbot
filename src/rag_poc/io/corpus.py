from __future__ import annotations
import os
from typing import List, Dict
from .extract_pdf import extract_pdf_pages
from .extract_excel import extract_excel_chunks

def build_page_corpus(data_dir: str, rows_per_chunk: int = 200) -> List[Dict]:
    all_pages: List[Dict] = []
    for fname in os.listdir(data_dir):
        fpath = os.path.join(data_dir, fname)
        if not os.path.isfile(fpath):
            continue
        lower = fname.lower()
        if lower.endswith(".pdf"):
            all_pages.extend(extract_pdf_pages(fpath))
        elif lower.endswith((".xlsx", ".xls")):
            all_pages.extend(extract_excel_chunks(fpath, rows_per_chunk=rows_per_chunk))
    return all_pages
