from __future__ import annotations
import os
from typing import List, Dict
import pandas as pd
from ..rag.cleaning import basic_clean

def extract_excel_chunks(path: str, rows_per_chunk: int = 200) -> List[Dict]:
    out: List[Dict] = []
    xls = pd.ExcelFile(path)
    for sheet_name in xls.sheet_names:
        try:
            df = pd.read_excel(path, sheet_name=sheet_name)
        except Exception:
            continue
        if df.empty:
            continue
        n = len(df)
        for start in range(0, n, rows_per_chunk):
            end = min(start + rows_per_chunk, n)
            sub = df.iloc[start:end]
            text = basic_clean(sub.to_string(index=False))
            out.append({
                "file_path": path,
                "file_name": os.path.basename(path),
                "page_num": None,
                "text": text,
                "note": f"Excel | Sheet='{sheet_name}' rows {start+1}-{end}",
                "url": f"file://{path}",
            })
    return out
