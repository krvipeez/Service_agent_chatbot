from __future__ import annotations
import os
import pickle
from typing import List, Tuple, Optional, Dict
import faiss

def save_index(index: faiss.Index, meta: List[Dict], workdir: str):
    os.makedirs(workdir, exist_ok=True)
    faiss.write_index(index, os.path.join(workdir, "faiss_pages.index"))
    with open(os.path.join(workdir, "faiss_pages.meta.pkl"), "wb") as f:
        pickle.dump(meta, f)

def load_index(workdir: str) -> Optional[Tuple[faiss.Index, List[Dict]]]:
    idx_path = os.path.join(workdir, "faiss_pages.index")
    meta_path = os.path.join(workdir, "faiss_pages.meta.pkl")
    if os.path.exists(idx_path) and os.path.exists(meta_path):
        index = faiss.read_index(idx_path)
        with open(meta_path, "rb") as f:
            meta = pickle.load(f)
        return index, meta
    return None
