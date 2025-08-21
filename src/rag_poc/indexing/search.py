from __future__ import annotations
from typing import List, Dict, Tuple
import faiss

from ..models.embeddings import get_embed_model
from ..rag.cleaning import clean_context_for_summary

def build_faiss_index(pages: List[Dict], model=None) -> Tuple[faiss.Index, List[Dict]]:
    if model is None:
        model = get_embed_model()
    texts = [p["text"] for p in pages]
    non_empty = [(i, t) for i, t in enumerate(texts) if t.strip()]
    if not non_empty:
        raise RuntimeError("No non-empty page/chunk texts to index.")
    idx_map, clean_texts = zip(*non_empty)
    embeddings = model.encode(list(clean_texts), show_progress_bar=True, normalize_embeddings=True).astype("float32")
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    meta = [pages[i] for i in idx_map]
    return index, meta

def search(query: str, index: faiss.Index, meta: List[Dict], k: int = 5, model=None) -> List[Dict]:
    if model is None:
        model = get_embed_model()
    q_emb = model.encode([query], normalize_embeddings=True).astype("float32")
    D, I = index.search(q_emb, k)
    hits = []
    for score, idx in zip(D[0], I[0]):
        if idx == -1:
            continue
        rec = meta[idx].copy()
        rec["score"] = float(score)
        text = rec.get("text", "")
        cleaned = clean_context_for_summary(text)
        rec["snippet"] = cleaned[:1200] + ("..." if len(cleaned) > 1200 else "")
        rec["url"] = rec.get("url", "No URL available")
        hits.append(rec)
    return hits
