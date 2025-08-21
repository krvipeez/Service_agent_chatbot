from __future__ import annotations
from functools import lru_cache
from sentence_transformers import SentenceTransformer
from ..config import DEFAULT_EMBED_MODEL

@lru_cache(maxsize=1)
def get_embed_model(model_name: str = DEFAULT_EMBED_MODEL):
    return SentenceTransformer(model_name)
