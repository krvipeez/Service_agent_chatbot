from __future__ import annotations
import os

DEFAULT_EMBED_MODEL = os.getenv("EMBED_MODEL", "all-MiniLM-L6-v2")
BART_MODEL_NAME = os.getenv("BART_MODEL", "facebook/bart-large-cnn")
MAX_SUMMARY_TOKENS = int(os.getenv("MAX_SUMMARY_TOKENS", 300))
MIN_SUMMARY_TOKENS = int(os.getenv("MIN_SUMMARY_TOKENS", 110))
TOP_K_DEFAULT = int(os.getenv("TOP_K", 8))
EXCEL_ROWS_PER_CHUNK_DEFAULT = int(os.getenv("ROWS_PER_CHUNK", 200))
