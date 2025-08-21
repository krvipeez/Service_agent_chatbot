# RAG POC (Local) — FAISS + BART + Streamlit

## Dev
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -e .
streamlit run src/rag_poc/app.py
```

## Env
- `EMBED_MODEL` (default: all-MiniLM-L6-v2)
- `BART_MODEL` (default: facebook/bart-large-cnn)
- `TOP_K` (default: 8)
- `ROWS_PER_CHUNK` (default: 200)
