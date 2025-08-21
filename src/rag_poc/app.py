from __future__ import annotations
import os, tempfile
import streamlit as st

import sys
import os

# Add the src directory to the Python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))


from rag_poc.config import (
    DEFAULT_EMBED_MODEL, TOP_K_DEFAULT, EXCEL_ROWS_PER_CHUNK_DEFAULT,
)

from rag_poc.ui.components import sidebar_settings, show_results
from rag_poc.ui.components import sidebar_settings, show_results
from rag_poc.io.corpus import build_page_corpus
from rag_poc.models.embeddings import get_embed_model
from rag_poc.indexing.search import build_faiss_index, search
from rag_poc.indexing.faiss_io import save_index, load_index
from rag_poc.rag.answer import make_structured_answer
from rag_poc.rag.cleaning import clean_context_for_summary

st.set_page_config(page_title="RAG POC (Local Only: FAISS + BART)", layout="wide")
st.title("📄 RAG POC (Local) — FAISS + BART")
st.caption("Runs fully on your machine: index PDFs/Excels → semantic search → structured answers with local BART + bulletize fallback.")

with st.sidebar:
    embed_model_name, top_k, rows_per_chunk = sidebar_settings(DEFAULT_EMBED_MODEL, TOP_K_DEFAULT, EXCEL_ROWS_PER_CHUNK_DEFAULT)

    mode = st.radio("Choose source", ["Folder path", "Upload files"], horizontal=True)
    if "workdir" not in st.session_state:
        st.session_state.workdir = tempfile.mkdtemp(prefix="rag_poc_")
    workdir = st.session_state.workdir
    st.caption(f"Working dir (index & uploads): `{workdir}`")

    data_dir = None
    uploaded_files = None

    if mode == "Folder path":
        data_dir = st.text_input("Path to folder with PDFs/Excels", value=os.getenv("DATA_DIR", ""))
        st.info("Runs on the same machine as this app (local/server path).")
    else:
        uploaded_files = st.file_uploader("Upload PDFs/XLSX/XLS", type=["pdf", "xlsx", "xls"], accept_multiple_files=True)
        if uploaded_files:
            uploads_root = os.path.join(workdir, "uploads")
            os.makedirs(uploads_root, exist_ok=True)
            for up in uploaded_files:
                target = os.path.join(uploads_root, up.name)
                with open(target, "wb") as f:
                    f.write(up.read())
            data_dir = uploads_root
            st.success(f"Uploaded {len(uploaded_files)} file(s).")

    st.markdown("---")
    if st.button("🧱 Build / Update Index", use_container_width=True):
        if not data_dir or not os.path.isdir(data_dir):
            st.error("Provide a valid folder path or upload files first.")
        else:
            with st.spinner("Building corpus and index…"):
                pages = build_page_corpus(data_dir, rows_per_chunk)
                st.write(f"Found **{len(pages)}** pages/chunks.")
                embed_model = get_embed_model(embed_model_name)
                index, meta = build_faiss_index(pages, embed_model)
                save_index(index, meta, workdir)
                st.success("Index built and saved.")

    if st.button("🗑️ Delete Index", type="secondary", use_container_width=True):
        try:
            for fn in ["faiss_pages.index", "faiss_pages.meta.pkl"]:
                p = os.path.join(workdir, fn)
                if os.path.exists(p):
                    os.remove(p)
            st.success("Index files deleted.")
        except Exception as e:
            st.error(f"Failed to delete index: {e}")

st.markdown("## 🔎 Search")
q = st.text_input("Enter your question or search query")

colA, colB = st.columns([1, 2], gap="large")
with colA:
    loaded = load_index(st.session_state.workdir)
    can_build = (mode == "Folder path" and data_dir and os.path.isdir(data_dir)) or (mode == "Upload files" and uploaded_files)
    go = st.button("Search", type="primary", disabled=(not loaded and not can_build))
    show_context = st.toggle("Show cleaned context used for answer", value=False)

if go and not loaded:
    if not can_build:
        st.error("No index found and no data source. Upload files or set a valid folder, then build.")
    else:
        with st.spinner("No index found. Building one now…"):
            pages = build_page_corpus(data_dir, rows_per_chunk)
            st.write(f"Found **{len(pages)}** pages/chunks.")
            embed_model = get_embed_model(embed_model_name)
            index, meta = build_faiss_index(pages, embed_model)
            save_index(index, meta, st.session_state.workdir)
            st.success("Index built and saved.")
            loaded = (index, meta)

if go and loaded and q.strip():
    index, meta = loaded
    with st.spinner("Searching…"):
        embed_model = get_embed_model(embed_model_name)
        results = search(q, index, meta, k=top_k, model=embed_model)

    if not results:
        st.info("No hits.")
    else:
        show_results(results)
        with st.spinner("Generating structured answer (local BART)…"):
            answer = make_structured_answer(q, results)
        st.markdown("### 🧠 Answer")
        st.write(answer)
        if show_context:
            st.markdown("### 📎 Cleaned context used")
            cleaned_context = "\n\n".join([clean_context_for_summary(r["snippet"]) for r in results[:5]])
            st.text(cleaned_context)
elif go and not q.strip():
    st.warning("Please enter a query.")

with st.expander("ℹ️ Notes & Tips"):
    st.markdown(
        """
- This build uses only local models (no Azure). First run will download BART weights (~1.6GB).
- If memory is tight, reduce **Top K** to 3–5 so less context is summarized.
- Excel sheets are chunked by rows; adjust in the sidebar.
- Later, when hosting for Teams, set CSP `frame-ancestors` on your host and remove `X-Frame-Options`.
        """
    )
