# app.py
import os
import re
import io
import faiss
import pickle
import tempfile
from typing import List, Dict, Tuple, Optional

import numpy as np
import pandas as pd
import streamlit as st

# Try PyMuPDF first (faster, more reliable). Fallback to PyPDF2.
try:
    import fitz  # PyMuPDF
    HAVE_PYMUPDF = True
except Exception:
    from PyPDF2 import PdfReader
    HAVE_PYMUPDF = False

from sentence_transformers import SentenceTransformer

# Optional Azure OpenAI (preferred for structured output)
USE_AZURE_OPENAI_DEFAULT = True
try:
    from openai import AzureOpenAI  # openai>=1.0
    HAVE_AZURE_OPENAI = True
except Exception:
    HAVE_AZURE_OPENAI = False

# BART fallback (local summarizer)
from transformers import BartForConditionalGeneration, BartTokenizer
import torch

# ----------------------------
# Config
# ----------------------------
DEFAULT_EMBED_MODEL = "all-MiniLM-L6-v2"
BART_MODEL_NAME = "facebook/bart-large-cnn"

# Azure OpenAI config via env vars (set if you want to use it)
AZURE_OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT", "")
AZURE_OPENAI_API_KEY = os.getenv("AZURE_OPENAI_API_KEY", "")
AZURE_OPENAI_API_VERSION = os.getenv("AZURE_OPENAI_API_VERSION", "2024-02-15-preview")
AZURE_OPENAI_DEPLOYMENT = os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-4o-mini")  # your deployment name

# ----------------------------
# Streamlit setup
# ----------------------------
st.set_page_config(page_title="RAG POC (FAISS + Structured Answers)", layout="wide")
st.title("📄 RAG POC: FAISS + Structured Answers (Streamlit)")
st.caption("Index PDFs/Excels → semantic search with Sentence-Transformers → structured answers via Azure OpenAI or BART fallback.")

# ----------------------------
# Helpers
# ----------------------------
def basic_clean(text: str) -> str:
    if not text:
        return ""
    text = re.sub(r"\s+", " ", text).strip()
    text = "".join(ch for ch in text if ch.isprintable())
    return text

def clean_context_for_summary(text: str) -> str:
    """
    Remove common PDF boilerplate & noise to improve summarization quality.
    """
    if not text:
        return ""
    out = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        u = line.upper()
        if re.search(r"\bPAGE\s+\d+\s+OF\s+\d+\b", u):
            continue
        if u.startswith("CONFIDENTIAL") or "INTERNAL USE ONLY" in u:
            continue
        if re.match(r"^QMS\s+DOCUMENT|REV(?:ISION)?\b", u):
            continue
        # strip very short label-like lines
        if len(line) <= 3:
            continue
        out.append(line)
    return "\n".join(out)

def extract_pdf_pages(path: str) -> List[Dict]:
    pages = []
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
                "url": f"file://{path}"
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
                    "url": f"file://{path}"
                })
    return pages

def extract_excel_chunks(path: str, rows_per_chunk: int = 200) -> List[Dict]:
    out = []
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
                "url": f"file://{path}"
            })
    return out

def build_page_corpus(data_dir: str) -> List[Dict]:
    all_pages = []
    for fname in os.listdir(data_dir):
        fpath = os.path.join(data_dir, fname)
        if not os.path.isfile(fpath):
            continue
        lower = fname.lower()
        if lower.endswith(".pdf"):
            all_pages.extend(extract_pdf_pages(fpath))
        elif lower.endswith(".xlsx") or lower.endswith(".xls"):
            all_pages.extend(extract_excel_chunks(fpath))
    return all_pages

@st.cache_resource(show_spinner=False)
def get_embed_model(model_name: str = DEFAULT_EMBED_MODEL):
    return SentenceTransformer(model_name)

@st.cache_resource(show_spinner=False)
def get_bart():
    tokenizer = BartTokenizer.from_pretrained(BART_MODEL_NAME)
    generator = BartForConditionalGeneration.from_pretrained(BART_MODEL_NAME)
    generator.eval()
    return tokenizer, generator

def build_faiss_index(pages: List[Dict], model) -> Tuple[faiss.Index, List[Dict]]:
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

def search(query: str, index: faiss.Index, meta: List[Dict], model, k: int = 5) -> List[Dict]:
    q_emb = model.encode([query], normalize_embeddings=True).astype("float32")
    D, I = index.search(q_emb, k)
    hits = []
    for score, idx in zip(D[0], I[0]):
        if idx == -1:
            continue
        rec = meta[idx].copy()
        rec["score"] = float(score)
        text = rec.get("text", "")
        # longer snippet, cleaned for summary
        cleaned = clean_context_for_summary(text)
        rec["snippet"] = cleaned[:1200] + ("..." if len(cleaned) > 1200 else "")
        rec["url"] = rec.get("url", "No URL available")
        hits.append(rec)
    return hits

def save_index(index: faiss.Index, meta: List[Dict], workdir: str):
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

# ----------------------------
# Azure OpenAI (preferred) and BART (fallback)
# ----------------------------
@st.cache_resource(show_spinner=False)
def get_azure_client():
    if not (HAVE_AZURE_OPENAI and AZURE_OPENAI_ENDPOINT and AZURE_OPENAI_API_KEY):
        return None
    try:
        client = AzureOpenAI(
            api_key=AZURE_OPENAI_API_KEY,
            api_version=AZURE_OPENAI_API_VERSION,
            azure_endpoint=AZURE_OPENAI_ENDPOINT,
        )
        return client
    except Exception:
        return None

def llm_structured_answer_with_azure_openai(question: str, cleaned_context: str, max_tokens: int = 900) -> Optional[str]:
    client = get_azure_client()
    if client is None:
        return None
    system = (
        "You are a precise technical writer. Create a clear, structured answer from the provided context. "
        "Use short headings, bullet points, and step-wise instructions. Remove document headers/footers, legal boilerplate, and irrelevant text. "
        "Keep details accurate. If procedures exist, summarize them as actionable steps. Write in concise English."
    )
    user = f"""Question: {question}

Context (excerpts from service manuals / spreadsheets):
{cleaned_context}

Formatting rules:
- Start with a one-sentence overview.
- Use section headers with emojis when helpful (e.g., 🔧, 🛠️, ⚠️, 💻).
- Use concise bullets and numbered steps.
- Avoid copying irrelevant lines (revision IDs, page numbers, 'confidential').
- End with a short 'Need more?' prompt.
"""
    try:
        resp = client.chat.completions.create(
            model=AZURE_OPENAI_DEPLOYMENT,
            messages=[{"role":"system","content":system},{"role":"user","content":user}],
            temperature=0.2,
            max_tokens=max_tokens,
        )
        return resp.choices[0].message.content.strip()
    except Exception as e:
        st.warning(f"Azure OpenAI call failed; using local BART. ({e})")
        return None

def summarize_with_bart_structured(question: str, cleaned_context: str) -> str:
    """
    Use BART but steer it with a strong prompt for structure (it’s still a summarizer).
    """
    tokenizer, generator = get_bart()
    prompt = f"""
You are a technical writer. Using the provided context from service manuals,
create a clear, structured, and concise answer to the question.

Question: {question}

Guidelines:
- Use headings for major sections (can include emojis like 🔧 🛠️ ⚠️ 💻)
- Use bullet points and numbered steps
- Remove document headers/footers, disclaimers, and boilerplate
- Keep facts accurate, write concisely
- End with 'Need more? I can go deeper on a specific component or step.'

Context:
{cleaned_context}
"""
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024, padding=True)
    with torch.no_grad():
        summary_ids = generator.generate(
            inputs["input_ids"],
            max_length=220,
            min_length=90,
            do_sample=False,
            num_beams=4,
            early_stopping=True,
        )
    return tokenizer.decode(summary_ids[0], skip_special_tokens=True)

def make_structured_answer(question: str, results: List[Dict]) -> str:
    # Merge top snippets into a single cleaned context; keep it compact
    # (prioritize top 3–5 to stay within token limits)
    top = results[:5]
    cleaned_blocks = []
    for r in top:
        label = f"{r['file_name']} • " + (f"Page {r['page_num']}" if r.get("page_num") else r.get("note","Chunk"))
        cleaned_blocks.append(f"[{label}]\n{r['snippet']}")
    cleaned_context = "\n\n".join(cleaned_blocks)

    # Try Azure OpenAI first (if configured), else BART
    text = None
    if USE_AZURE_OPENAI_DEFAULT:
        text = llm_structured_answer_with_azure_openai(question, cleaned_context)
    if not text:
        text = summarize_with_bart_structured(question, cleaned_context)

    # Add a simple “Sources” section based on the results we used
    sources = []
    for r in top:
        page_label = f"Page {r['page_num']}" if r.get("page_num") else (r.get("note") or "Chunk")
        sources.append(f"- {r['file_name']} • {page_label}")
    src_block = "\n\n**Sources**\n" + "\n".join(sources)
    return text + src_block

# ----------------------------
# Sidebar: data & settings
# ----------------------------
with st.sidebar:
    st.header("⚙️ Settings")

    embed_model_name = st.text_input("Embedding model", value=DEFAULT_EMBED_MODEL)
    top_k = st.slider("Top K results", min_value=1, max_value=20, value=8)
    rows_per_chunk = st.number_input("Excel rows per chunk", min_value=50, max_value=1000, value=200, step=50)

    st.markdown("---")
    st.subheader("LLM")
    use_azure = st.checkbox("Prefer Azure OpenAI for structured answers", value=USE_AZURE_OPENAI_DEFAULT and HAVE_AZURE_OPENAI)
    st.caption("If unchecked or unavailable, the app falls back to local BART summarization.")
    global USE_AZURE_OPENAI_DEFAULT
    USE_AZURE_OPENAI_DEFAULT = use_azure

    st.markdown("---")
    st.subheader("Data source")
    mode = st.radio("Choose source", ["Folder path", "Upload files"], horizontal=True)

    if "workdir" not in st.session_state:
        st.session_state.workdir = tempfile.mkdtemp(prefix="rag_poc_")
    workdir = st.session_state.workdir
    st.caption(f"Working dir (index & uploads): `{workdir}`")

    data_dir = None
    uploaded_files = None

    if mode == "Folder path":
        data_dir = st.text_input("Path to folder with PDFs/Excels", value=os.getenv("DATA_DIR", ""))
        st.info("Runs on the machine where this app executes (local path or server path).")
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
    build_btn = st.button("🧱 Build / Update Index", use_container_width=True)
    clear_btn = st.button("🗑️ Delete Index", type="secondary", use_container_width=True)

# ----------------------------
# Build / delete index
# ----------------------------
if clear_btn:
    try:
        for fn in ["faiss_pages.index", "faiss_pages.meta.pkl"]:
            p = os.path.join(workdir, fn)
            if os.path.exists(p):
                os.remove(p)
        st.success("Index files deleted.")
    except Exception as e:
        st.error(f"Failed to delete index: {e}")

if build_btn:
    if not data_dir or not os.path.isdir(data_dir):
        st.error("Provide a valid folder path or upload files first.")
    else:
        with st.spinner("Building corpus and index…"):
            try:
                pages = build_page_corpus(data_dir)
                st.write(f"Found **{len(pages)}** pages/chunks.")
                embed_model = get_embed_model(embed_model_name)
                index, meta = build_faiss_index(pages, embed_model)
                save_index(index, meta, workdir)
                st.success("Index built and saved.")
            except Exception as e:
                st.exception(e)

# ----------------------------
# Search & structured answer (auto-build if missing)
# ----------------------------
st.markdown("## 🔎 Search")
q = st.text_input("Enter your question or search query")

colA, colB = st.columns([1, 2], gap="large")
with colA:
    loaded = load_index(workdir)
    can_build = (mode == "Folder path" and data_dir and os.path.isdir(data_dir)) or (mode == "Upload files" and uploaded_files)
    go = st.button("Search", type="primary", disabled=(not loaded and not can_build))
    show_context = st.toggle("Show cleaned context used for answer", value=False)

# Auto-build if missing
if go and not loaded:
    if not can_build:
        st.error("No index found and no data source. Upload files or set a valid folder, then build.")
    else:
        with st.spinner("No index found. Building one now…"):
            try:
                pages = build_page_corpus(data_dir)
                st.write(f"Found **{len(pages)}** pages/chunks.")
                embed_model = get_embed_model(embed_model_name)
                index, meta = build_faiss_index(pages, embed_model)
                save_index(index, meta, workdir)
                st.success("Index built and saved.")
                loaded = (index, meta)
            except Exception as e:
                st.exception(e)
                loaded = None

# Proceed with search
if go and loaded and q.strip():
    index, meta = loaded
    with st.spinner("Searching…"):
        try:
            embed_model = get_embed_model(embed_model_name)
            results = search(q, index, meta, embed_model, k=top_k)
        except Exception as e:
            results = []
            st.exception(e)

    if not results:
        st.info("No hits.")
    else:
        st.markdown("### 🧩 Top matches")
        for i, r in enumerate(results, start=1):
            page_label = f"Page {r.get('page_num')}" if r.get("page_num") else (r.get("note") or "Chunk")
            with st.expander(f"{i}. {r['file_name']} • {page_label} • score={r['score']:.3f}", expanded=(i == 1)):
                st.write(r["snippet"])
                st.caption(f"Path: {r['file_path']}")
                if r.get("url") and str(r["url"]).startswith("file://"):
                    st.caption(f"URL: {r['url']}")

        # Build structured answer
        with st.spinner("Generating structured answer…"):
            answer = make_structured_answer(q, results)

        st.markdown("### 🧠 Answer")
        st.write(answer)

        if show_context:
            st.markdown("### 📎 Cleaned context used")
            cleaned_context = "\n\n".join([clean_context_for_summary(r["snippet"]) for r in results[:5]])
            st.text(cleaned_context)

elif go and not q.strip():
    st.warning("Please enter a query.")

# ----------------------------
# Footer tips
# ----------------------------
with st.expander("ℹ️ Notes & Tips"):
    st.markdown(
        """
- Azure OpenAI is preferred for clean, instruction-style output. If it isn't configured, the app uses local BART.
- To enable Azure OpenAI, set environment variables: `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_DEPLOYMENT` (and optionally `AZURE_OPENAI_API_VERSION`).
- Excel sheets are chunked by rows (configurable in the sidebar).
- If you embed this app in Teams as a tab, ensure your hosting adds CSP `frame-ancestors` for Microsoft 365 and removes `X-Frame-Options`.
        """
    )
