from __future__ import annotations
import streamlit as st

def sidebar_settings(default_embed_model: str, top_k_default: int, rows_per_chunk_default: int):
    st.header("⚙️ Settings")
    embed_model_name = st.text_input("Embedding model", value=default_embed_model)
    top_k = st.slider("Top K results", 1, 20, top_k_default)
    rows_per_chunk = st.number_input("Excel rows per chunk", 50, 1000, rows_per_chunk_default, step=50)
    return embed_model_name, top_k, rows_per_chunk

def show_results(results):
    st.markdown("### 🧩 Top matches")
    for i, r in enumerate(results, start=1):
        page_label = f"Page {r.get('page_num')}" if r.get("page_num") else (r.get("note") or "Chunk")
        with st.expander(f"{i}. {r['file_name']} • {page_label} • score={r['score']:.3f}", expanded=(i == 1)):
            st.write(r["snippet"])
            st.caption(f"Path: {r['file_path']}")
            if r.get("url") and str(r["url"]).startswith("file://"):
                st.caption(f"URL: {r['url']}")
