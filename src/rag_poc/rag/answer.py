from __future__ import annotations
import re
from typing import List, Dict
from .cleaning import clean_context_for_summary
from ..models.summarizer import summarize_structured

def bulletize_fallback(question: str, results: List[Dict]) -> str:
    lines = []
    for r in results[:3]:
        for ln in r["snippet"].splitlines():
            s = ln.strip("•-—* \t")
            if len(s) > 6:
                if any(k in s.lower() for k in [
                    "inspect", "verify", "check", "connect", "calibrate",
                    "clean", "replace", "test", "warning", "caution", "power", "leakage"
                ]):
                    lines.append("• " + s.rstrip(".") + ".")
    if not lines:
        text = " ".join(r["snippet"] for r in results[:2])
        sentences = re.split(r"(?<=[.!?])\s+", text)
        lines = ["• " + s for s in sentences[:5] if len(s) > 6]
    header = f"**Answer (fallback for: {question})**"
    return header + "\n\n" + "\n".join(lines) + "\n\n_Ask me to dive deeper into any step._"

def make_structured_answer(question: str, results: List[Dict]) -> str:
    top = results[:5]
    blocks = []
    for r in top:
        label = f"{r['file_name']} • " + (f"Page {r['page_num']}" if r.get("page_num") else r.get("note","Chunk"))
        blocks.append(f"[{label}]\n{r['snippet']}")
    cleaned_context = "\n\n".join(blocks)
    try:
        text = summarize_structured(question, cleaned_context)
    except Exception:
        text = ""
    if not text or len(text.strip()) < 60:
        text = bulletize_fallback(question, results)
    sources = []
    for r in top:
        page_label = f"Page {r['page_num']}" if r.get("page_num") else (r.get("note") or "Chunk")
        sources.append(f"- {r['file_name']} • {page_label}")
    return text + "\n\n**Sources**\n" + "\n".join(sources)
