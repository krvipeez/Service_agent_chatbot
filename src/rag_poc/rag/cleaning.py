from __future__ import annotations
import re

def basic_clean(text: str) -> str:
    if not text:
        return ""
    text = re.sub(r"\s+", " ", text).strip()
    text = "".join(ch for ch in text if ch.isprintable())
    return text

def clean_context_for_summary(text: str) -> str:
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
        if len(line) <= 3:
            continue
        out.append(line)
    return "\n".join(out)
