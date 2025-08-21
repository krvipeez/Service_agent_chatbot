from __future__ import annotations
from typing import TypedDict, Optional

class PageChunk(TypedDict):
    file_path: str
    file_name: str
    page_num: Optional[int]
    text: str
    note: Optional[str]
    url: str

class SearchHit(PageChunk):
    score: float
    snippet: str
