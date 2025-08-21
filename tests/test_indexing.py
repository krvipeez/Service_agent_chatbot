import numpy as np
from src.rag_poc.indexing.search import build_faiss_index, search

class FakeModel:
    def encode(self, xs, **kw):
        import numpy as np
        return np.stack([np.ones(3, dtype=np.float32) * (i + 1) for i, _ in enumerate(xs)])

def test_build_and_search():
    pages = [
        {"text": "hello world", "file_path": "a", "file_name": "a", "page_num": 1, "note": None, "url": "file://a"},
        {"text": "second doc", "file_path": "b", "file_name": "b", "page_num": 2, "note": None, "url": "file://b"},
    ]
    index, meta = build_faiss_index(pages, model=FakeModel())
    res = search("hello", index, meta, k=1, model=FakeModel())
    assert len(res) == 1
