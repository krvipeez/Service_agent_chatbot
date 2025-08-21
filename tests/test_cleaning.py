from src.rag_poc.rag.cleaning import basic_clean, clean_context_for_summary

def test_basic_clean():
    assert basic_clean(" a\n\n b ") == "a b"

def test_clean_context():
    out = clean_context_for_summary("CONFIDENTIAL\nPAGE 1 OF 2\nHello world")
    assert "Hello world" in out
    assert "CONFIDENTIAL" not in out
