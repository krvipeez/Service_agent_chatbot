from __future__ import annotations
from functools import lru_cache
import torch
from transformers import BartForConditionalGeneration, BartTokenizer
from ..config import BART_MODEL_NAME, MAX_SUMMARY_TOKENS, MIN_SUMMARY_TOKENS

@lru_cache(maxsize=1)
def _load_bart():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = BartTokenizer.from_pretrained(BART_MODEL_NAME)
    gen = BartForConditionalGeneration.from_pretrained(BART_MODEL_NAME)
    gen.to(device)
    gen.eval()
    return tok, gen, device

def summarize_structured(question: str, cleaned_context: str) -> str:
    tok, gen, device = _load_bart()
    prompt = f"""
You are a technical writer. Using the provided context from service manuals,
create a clear, structured, and concise answer to the question.

Question: {question}

Guidelines:
- Use short headings (emojis like 🔧 🛠️ ⚠️ 💻 allowed)
- Use bullet points and numbered steps
- Remove headers/footers, disclaimers, boilerplate
- Keep facts accurate; be concise
- End with: 'Need more? I can go deeper on a specific component or step.'

Context:
{cleaned_context}
"""
    inputs = tok(prompt, return_tensors="pt", truncation=True, max_length=1024, padding=True).to(device)
    with torch.no_grad():
        summary_ids = gen.generate(
            inputs["input_ids"],
            max_length=MAX_SUMMARY_TOKENS,
            min_length=MIN_SUMMARY_TOKENS,
            do_sample=False,
            num_beams=4,
            early_stopping=True,
        )
    return tok.decode(summary_ids[0], skip_special_tokens=True)
