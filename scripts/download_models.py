from transformers import BartForConditionalGeneration, BartTokenizer
from sentence_transformers import SentenceTransformer
import os

EMBED = os.getenv("EMBED_MODEL", "all-MiniLM-L6-v2")
BART = os.getenv("BART_MODEL", "facebook/bart-large-cnn")

print("Preloading:", EMBED, BART)
SentenceTransformer(EMBED)
BartTokenizer.from_pretrained(BART)
BartForConditionalGeneration.from_pretrained(BART)
print("Done.")
