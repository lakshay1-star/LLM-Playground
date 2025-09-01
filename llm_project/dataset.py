"""Dataset helpers and synthetic example data generator."""
from typing import List, Dict
import random
from .utils import save_jsonl

def generate_qa_pairs(n=50):
    pairs = []
    for i in range(n):
        q = f"What is the sentiment of sentence {i}?"
        text = random.choice(["I love this product!", "This is terrible.", "It is okay."])
        a = "positive" if "love" in text else ("negative" if "terrible" in text else "neutral")
        pairs.append({"id": i, "question": q, "context": text, "answer": a})
    return pairs

def create_sample_dataset(path='data/sample_qa.jsonl', n=50):
    pairs = generate_qa_pairs(n)
    save_jsonl(path, pairs)
    return path
