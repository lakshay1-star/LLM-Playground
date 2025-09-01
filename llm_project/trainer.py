"""Training and evaluation utilities (lightweight stubs)."""
from typing import List, Dict, Tuple
from .model import DummyLLM, predict_batch

def evaluate_model(model: DummyLLM, records: List[Dict]) -> Tuple[float, dict]:
    preds = predict_batch(model, records)
    gold = [r.get('answer') for r in records]
    correct = sum(1 for p,g in zip(preds,gold) if p==g)
    acc = correct / max(1, len(gold))
    return acc, {'accuracy': acc, 'n': len(gold)}

def train_fake_model(records: List[Dict]) -> DummyLLM:
    # This is a placeholder 'training' function that returns a DummyLLM
    model = DummyLLM('trained-dummy')
    return model
