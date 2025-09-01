"""Entrypoint for llm_project."""
from .dataset import create_sample_dataset
from .trainer import train_fake_model, evaluate_model
from .model import DummyLLM
from .utils import load_jsonl

def run_demo():
    path = create_sample_dataset('data/sample_qa.jsonl', n=30)
    data = load_jsonl(path)
    model = train_fake_model(data)
    acc, stats = evaluate_model(model, data)
    print('Demo finished. Eval accuracy:', acc)
    return acc

if __name__ == '__main__':
    run_demo()
