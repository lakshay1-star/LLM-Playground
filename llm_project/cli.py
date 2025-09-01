"""Command-line interface for quick experiments."""
import argparse
from .dataset import create_sample_dataset
from .trainer import train_fake_model, evaluate_model
from .model import DummyLLM
from .utils import load_jsonl

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--create-data', action='store_true')
    parser.add_argument('--eval', action='store_true')
    args = parser.parse_args()
    if args.create_data:
        path = create_sample_dataset()
        print('Created sample dataset at', path)
    if args.eval:
        data = load_jsonl('data/sample_qa.jsonl')
        model = train_fake_model(data)
        acc, stats = evaluate_model(model, data)
        print('Eval acc:', acc, stats)

if __name__ == '__main__':
    main()
