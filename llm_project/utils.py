"""Utility functions for LLM project."""
import json
from typing import List, Dict

def load_jsonl(path: str) -> List[Dict]:
    """Load a small JSONL dataset."""
    data = []
    with open(path, 'r', encoding='utf-8') as fh:
        for line in fh:
            if line.strip():
                data.append(json.loads(line))
    return data

def save_jsonl(path: str, records: List[Dict]):
    with open(path, 'w', encoding='utf-8') as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + '\n')
