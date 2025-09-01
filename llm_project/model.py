"""Model wrappers using Hugging Face transformers pipeline.

This module provides a `HFLLM` class that uses `transformers.pipeline` for
a specified task (default: sentiment-analysis). It falls back to a
very small rule-based method if transformers cannot be imported or a model
cannot be downloaded (useful for offline safety).
"""
from typing import List, Dict
import logging

logger = logging.getLogger(__name__)

try:
    from transformers import pipeline, Pipeline
    _HAS_TRANSFORMERS = True
except Exception as e:
    pipeline = None  # type: ignore
    Pipeline = object  # type: ignore
    _HAS_TRANSFORMERS = False
    logger.warning("transformers not available: %s", e)

class HFLLM:
    """Wrapper around Hugging Face pipeline for simple tasks like sentiment."""
    def __init__(self, task: str = 'sentiment-analysis', model: str = 'distilbert-base-uncased-finetuned-sst-2-english'):
        self.task = task
        self.model_name = model
        self.pipeline = None
        if _HAS_TRANSFORMERS:
            try:
                # This will download the model the first time it's run.
                self.pipeline = pipeline(task, model=model)
            except Exception as e:
                logger.warning('Could not initialize transformers pipeline: %s', e)
                self.pipeline = None

    def generate(self, prompt: str, max_tokens: int = 64) -> str:
        """For sentiment-analysis task, returns label like POSITIVE/NEGATIVE or a best-effort reply."""
        if self.pipeline is not None:
            try:
                out = self.pipeline(prompt, truncation=True)
                # pipeline returns a list of dicts
                if isinstance(out, list) and len(out) > 0 and 'label' in out[0]:
                    return out[0]['label'].lower()
                # fallback to string conversion
                return str(out)
            except Exception as e:
                logger.warning('Pipeline call failed: %s', e)
        # Fallback rule-based heuristic if transformers unavailable or pipeline failed
        txt = prompt.lower()
        if 'love' in txt or 'great' in txt or 'excellent' in txt:
            return 'positive'
        if 'terrible' in txt or 'bad' in txt or 'awful' in txt:
            return 'negative'
        return 'neutral'

def predict_batch(model: HFLLM, records: List[Dict]) -> List[str]:
    return [model.generate((r.get('context','') + ' ' + r.get('question','')).strip()) for r in records]
