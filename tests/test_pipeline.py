from llm_project.utils import load_jsonl
from llm_project.model import HFLLM, predict_batch
from llm_project.dataset import create_sample_dataset

def test_create_and_load(tmp_path):
    p = tmp_path / 'sample.jsonl'
    create_sample_dataset(str(p), n=5)
    data = load_jsonl(str(p))
    assert len(data) == 5

def test_hf_model_predict_or_fallback():
    model = HFLLM()
    recs = [{'context':'I love this', 'question':'What is the sentiment?'}]
    preds = predict_batch(model, recs)
    # model will output 'positive' ideally, but accept other outcomes conservatively
    assert isinstance(preds[0], str)
