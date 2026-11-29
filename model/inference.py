"""Inference using the same two-input tokenization as training."""
import torch

from .preprocessing import TOURISM_CATEGORIES, tokenize_inputs

def predict_business(model, tokenizer, business_story, services, threshold=0.5):
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1")
    inputs = tokenize_inputs(tokenizer, business_story, services)
    device = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        output = model(**{key: value.to(device) for key, value in inputs.items()})
        probabilities = output.sigmoid() if model.outputs_logits else output
    scores = dict(zip(TOURISM_CATEGORIES, probabilities[0].cpu().tolist()))
    return {"scores": scores,
            "categories": [name for name, score in scores.items() if score > threshold]}
