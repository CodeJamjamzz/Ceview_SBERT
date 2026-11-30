"""Inference using the same two-input tokenization as training."""
import torch

from .preprocessing import TOURISM_CATEGORIES, tokenize_inputs

def predict_business(model, tokenizer, business_story, services, threshold=0.5):
    if isinstance(threshold, dict):
        threshold = [threshold[name] for name in TOURISM_CATEGORIES]
    threshold_tensor = torch.as_tensor(threshold, dtype=torch.float32)
    if threshold_tensor.ndim > 1 or torch.any(~torch.isfinite(threshold_tensor)) or torch.any((threshold_tensor < 0) | (threshold_tensor > 1)):
        raise ValueError("threshold must be a number or one value per category between 0 and 1")
    if threshold_tensor.ndim == 1 and len(threshold_tensor) != len(TOURISM_CATEGORIES):
        raise ValueError("per-category thresholds must match the number of categories")
    inputs = tokenize_inputs(tokenizer, business_story, services)
    device = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        output = model(**{key: value.to(device) for key, value in inputs.items()})
        probabilities = output.sigmoid() if model.outputs_logits else output
    scores = dict(zip(TOURISM_CATEGORIES, probabilities[0].cpu().tolist()))
    thresholds = threshold_tensor.repeat(len(TOURISM_CATEGORIES)) if threshold_tensor.ndim == 0 else threshold_tensor
    return {"scores": scores,
            "categories": [name for index, (name, score) in enumerate(scores.items())
                           if score > thresholds[index].item()]}
