"""Multilabel evaluation shared by training and HTML reports."""
import torch
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, fbeta_score, hamming_loss, precision_score, recall_score


def collect_predictions(model, dataloader, criterion, device="cpu"):
    model.eval()
    total_loss = 0.0
    targets, probabilities = [], []
    with torch.no_grad():
        for batch in dataloader:
            labels = batch["labels"].to(device)
            inputs = {key: value.to(device) for key, value in batch.items() if key != "labels"}
            outputs = model(**inputs)
            total_loss += criterion(outputs, labels).item() * len(labels)
            probs = outputs.sigmoid() if getattr(model, "outputs_logits", False) else outputs
            targets.append(labels.cpu())
            probabilities.append(probs.cpu())
    if not targets:
        raise ValueError("Cannot evaluate an empty dataloader")
    return total_loss / sum(len(x) for x in targets), torch.cat(targets).numpy(), torch.cat(probabilities).numpy()


def classification_metrics(targets, probabilities, threshold=0.5):
    thresholds = np.asarray(threshold, dtype=float)
    if thresholds.ndim > 1 or np.any(~np.isfinite(thresholds)) or np.any((thresholds < 0) | (thresholds > 1)):
        raise ValueError("threshold must be a number or one value per category between 0 and 1")
    if thresholds.ndim == 1 and len(thresholds) != probabilities.shape[1]:
        raise ValueError("per-category thresholds must match the number of model outputs")
    predictions = probabilities > thresholds
    return {
        "subset_accuracy": float(accuracy_score(targets, predictions)),
        "f1_macro": float(f1_score(targets, predictions, average="macro", zero_division=0)),
        "f1_micro": float(f1_score(targets, predictions, average="micro", zero_division=0)),
        "precision_macro": float(precision_score(targets, predictions, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(targets, predictions, average="macro", zero_division=0)),
        "hamming_loss": float(hamming_loss(targets, predictions)),
    }


def optimize_class_thresholds(targets, probabilities, beta=1.0, candidates=None):
    """Tune one threshold per label on validation predictions using F-beta."""
    if beta <= 0:
        raise ValueError("threshold beta must be positive")
    candidates = np.asarray(candidates if candidates is not None else np.arange(0.05, 1.0, 0.05))
    if candidates.ndim != 1 or not len(candidates) or np.any((candidates < 0) | (candidates > 1)):
        raise ValueError("threshold candidates must contain values between 0 and 1")
    thresholds = []
    for category_index in range(probabilities.shape[1]):
        scores = []
        for candidate in candidates:
            predictions = probabilities[:, category_index] > candidate
            scores.append(fbeta_score(targets[:, category_index], predictions, beta=beta,
                                      zero_division=0))
        best_score = max(scores)
        tied = [candidate for candidate, score in zip(candidates, scores) if score == best_score]
        thresholds.append(min(tied, key=lambda value: (abs(value - 0.5), value)))
    return np.asarray(thresholds, dtype=float)


def evaluate_model(model, dataloader, criterion, device="cpu", threshold=0.5):
    loss, targets, probabilities = collect_predictions(model, dataloader, criterion, device)
    metrics = classification_metrics(targets, probabilities, threshold)
    return loss, metrics["subset_accuracy"], metrics["f1_macro"]
