"""Multilabel evaluation shared by training and HTML reports."""
import torch
from sklearn.metrics import accuracy_score, f1_score, hamming_loss, precision_score, recall_score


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
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1")
    predictions = probabilities > threshold
    return {
        "subset_accuracy": float(accuracy_score(targets, predictions)),
        "f1_macro": float(f1_score(targets, predictions, average="macro", zero_division=0)),
        "f1_micro": float(f1_score(targets, predictions, average="micro", zero_division=0)),
        "precision_macro": float(precision_score(targets, predictions, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(targets, predictions, average="macro", zero_division=0)),
        "hamming_loss": float(hamming_loss(targets, predictions)),
    }


def evaluate_model(model, dataloader, criterion, device="cpu", threshold=0.5):
    loss, targets, probabilities = collect_predictions(model, dataloader, criterion, device)
    metrics = classification_metrics(targets, probabilities, threshold)
    return loss, metrics["subset_accuracy"], metrics["f1_macro"]
