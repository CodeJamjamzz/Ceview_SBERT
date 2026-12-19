"""Multilabel evaluation shared by training and HTML reports."""
import torch
import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score, fbeta_score,
                             hamming_loss, multilabel_confusion_matrix, precision_recall_curve,
                             precision_score, recall_score)

from .preprocessing import TOURISM_CATEGORIES, business_group, business_groups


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


def classification_metrics(targets, probabilities, threshold=0.5, sample_weight=None):
    thresholds = np.asarray(threshold, dtype=float)
    if thresholds.ndim > 1 or np.any(~np.isfinite(thresholds)) or np.any((thresholds < 0) | (thresholds > 1)):
        raise ValueError("threshold must be a number or one value per category between 0 and 1")
    if thresholds.ndim == 1 and len(thresholds) != probabilities.shape[1]:
        raise ValueError("per-category thresholds must match the number of model outputs")
    predictions = probabilities > thresholds
    return {
        "subset_accuracy": float(accuracy_score(targets, predictions, sample_weight=sample_weight)),
        "f1_macro": float(f1_score(targets, predictions, average="macro", zero_division=0, sample_weight=sample_weight)),
        "f1_micro": float(f1_score(targets, predictions, average="micro", zero_division=0, sample_weight=sample_weight)),
        "precision_macro": float(precision_score(targets, predictions, average="macro", zero_division=0, sample_weight=sample_weight)),
        "recall_macro": float(recall_score(targets, predictions, average="macro", zero_division=0, sample_weight=sample_weight)),
        "hamming_loss": float(hamming_loss(targets, predictions, sample_weight=sample_weight)),
    }


def unweighted_bce(targets, probabilities):
    clipped = np.clip(probabilities.astype(np.float64), 1e-7, 1 - 1e-7)
    return float(-np.mean(targets * np.log(clipped) + (1 - targets) * np.log1p(-clipped)))


def category_threshold_constraints(values, category_count=len(TOURISM_CATEGORIES)):
    if isinstance(values, dict):
        if set(values) - set(TOURISM_CATEGORIES):
            raise ValueError("Unknown threshold constraint category")
        values = [values.get(category, 0.0) for category in TOURISM_CATEGORIES]
    values = np.broadcast_to(np.asarray(values, dtype=float), (category_count,))
    if np.any(~np.isfinite(values) | (values < 0) | (values > 1)):
        raise ValueError("Threshold constraints must be in [0, 1]")
    return values


def optimize_class_thresholds(targets, probabilities, beta=1.0, candidates=None,
                              minimum_recall=0.0, minimum_precision=0.0):
    """Tune one threshold per label on validation predictions using F-beta."""
    if not np.isfinite(beta) or beta <= 0:
        raise ValueError("threshold beta must be positive")
    recall_floors = category_threshold_constraints(minimum_recall, probabilities.shape[1])
    precision_floors = category_threshold_constraints(minimum_precision, probabilities.shape[1])
    candidates = np.asarray(candidates if candidates is not None else np.arange(0.05, 1.0, 0.05))
    if candidates.ndim != 1 or not len(candidates) or np.any(~np.isfinite(candidates) | (candidates < 0) | (candidates > 1)):
        raise ValueError("threshold candidates must contain values between 0 and 1")
    thresholds = []
    for category_index in range(probabilities.shape[1]):
        scores, recalls, precisions = [], [], []
        labels = targets[:, category_index]
        for candidate in candidates:
            predictions = probabilities[:, category_index] > candidate
            scores.append(fbeta_score(labels, predictions, beta=beta,
                                      zero_division=0))
            recalls.append(recall_score(labels, predictions, zero_division=0))
            precisions.append(precision_score(labels, predictions, zero_division=0))
        recall_eligible = [i for i, recall in enumerate(recalls) if recall >= recall_floors[category_index]]
        eligible = [i for i in recall_eligible if precisions[i] >= precision_floors[category_index]]
        if not eligible:
            eligible = recall_eligible
        if not eligible:
            eligible = [i for i, recall in enumerate(recalls) if recall == max(recalls)]
        best_score = max(scores[i] for i in eligible)
        tied = [candidates[i] for i in eligible if scores[i] == best_score]
        thresholds.append(min(tied, key=lambda value: (abs(value - 0.5), value)))
    return np.asarray(thresholds, dtype=float)


def compare_threshold_calibration(targets, probabilities, original_thresholds,
                                  minimum_recall, minimum_precision, beta=1.0):
    """Compare saved decisions with revised constraints on identical development scores."""
    targets = np.asarray(targets)
    probabilities = np.asarray(probabilities)
    revised = optimize_class_thresholds(targets, probabilities, beta=beta,
                                        minimum_recall=minimum_recall, minimum_precision=minimum_precision)
    recall_floors = category_threshold_constraints(minimum_recall)
    precision_floors = category_threshold_constraints(minimum_precision)
    comparison = {}
    for name, thresholds in (("original", original_thresholds), ("revised", revised)):
        thresholds = np.broadcast_to(np.asarray(thresholds, dtype=float), (len(TOURISM_CATEGORIES),))
        predictions = probabilities > thresholds
        categories = {}
        for index, (category, matrix) in enumerate(zip(TOURISM_CATEGORIES, multilabel_confusion_matrix(targets, predictions))):
            tn, fp, fn, tp = map(int, matrix.ravel())
            precision = tp / (tp + fp) if tp + fp else 0.0
            recall = tp / (tp + fn) if tp + fn else 0.0
            categories[category] = {
                "threshold": float(thresholds[index]), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                "precision": precision, "recall": recall,
                "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
                "precision_target_met": bool(precision >= precision_floors[index]),
                "recall_target_met": bool(recall >= recall_floors[index]),
            }
        comparison[name] = {"metrics": classification_metrics(targets, probabilities, thresholds),
                            "categories": categories, "thresholds": thresholds.tolist()}
    return comparison


def evaluate_model(model, dataloader, criterion, device="cpu", threshold=0.5):
    loss, targets, probabilities = collect_predictions(model, dataloader, criterion, device)
    metrics = classification_metrics(targets, probabilities, threshold)
    return loss, metrics["subset_accuracy"], metrics["f1_macro"]


def development_diagnostics(dataset, targets, probabilities, thresholds, fixed_threshold=0.5):
    """Evaluate ordered full-split predictions and retain evidence for error review."""
    thresholds = np.broadcast_to(np.asarray(thresholds), (len(TOURISM_CATEGORIES),))
    predictions = probabilities > thresholds
    groups = business_groups(dataset.data)
    sample_weights = np.array([1 / len(groups[business_group(row)]) for row in dataset.data])
    rows = []
    for index, row in enumerate(dataset.data):
        lengths = {field: len(dataset.tokenizer(row[field], truncation=False)["input_ids"])
                   for field in ("business_story", "services")}
        rows.append({"row_id": row.get("row_id", index), "business_name": row["business_name"],
                     "business_group": business_group(row), "true_labels": targets[index].tolist(),
                     "scores": probabilities[index].tolist(), "thresholds": thresholds.tolist(),
                     "predicted_labels": predictions[index].astype(int).tolist(),
                     "token_lengths": lengths,
                     "truncated": {field: length > dataset.max_length for field, length in lengths.items()}})
    matrices = multilabel_confusion_matrix(targets, predictions)
    categories = {}
    for index, category in enumerate(TOURISM_CATEGORIES):
        tn, fp, fn, tp = matrices[index].ravel()
        labels = targets[:, index]
        positives = [row for row, label in zip(rows, labels) if label]
        precision, recall, curve_thresholds = precision_recall_curve(labels, probabilities[:, index])
        categories[category] = {
            "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
            "support": int(tp + fn), "precision": float(precision_score(labels, predictions[:, index], zero_division=0)),
            "recall": float(recall_score(labels, predictions[:, index], zero_division=0)),
            "f1": float(f1_score(labels, predictions[:, index], zero_division=0)),
            "average_precision": float(average_precision_score(labels, probabilities[:, index])) if labels.any() else 0.0,
            "precision_recall_curve": {"precision": precision.tolist(), "recall": recall.tolist(), "thresholds": curve_thresholds.tolist()},
            "truncated_positive_fraction": {field: sum(row["truncated"][field] for row in positives) / len(positives) if positives else 0.0
                                            for field in ("business_story", "services")},
        }
    primary = [indices[0] for indices in groups.values()]
    shorter_variants = [index for indices in groups.values() for index in indices[1:]
                        if rows[index]["token_lengths"]["business_story"] < rows[indices[0]]["token_lengths"]["business_story"]]
    return {"categories": categories, "group_count": len(groups),
            "group_metrics": classification_metrics(targets, probabilities, thresholds, sample_weights),
            "group_fixed_metrics": classification_metrics(targets, probabilities, fixed_threshold, sample_weights),
            "first_description_metrics": classification_metrics(targets[primary], probabilities[primary], thresholds),
            "first_description_count": len(primary),
            "shorter_variant_metrics": (classification_metrics(targets[shorter_variants], probabilities[shorter_variants], thresholds)
                                        if shorter_variants else None),
            "shorter_variant_count": len(shorter_variants), "rows": rows}
