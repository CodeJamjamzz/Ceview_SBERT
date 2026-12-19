"""Train one architecture on Colab and save its checkpoint and report."""
import datetime
import gc
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
import wandb

from .evaluate import (collect_predictions, classification_metrics,
                       optimize_class_thresholds, unweighted_bce, development_diagnostics,
                       category_threshold_constraints, compare_threshold_calibration)
from .model import get_model
from .preprocessing import MODEL_NAME, TOURISM_CATEGORIES, TourismDataset, BusinessGroupSampler, business_groups, business_group, grouped_calibration_folds, _multilabel_group_split
from .report import write_report

ARCHITECTURES = {
    "A": "Linear(768,512) -> ReLU -> Dropout(0.1) -> Linear(512,8)",
    "B": "Linear(768,512) -> GELU -> Dropout(0.1) -> Linear(512,8) -> Sigmoid",
    "C": "Linear(768,512) -> GELU -> LayerNorm(512) -> Dropout(0.1) -> Linear(512,8) -> Sigmoid",
    "D": "Unfreeze last SBERT layer -> Linear(768,512) -> GELU -> LayerNorm(512) -> Dropout(0.1) -> Linear(512,8)",
    "E": "Unfreeze last 2 SBERT layers -> Linear(768,512) -> GELU -> LayerNorm(512) -> Dropout(0.1) -> Linear(512,8)",
    "F": "Frozen SBERT -> gated story/services fusion -> Linear(384,512) -> GELU -> LayerNorm(512) -> Dropout(0.1) -> Linear(512,8)",
}


class FocalLoss(nn.Module):
    def __init__(self, outputs_logits, gamma=2.0):
        super().__init__()
        if gamma < 0:
            raise ValueError("focal gamma must be nonnegative")
        self.outputs_logits = outputs_logits
        self.gamma = gamma

    def forward(self, outputs, targets):
        if self.outputs_logits:
            base_loss = nn.functional.binary_cross_entropy_with_logits(outputs, targets, reduction="none")
        else:
            base_loss = nn.functional.binary_cross_entropy(outputs, targets, reduction="none")
        return ((1.0 - torch.exp(-base_loss)) ** self.gamma * base_loss).mean()


class WeightedBCELoss(nn.Module):
    def __init__(self, outputs_logits, positive_weights, label_multipliers=None):
        super().__init__()
        self.outputs_logits = outputs_logits
        weights = torch.as_tensor(positive_weights, dtype=torch.float32)
        if (weights.shape != (len(TOURISM_CATEGORIES),)
                or not torch.isfinite(weights).all() or (weights <= 0).any()):
            raise ValueError("weighted_bce requires a positive finite weight for each category")
        self.register_buffer("positive_weights", weights)
        multipliers = torch.as_tensor(label_multipliers if label_multipliers is not None else [1.0] * len(weights), dtype=torch.float32)
        if multipliers.shape != weights.shape or not torch.isfinite(multipliers).all() or (multipliers <= 0).any():
            raise ValueError("Label multipliers must be positive finite weights for all categories")
        self.register_buffer("label_multipliers", multipliers / multipliers.mean())

    def forward(self, outputs, targets):
        if self.outputs_logits:
            loss = nn.functional.binary_cross_entropy_with_logits(
                outputs, targets, pos_weight=self.positive_weights, reduction="none"
            )
        else:
            weights = torch.where(targets == 1, self.positive_weights, 1.0)
            loss = nn.functional.binary_cross_entropy(outputs, targets, weight=weights, reduction="none")
        return (loss * self.label_multipliers).mean()


def category_weights(overrides, defaults):
    if overrides is None:
        return list(defaults)
    unknown = set(overrides) - set(TOURISM_CATEGORIES)
    if unknown or any(not np.isfinite(value) or value <= 0 for value in overrides.values()):
        raise ValueError("Category weights must use known labels and positive finite values")
    return [overrides.get(category, value) for category, value in zip(TOURISM_CATEGORIES, defaults)]


def training_positive_weights(dataset, cap=5.0, positive_weight_overrides=None, group_balanced=False):
    if not np.isfinite(cap) or cap < 1:
        raise ValueError("positive_weight_cap must be finite and at least 1")
    if isinstance(dataset, TourismDataset):
        records = dataset.data
        if group_balanced:
            records = [records[indices[0]] for indices in business_groups(records).values()]
        labels = [dataset.encode_labels(row["labels"]) for row in records]
    else:
        labels = [row["labels"] for row in dataset]
    positives = torch.stack(labels).sum(0).numpy()
    negatives = len(labels) - positives
    # Labels with no examples on one side receive neutral weights.
    ratios = np.divide(negatives, positives, out=np.ones_like(positives),
                       where=(positives > 0) & (negatives > 0))
    weights = np.clip(ratios, 1.0, cap).tolist()
    weights = category_weights(positive_weight_overrides, weights)

    return {
        "positive_weight_cap": cap,
        "training_label_counts": {
            category: {"positive": int(positive), "negative": int(negative),
                       "negative_to_positive_ratio": float(negative / positive) if positive else None,
                       "positive_weight": weight}
            for category, positive, negative, weight in zip(
                TOURISM_CATEGORIES, positives, negatives, weights
            )
        },
        "positive_weights": weights,
    }


def build_loss(model, loss_function="auto", focal_gamma=2.0, positive_weights=None, label_multipliers=None):
    if label_multipliers is not None and loss_function != "weighted_bce":
        raise ValueError("Label multipliers require weighted_bce")
    if loss_function == "focal":
        return FocalLoss(model.outputs_logits, focal_gamma)
    if loss_function == "weighted_bce":
        if positive_weights is None:
            raise ValueError("weighted_bce requires training-derived positive weights")
        return WeightedBCELoss(model.outputs_logits, positive_weights, label_multipliers)
    if loss_function not in ("auto", "bce"):
        raise ValueError("loss_function must be auto, bce, focal, or weighted_bce")
    return nn.BCEWithLogitsLoss() if model.outputs_logits else nn.BCELoss()


def _number_slug(value):
    return format(value, ".6g").replace("-", "m").replace(".", "p")


def _threshold_slug(mode, threshold, class_thresholds, beta):
    if mode == "global":
        return f"thr-global-{_number_slug(threshold)}"
    if mode == "per_category":
        values = "-".join(_number_slug(value) for value in class_thresholds)
        return f"thr-percat-{values}"
    return f"thr-auto-fbeta-{_number_slug(beta)}"


def build_run_name(architecture, seed, threshold_mode, threshold, class_thresholds,
                   threshold_beta, hidden_size, dropout, loss_function, experiment_id):
    threshold_part = _threshold_slug(
        threshold_mode, threshold, class_thresholds, threshold_beta
    )
    return (f"{architecture}_seed-{seed}_{threshold_part}_h-{hidden_size}_"
            f"drop-{_number_slug(dropout)}_loss-{loss_function}_{experiment_id}")


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def train_model(train_dataloader, val_dataloader, num_epochs=20, learning_rate=0.001,
                device="cpu", patience=5, architecture="B", seed=42,
                output_dir="saved_models", wandb_mode="online", wandb_entity=None,
                hidden_size=256, dropout=0.3, weight_decay=0.01, threshold=0.5,
                backbone_learning_rate=1e-5, threshold_mode="global",
                class_thresholds=None, threshold_beta=1.0, loss_function="auto",
                focal_gamma=2.0, selection_metric="val_f1_macro", positive_weight_cap=5.0,
                threshold_minimum_recall=0.0, threshold_minimum_precision=0.0,
                group_balanced=False, positive_weight_overrides=None, label_loss_multipliers=None,
                calibration_thresholds=None, export_predictions=True):
    if architecture not in ARCHITECTURES:
        raise ValueError("architecture must be A, B, C, D, E, or F")
    if num_epochs < 1 or patience < 1 or learning_rate <= 0 or backbone_learning_rate <= 0:
        raise ValueError("epochs, patience, and learning rate must be positive")
    if not len(train_dataloader) or not len(val_dataloader):
        raise ValueError("Training and validation loaders must be nonempty")
    if not np.isfinite(weight_decay) or weight_decay < 0 or not 0 <= threshold <= 1:
        raise ValueError("weight_decay must be nonnegative and threshold must be in [0, 1]")
    if threshold_mode not in ("global", "per_category", "optimize_macro_f1"):
        raise ValueError("threshold_mode must be global, per_category, or optimize_macro_f1")
    if not np.isfinite(threshold_beta) or threshold_beta <= 0:
        raise ValueError("threshold beta must be positive")
    recall_targets = category_threshold_constraints(threshold_minimum_recall)
    precision_targets = category_threshold_constraints(threshold_minimum_precision)
    if selection_metric not in ("val_loss", "val_f1_macro", "val_bce"):
        raise ValueError("selection_metric must be val_loss, val_bce, or val_f1_macro")
    if calibration_thresholds is not None:
        if threshold_mode != "optimize_macro_f1" or len(calibration_thresholds) != 8 or any(not 0 <= value <= 1 for value in calibration_thresholds):
            raise ValueError("Calibration requires automatic threshold mode and eight valid thresholds")
    if threshold_mode == "per_category":
        if class_thresholds is None or len(class_thresholds) != 8 or any(not 0 <= value <= 1 for value in class_thresholds):
            raise ValueError("per_category mode requires eight thresholds between 0 and 1")
    metric_threshold = class_thresholds if threshold_mode == "per_category" else threshold
    full_train_loader = train_dataloader
    if isinstance(train_dataloader.dataset, TourismDataset):
        full_train_loader = DataLoader(train_dataloader.dataset, batch_size=train_dataloader.batch_size, shuffle=False)
        if group_balanced:
            train_dataloader = DataLoader(train_dataloader.dataset, batch_size=train_dataloader.batch_size,
                                          sampler=BusinessGroupSampler(train_dataloader.dataset, seed))
    elif group_balanced:
        raise ValueError("Group-balanced training requires a TourismDataset")
    if loss_function != "weighted_bce" and (positive_weight_overrides or label_loss_multipliers):
        raise ValueError("Targeted weights require weighted_bce")
    multipliers = category_weights(label_loss_multipliers, [1.0] * len(TOURISM_CATEGORIES)) if label_loss_multipliers else None
    weight_config = (training_positive_weights(train_dataloader.dataset, positive_weight_cap,
                                               positive_weight_overrides, group_balanced)
                     if loss_function == "weighted_bce" else {})
    set_seed(seed)
    experiment_id = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_name = build_run_name(
        architecture, seed, threshold_mode, threshold, class_thresholds,
        threshold_beta, hidden_size, dropout, loss_function, experiment_id
    )
    run_dir = Path(output_dir) / run_name
    run_dir.mkdir(parents=True, exist_ok=False)
    model = get_model(architecture, hidden_size=hidden_size, dropout=dropout).to(device)
    criterion = build_loss(model, loss_function, focal_gamma,
                           weight_config.get("positive_weights"), multipliers).to(device)
    optimizer_class = torch.optim.AdamW if architecture in ("C", "D", "E", "F") else torch.optim.Adam
    if architecture in ("D", "E"):
        optimizer = optimizer_class([
            {"params": model.classifier.parameters(), "lr": learning_rate},
            {"params": (p for p in model.sbert.parameters() if p.requires_grad),
             "lr": backbone_learning_rate},
        ], weight_decay=weight_decay)
    else:
        optimizer = optimizer_class((p for p in model.parameters() if p.requires_grad),
                                    lr=learning_rate, weight_decay=weight_decay)
    config = {
        "architecture_type": architecture,
        "run_name": run_name,
        "architecture": ARCHITECTURES[architecture].replace("512", str(hidden_size)).replace("0.1", str(dropout)),
        "backbone": MODEL_NAME,
        "preprocessing": {"inputs": ["business_story", "services"],
                          "max_length": getattr(train_dataloader.dataset, "max_length", 128)},
        "label_order": list(TOURISM_CATEGORIES),
        "epochs": num_epochs, "learning_rate": learning_rate, "seed": seed,
        "device": str(device), "early_stopping_patience": patience,
        "optimizer": optimizer_class.__name__, "loss_function": criterion.__class__.__name__,
        "weight_decay": optimizer.param_groups[0]["weight_decay"],
        "hidden_size": hidden_size, "dropout": dropout,
        "backbone_learning_rate": backbone_learning_rate if architecture in ("D", "E") else None,
        "unfrozen_backbone_layers": model.unfrozen_backbone_layers,
        "threshold": threshold, "threshold_mode": threshold_mode,
        "category_thresholds": list(class_thresholds) if threshold_mode == "per_category" else None,
        "threshold_beta": threshold_beta,
        "threshold_minimum_recall": threshold_minimum_recall,
        "threshold_minimum_precision": threshold_minimum_precision,
        "group_balanced": group_balanced,
        "positive_weight_overrides": positive_weight_overrides,
        "label_loss_multipliers": multipliers,
        "effective_train_samples_per_epoch": len(train_dataloader.sampler),
        "threshold_comparison": "probability > threshold",
        "threshold_selection": ("grouped out-of-fold calibration" if calibration_thresholds is not None else
                                "validation F-beta optimization" if threshold_mode == "optimize_macro_f1" else "manual"),
        "selection_metric": selection_metric, "focal_gamma": focal_gamma,
        "loss_strategy": loss_function,
        **weight_config,
        "batch_size": train_dataloader.batch_size,
        "train_samples": len(train_dataloader.dataset), "validation_samples": len(val_dataloader.dataset),
        "parameters": sum(p.numel() for p in model.parameters()),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
    }
    run = wandb.init(project="CEVIEW_SBERT", entity=wandb_entity, mode=wandb_mode,
                     name=run_name, config=config)
    history, best_rank, stale, best_epoch = [], None, 0, 0
    started = time.perf_counter()
    try:
        for epoch in range(1, num_epochs + 1):
            model.train()
            loss_sum, count = 0.0, 0
            for batch in train_dataloader:
                labels = batch["labels"].to(device)
                inputs = {key: value.to(device) for key, value in batch.items() if key != "labels"}
                optimizer.zero_grad()
                loss = criterion(model(**inputs), labels)
                if not torch.isfinite(loss):
                    raise ValueError("Training loss became non-finite")
                loss.backward()
                optimizer.step()
                loss_sum += loss.item() * len(labels)
                count += len(labels)
            val_loss, targets, probabilities = collect_predictions(model, val_dataloader, criterion, device)
            val_metrics = classification_metrics(targets, probabilities, metric_threshold)
            val_acc, val_f1 = val_metrics["subset_accuracy"], val_metrics["f1_macro"]
            val_bce = unweighted_bce(targets, probabilities)
            if not np.isfinite(val_loss):
                raise ValueError("Validation loss became non-finite")
            row = {"epoch": epoch, "train_loss": loss_sum / count, "val_loss": val_loss,
                   "val_accuracy": val_acc, "val_f1_macro": val_f1, "val_bce": val_bce}
            history.append(row)
            run.log(row)
            print(f"{architecture} epoch {epoch}: train={row['train_loss']:.4f}, val={val_loss:.4f}, macro F1={val_f1:.4f}")
            rank = {"val_loss": (val_loss,), "val_bce": (val_bce, -val_f1),
                    "val_f1_macro": (-val_f1, val_loss)}[selection_metric]
            if best_rank is None or rank < best_rank:
                best_rank, best_epoch, stale = rank, epoch, 0
                torch.save(model.state_dict(), run_dir / "best_model.pth")
            else:
                stale += 1
                if stale >= patience:
                    break
        model.load_state_dict(torch.load(run_dir / "best_model.pth", map_location=device, weights_only=True))
        val_loss, targets, probabilities = collect_predictions(model, val_dataloader, criterion, device)
        fixed_metrics = classification_metrics(targets, probabilities, threshold)
        if threshold_mode == "optimize_macro_f1":
            metric_threshold = (np.asarray(calibration_thresholds) if calibration_thresholds is not None else optimize_class_thresholds(
                targets, probabilities, beta=threshold_beta,
                minimum_recall=threshold_minimum_recall, minimum_precision=threshold_minimum_precision,
            ))
            config["category_thresholds"] = metric_threshold.tolist()
        metrics = classification_metrics(targets, probabilities, metric_threshold)
        validation_bce = unweighted_bce(targets, probabilities)
        predicted = probabilities > np.asarray(metric_threshold)
        positives = targets.sum(axis=0)
        recall = np.divide((predicted * targets).sum(axis=0, dtype=np.float64), positives,
                           out=np.zeros_like(positives, dtype=np.float64), where=positives > 0)
        per_category = {
            category: {"recall": float(value), "support": int(support)}
            for category, value, support in zip(TOURISM_CATEGORIES, recall, positives)
        }
        train_loss, train_targets, train_probabilities = collect_predictions(
            model, full_train_loader, criterion, device
        )
        train_metrics = classification_metrics(train_targets, train_probabilities, metric_threshold)
        train_fixed = classification_metrics(train_targets, train_probabilities, threshold)
        result = {
            "experiment_id": experiment_id, "status": "completed", "decision": "pending",
            "model_type": "sbert", "trained_on": "colab", "config": config,
            "best_epoch": best_epoch, "seconds": time.perf_counter() - started,
            "metrics": {"val_loss": val_loss, "val_bce": float(validation_bce), **metrics,
                        "min_category_recall": float(recall.min()), "train_loss": train_loss,
                        "train_subset_accuracy": train_metrics["subset_accuracy"],
                        "train_f1_macro": train_metrics["f1_macro"],
                        "f1_gap": train_metrics["f1_macro"] - metrics["f1_macro"],
                        "fixed_threshold_val_f1_macro": fixed_metrics["f1_macro"],
                        "fixed_threshold_val_precision_macro": fixed_metrics["precision_macro"],
                        "fixed_threshold_val_recall_macro": fixed_metrics["recall_macro"],
                        "fixed_threshold_train_f1_macro": train_fixed["f1_macro"],
                        "fixed_threshold_f1_gap": train_fixed["f1_macro"] - fixed_metrics["f1_macro"]},
            "validation_category_recall": per_category,
            "history": history, "wandb_url": run.url or "", "run_directory": str(run_dir),
        }
        if export_predictions and isinstance(val_dataloader.dataset, TourismDataset):
            # Recollect in known dataset order to attach each score to its source row.
            ordered_val_loader = DataLoader(val_dataloader.dataset, batch_size=val_dataloader.batch_size, shuffle=False)
            _, ordered_targets, ordered_probabilities = collect_predictions(model, ordered_val_loader, criterion, device)
            diagnostics = development_diagnostics(val_dataloader.dataset, ordered_targets, ordered_probabilities,
                                                  metric_threshold, threshold)
            v2_thresholds = optimize_class_thresholds(ordered_targets, ordered_probabilities, minimum_recall=0.70)
            v3_thresholds = optimize_class_thresholds(
                ordered_targets, ordered_probabilities, minimum_recall={category: 0.88 if category == "Cultural & Heritage" else 0.85 if category == "Urban & City" else 0.75 for category in TOURISM_CATEGORIES},
                minimum_precision={"Urban & City": 0.85, "Cultural & Heritage": 0.90}, beta=threshold_beta)
            if threshold_mode == "optimize_macro_f1" and calibration_thresholds is None:
                result["v3_v4_threshold_comparison"] = compare_threshold_calibration(
                    ordered_targets, ordered_probabilities, v3_thresholds,
                    threshold_minimum_recall, threshold_minimum_precision, threshold_beta)
            result["v2_style_validation_metrics"] = classification_metrics(ordered_targets, ordered_probabilities, v2_thresholds)
            result["v2_style_category_thresholds"] = v2_thresholds.tolist()
            result["validation_group_metrics"] = diagnostics["group_metrics"]
            result["validation_group_count"] = diagnostics["group_count"]
            result["validation_category_metrics"] = {
                category: {key: value for key, value in values.items() if key != "precision_recall_curve"}
                for category, values in diagnostics["categories"].items()
            }
            for index, category in enumerate(TOURISM_CATEGORIES):
                values = result["validation_category_metrics"][category]
                for metric, constraint in (("recall", recall_targets), ("precision", precision_targets)):
                    floor = float(constraint[index])
                    values[f"{metric}_target"] = floor
                    values[f"{metric}_target_met"] = values[metric] >= floor
            (run_dir / "validation_predictions.json").write_text(json.dumps(diagnostics, indent=2), encoding="utf-8")
            train_diagnostics = development_diagnostics(full_train_loader.dataset, train_targets, train_probabilities,
                                                        metric_threshold, threshold)
            result["training_group_metrics"] = train_diagnostics["group_metrics"]
            (run_dir / "training_predictions.json").write_text(json.dumps(train_diagnostics, indent=2), encoding="utf-8")
        (run_dir / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        write_report(result, targets, probabilities, run_dir / f"{architecture}_report.html")
        experiments = Path(__file__).resolve().parents[1] / "experiments"
        experiments.mkdir(exist_ok=True)
        (experiments / "latest.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        run.summary.update({**result["metrics"], "threshold": threshold,
                            "category_thresholds": config["category_thresholds"]})
        model.experiment_result = result
        print(f"Report: {run_dir / (architecture + '_report.html')}")
        return model
    finally:
        run.finish()


def calibrate_grouped_thresholds(dataset, batch_size, fold_count, seed, training_settings,
                                 minimum_recall, minimum_precision, beta=1.0):
    """Fit on training-only groups and calibrate using predictions never used to fit or stop a fold."""
    records = dataset.data
    fold_keys = grouped_calibration_folds(records, fold_count, seed)
    pooled_targets, pooled_probabilities, fold_records = [], [], []
    for index, held_out in enumerate(fold_keys):
        remaining = {}
        for row in records:
            key = business_group(row)
            if key not in held_out:
                remaining.setdefault(key, []).append(row)
        fit_keys, stop_keys = _multilabel_group_split(remaining, seed=seed + index, attempts=300)
        fit_rows = [row for key in fit_keys for row in remaining[key]]
        stop_rows = [row for key in stop_keys for row in remaining[key]]
        held_rows = [row for row in records if business_group(row) in held_out]
        loaders = [DataLoader(TourismDataset(rows, max_length=dataset.max_length), batch_size=batch_size, shuffle=shuffle)
                   for rows, shuffle in ((fit_rows, True), (stop_rows, False), (held_rows, False))]
        model = train_model(loaders[0], loaders[1], seed=seed + index, threshold_mode="global",
                            threshold=0.5, export_predictions=False, **training_settings)
        criterion = build_loss(model, "bce").to(training_settings.get("device", "cpu"))
        _, targets, scores = collect_predictions(model, loaders[2], criterion, training_settings.get("device", "cpu"))
        pooled_targets.append(targets)
        pooled_probabilities.append(scores)
        fold_records.append({"fit_groups": sorted(fit_keys), "early_stopping_groups": sorted(stop_keys),
                             "calibration_groups": sorted(held_out), "rows": [row.get("row_id") for row in held_rows],
                             "targets": targets.tolist(), "scores": scores.tolist()})
        del model, criterion, loaders
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    targets = np.concatenate(pooled_targets)
    probabilities = np.concatenate(pooled_probabilities)
    thresholds = optimize_class_thresholds(targets, probabilities, beta=beta, candidates=np.arange(0.01, 1.0, 0.01),
                                          minimum_recall=minimum_recall, minimum_precision=minimum_precision)
    return {"thresholds": thresholds.tolist(), "folds": fold_records,
            "calibration_metrics": classification_metrics(targets, probabilities, thresholds)}
