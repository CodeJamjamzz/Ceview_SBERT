"""Train one architecture on Colab and save its checkpoint and report."""
import datetime
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
import wandb

from .evaluate import (collect_predictions, classification_metrics,
                       optimize_class_thresholds, unweighted_bce)
from .model import get_model
from .preprocessing import TOURISM_CATEGORIES, TourismDataset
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
    def __init__(self, outputs_logits, positive_weights):
        super().__init__()
        self.outputs_logits = outputs_logits
        weights = torch.as_tensor(positive_weights, dtype=torch.float32)
        if (weights.shape != (len(TOURISM_CATEGORIES),)
                or not torch.isfinite(weights).all() or (weights <= 0).any()):
            raise ValueError("weighted_bce requires a positive finite weight for each category")
        self.register_buffer("positive_weights", weights)

    def forward(self, outputs, targets):
        if self.outputs_logits:
            return nn.functional.binary_cross_entropy_with_logits(
                outputs, targets, pos_weight=self.positive_weights
            )
        weights = torch.where(targets == 1, self.positive_weights, 1.0)
        return nn.functional.binary_cross_entropy(outputs, targets, weight=weights)


def training_positive_weights(dataset, cap=5.0):
    if not np.isfinite(cap) or cap < 1:
        raise ValueError("positive_weight_cap must be finite and at least 1")
    if isinstance(dataset, TourismDataset):
        labels = [dataset.encode_labels(row["labels"]) for row in dataset.data]
    else:
        labels = [row["labels"] for row in dataset]
    positives = torch.stack(labels).sum(0).numpy()
    negatives = len(dataset) - positives
    # Labels with no examples on one side receive neutral weights.
    ratios = np.divide(negatives, positives, out=np.ones_like(positives),
                       where=(positives > 0) & (negatives > 0))
    weights = np.clip(ratios, 1.0, cap).tolist()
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


def build_loss(model, loss_function="auto", focal_gamma=2.0, positive_weights=None):
    if loss_function == "focal":
        return FocalLoss(model.outputs_logits, focal_gamma)
    if loss_function == "weighted_bce":
        if positive_weights is None:
            raise ValueError("weighted_bce requires training-derived positive weights")
        return WeightedBCELoss(model.outputs_logits, positive_weights)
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
                threshold_minimum_recall=0.0):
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
    if threshold_beta <= 0:
        raise ValueError("threshold beta must be positive")
    if not 0 <= threshold_minimum_recall <= 1:
        raise ValueError("threshold_minimum_recall must be in [0, 1]")
    if selection_metric not in ("val_loss", "val_f1_macro", "val_bce"):
        raise ValueError("selection_metric must be val_loss, val_bce, or val_f1_macro")
    if threshold_mode == "per_category":
        if class_thresholds is None or len(class_thresholds) != 8 or any(not 0 <= value <= 1 for value in class_thresholds):
            raise ValueError("per_category mode requires eight thresholds between 0 and 1")
    metric_threshold = class_thresholds if threshold_mode == "per_category" else threshold
    weight_config = (training_positive_weights(train_dataloader.dataset, positive_weight_cap)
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
                           weight_config.get("positive_weights")).to(device)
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
        "backbone": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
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
        "threshold_comparison": "probability > threshold",
        "threshold_selection": "validation F-beta optimization" if threshold_mode == "optimize_macro_f1" else "manual",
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
            metric_threshold = optimize_class_thresholds(
                targets, probabilities, beta=threshold_beta,
                minimum_recall=threshold_minimum_recall,
            )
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
            model, train_dataloader, criterion, device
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
