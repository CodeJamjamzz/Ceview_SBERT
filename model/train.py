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

from .evaluate import evaluate_model, collect_predictions, classification_metrics
from .model import get_model
from .report import write_report

ARCHITECTURES = {
    "A": "Linear(768,512) -> ReLU -> Dropout(0.1) -> Linear(512,8)",
    "B": "Linear(768,512) -> GELU -> Dropout(0.1) -> Linear(512,8) -> Sigmoid",
    "C": "Linear(768,512) -> GELU -> LayerNorm(512) -> Dropout(0.1) -> Linear(512,8) -> Sigmoid",
}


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
                hidden_size=256, dropout=0.3, weight_decay=0.01, threshold=0.5):
    if architecture not in ARCHITECTURES:
        raise ValueError("architecture must be A, B, or C")
    if num_epochs < 1 or patience < 1 or learning_rate <= 0:
        raise ValueError("epochs, patience, and learning rate must be positive")
    if not len(train_dataloader) or not len(val_dataloader):
        raise ValueError("Training and validation loaders must be nonempty")
    if not np.isfinite(weight_decay) or weight_decay < 0 or not 0 <= threshold <= 1:
        raise ValueError("weight_decay must be nonnegative and threshold must be in [0, 1]")
    set_seed(seed)
    experiment_id = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir = Path(output_dir) / f"{architecture}_seed{seed}_{experiment_id}"
    run_dir.mkdir(parents=True, exist_ok=False)
    model = get_model(architecture, hidden_size=hidden_size, dropout=dropout).to(device)
    criterion = nn.BCEWithLogitsLoss() if architecture == "A" else nn.BCELoss()
    optimizer_class = torch.optim.AdamW if architecture == "C" else torch.optim.Adam
    optimizer = optimizer_class((p for p in model.parameters() if p.requires_grad), lr=learning_rate, weight_decay=weight_decay)
    config = {
        "architecture_type": architecture,
        "architecture": "Frozen SBERT -> concatenate two mean-pooled embeddings -> " + ARCHITECTURES[architecture].replace("512", str(hidden_size)).replace("0.1", str(dropout)),
        "backbone": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        "epochs": num_epochs, "learning_rate": learning_rate, "seed": seed,
        "device": str(device), "early_stopping_patience": patience,
        "optimizer": optimizer_class.__name__, "loss_function": criterion.__class__.__name__,
        "weight_decay": optimizer.param_groups[0]["weight_decay"],
        "hidden_size": hidden_size, "dropout": dropout,
        "threshold": threshold, "threshold_mode": "global",
        "threshold_comparison": "probability > threshold",
        "threshold_selection": "manual; no automatic tuning",
        "batch_size": train_dataloader.batch_size,
        "train_samples": len(train_dataloader.dataset), "validation_samples": len(val_dataloader.dataset),
        "parameters": sum(p.numel() for p in model.parameters()),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
    }
    run = wandb.init(project="CEVIEW_SBERT", entity=wandb_entity, mode=wandb_mode,
                     name=f"{architecture}-seed{seed}-{experiment_id}", config=config)
    history, best_loss, stale, best_epoch = [], float("inf"), 0, 0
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
            val_loss, val_acc, val_f1 = evaluate_model(model, val_dataloader, criterion, device, threshold)
            if not np.isfinite(val_loss):
                raise ValueError("Validation loss became non-finite")
            row = {"epoch": epoch, "train_loss": loss_sum / count, "val_loss": val_loss,
                   "val_accuracy": val_acc, "val_f1_macro": val_f1}
            history.append(row)
            run.log(row)
            print(f"{architecture} epoch {epoch}: train={row['train_loss']:.4f}, val={val_loss:.4f}, macro F1={val_f1:.4f}")
            if val_loss < best_loss:
                best_loss, best_epoch, stale = val_loss, epoch, 0
                torch.save(model.state_dict(), run_dir / "best_model.pth")
            else:
                stale += 1
                if stale >= patience:
                    break
        model.load_state_dict(torch.load(run_dir / "best_model.pth", map_location=device, weights_only=True))
        val_loss, targets, probabilities = collect_predictions(model, val_dataloader, criterion, device)
        metrics = classification_metrics(targets, probabilities, threshold)
        train_loss, train_acc, train_f1 = evaluate_model(model, train_dataloader, criterion, device, threshold)
        result = {
            "experiment_id": experiment_id, "status": "completed", "decision": "pending",
            "model_type": "sbert", "trained_on": "colab", "config": config,
            "best_epoch": best_epoch, "seconds": time.perf_counter() - started,
            "metrics": {"val_loss": val_loss, **metrics, "train_loss": train_loss,
                        "train_subset_accuracy": train_acc, "train_f1_macro": train_f1},
            "history": history, "wandb_url": run.url or "", "run_directory": str(run_dir),
        }
        (run_dir / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        write_report(result, targets, probabilities, run_dir / f"{architecture}_report.html")
        experiments = Path(__file__).resolve().parents[1] / "experiments"
        experiments.mkdir(exist_ok=True)
        (experiments / "latest.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        run.summary.update({**result["metrics"], "threshold": threshold})
        model.experiment_result = result
        print(f"Report: {run_dir / (architecture + '_report.html')}")
        return model
    finally:
        run.finish()
