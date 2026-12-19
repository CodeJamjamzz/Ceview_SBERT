"""Portable HTML reports with embedded figures and escaped result tables."""
import base64
import html
import io
from pathlib import Path

from matplotlib.figure import Figure
from sklearn.metrics import classification_report, multilabel_confusion_matrix

from .preprocessing import TOURISM_CATEGORIES


def table(rows):
    if not rows:
        return ""
    columns = list(rows[0])
    def cell(value):
        return html.escape(f"{value:.5f}" if isinstance(value, float) else str(value))
    return "<table><thead><tr>" + "".join(f"<th>{cell(c)}</th>" for c in columns) + "</tr></thead><tbody>" + "".join(
        "<tr>" + "".join(f"<td>{cell(row.get(c, ''))}</td>" for c in columns) + "</tr>" for row in rows
    ) + "</tbody></table>"


def figure_image(figure, description):
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", bbox_inches="tight", dpi=120)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f'<img alt="{html.escape(description)}" src="data:image/png;base64,{encoded}">'


def write_report(result, targets, probabilities, destination):
    config, history = result["config"], result["history"]
    thresholds = config.get("category_thresholds")
    predictions = probabilities > (config["threshold"] if thresholds is None else thresholds)
    per_class = classification_report(targets, predictions, target_names=TOURISM_CATEGORIES,
                                      output_dict=True, zero_division=0)
    rows = [{"category": category, "threshold": config["threshold"] if thresholds is None else thresholds[index],
             **per_class[category]} for index, category in enumerate(TOURISM_CATEGORIES)]
    figure = Figure(figsize=(12, 4))
    loss_ax, f1_ax = figure.subplots(1, 2)
    epochs = [row["epoch"] for row in history]
    loss_ax.plot(epochs, [row["train_loss"] for row in history], label="Training")
    loss_ax.plot(epochs, [row["val_loss"] for row in history], label="Validation")
    loss_ax.axvline(result["best_epoch"], color="gray", linestyle=":", label="Best epoch")
    loss_ax.set(xlabel="Epoch", ylabel="Training objective", title="Learning curves")
    loss_ax.legend()
    f1_ax.plot(epochs, [row["val_f1_macro"] for row in history], label="Validation macro F1")
    f1_ax.set(xlabel="Epoch", ylabel="F1", ylim=(0, 1), title="Validation performance")
    f1_ax.legend()
    matrices = multilabel_confusion_matrix(targets, predictions)
    confusion = Figure(figsize=(13, 6))
    for ax, matrix, category in zip(confusion.subplots(2, 4).flat, matrices, TOURISM_CATEGORIES):
        ax.imshow(matrix, cmap="Blues")
        ax.set(title=category, xlabel="Predicted", ylabel="Actual", xticks=[0, 1], yticks=[0, 1])
        ax.title.set_fontsize(9)
        for row in range(2):
            for col in range(2):
                ax.text(col, row, str(matrix[row, col]), ha="center", va="center", color="red")
    confusion.tight_layout()
    summary = {"architecture": config["architecture_type"], "seed": config["seed"],
               "best_epoch": result["best_epoch"], "seconds": result["seconds"], **result["metrics"]}
    run_url = result.get("wandb_url", "")
    link = f'<p>W&amp;B: <a href="{html.escape(run_url, quote=True)}">Training run</a></p>' if run_url.startswith("https://") else ""
    body = (
        "<h1>Training results</h1><p>SBERT tourism multilabel classification. "
        f"Checkpoint criterion: {html.escape(config.get('selection_metric', 'validation loss'))}. "
        "The test set was not evaluated.</p>"
        "<h2>Run summary</h2>" + table([summary]) + link +
        "<p>Subset accuracy requires every label to match. Final F1, precision, and recall use the saved decision thresholds. "
        "Fixed-threshold metrics use the global threshold before calibration. The F1 gap is training macro F1 minus validation macro F1. "
        "Undefined precision/recall/F1 values are reported as zero. Hamming loss is the fraction of incorrect labels. "
        "Final training metrics use the restored checkpoint in evaluation mode; epoch training loss includes dropout.</p>"
        "<h2>Configuration</h2>" + table([{"parameter": key, "value": value} for key, value in config.items()]) +
        "<h2>Learning curves</h2>" + figure_image(figure, "Training and validation loss, validation macro F1") +
        "<h2>Validation results by category</h2>" + table(rows) +
        "<h2>Business-weighted validation metrics</h2>" + table([result["validation_group_metrics"]] if "validation_group_metrics" in result else []) +
        "<h2>Validation confusion matrices</h2><p>0 = absent; 1 = present.</p>" + figure_image(confusion, "Per-category confusion matrices") +
        "<h2>Epoch history</h2>" + table(history)
    )
    Path(destination).write_text(
        '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">'
        '<title>SBERT training results</title><style>body{font:14px Arial,sans-serif;margin:24px;color:#17202a}'
        'table{border-collapse:collapse;display:block;overflow-x:auto;margin:16px 0}th,td{border:1px solid #ccd1d1;padding:8px;text-align:left}'
        'th{background:#eef2f7}img{max-width:100%;height:auto}h2{margin-top:28px}a{color:#175aab}</style></head><body>' + body + '</body></html>',
        encoding="utf-8",
    )
