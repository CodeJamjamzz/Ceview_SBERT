# Machine Learning Experimentation Methodology

This document serves as a detailed record of the specific engineering practices, workflows, and optimization techniques we employed while training the Ceview SBERT multi-class classifier. Our goal was to ensure that the entire training pipeline adhered to industry-level standards for data science and machine learning.

## 1. The Experimentation Workflow (Avoiding Data Leakage)
To ensure our model is scientifically robust and will perform well in the real world, we strictly follow the standard ML engineering workflow:

1. **The "Wide Net" Phase**: We run multiple experiments with different configurations (changing optimizers, learning rates, layer architectures). During this phase, we **only** evaluate the model against the 10% Validation Set. 
2. **Selecting the Champion**: We compare the experiments in Weights & Biases (W&B) and select the single "Champion Model" based entirely on the lowest `val_loss` and highest `val_f1_macro`. 
3. **The Final Test**: Only after the Champion Model is selected do we evaluate it against the completely unseen held-out test set. We calculate the `test_loss` and test metrics **exactly once**. The test set does not participate in training, threshold tuning, checkpointing, hyperparameter selection, or champion selection.

## 2. Training Optimization & Guardrail Techniques
During our experimentation, we explored and implemented several advanced techniques to squeeze the best performance out of the model while protecting it from overfitting:

* **Model Checkpointing (Callback)**: We do not simply save the model at the final epoch. We implemented a callback mechanism that actively tracks `val_loss` during training. If the model achieves a new lowest `val_loss`, it instantly saves those specific weights (`best_model.pth`). If the model starts to overfit in later epochs, we still retain the absolute best version of the brain.
* **Early Stopping (Patience)**: Instead of blindly forcing the model to train for all 20 epochs, the model constantly monitors the validation loss. If the `val_loss` fails to improve for 5 consecutive epochs, the training halts early. This saves significant GPU computing power and prevents catastrophic overfitting.
* **Learning Rate Schedulers (`ReduceLROnPlateau`)**: We explored using a scheduler to dynamically adjust the learning rate. If the `val_loss` stops improving (plateaus) for 2 epochs, the scheduler cuts the learning rate in half. This prevents the model from taking steps that are too large and bouncing out of the optimal minimum.
* **Advanced Optimizers**: We experimented with swapping the standard `Adam` optimizer for `AdamW` (Adam with decoupled Weight Decay) to provide better regularization and prevent the model from overfitting on our small dataset.

## 3. Data Integrity & Stratification
Our dataset contains 1,095 rows, including 8 excluded duplicates. To handle its multilabel imbalance without artificially injecting synthetic data:
* **CSV assignments and grouped multilabel validation split**: Keep rows marked `Testing` held out. For legacy files, group normalized business names and evaluate all category labels when selecting 10% of development business groups for validation. The deterministic search minimizes per-label prevalence differences and prioritizes validation coverage for labels with enough support. It targets proportional representation, not identical category counts, because multilabel overlap and indivisible business groups make exact equality impossible. Reject business names assigned to both pools and preserve explicit CSV assignments exactly.
* **Macro F1 Evaluation**: Instead of relying purely on standard "Accuracy" (which can be easily tricked by class imbalances), we evaluate our models using the `Macro F1 Score`. This metric treats every class equally, forcing the model to perform well on minority classes to achieve a high score.

## 4. Reproducibility and Random Seeds
Deep learning can vary because of initialization, data order, dropout, hardware, and nondeterministic operations. `set_seed` controls Python, NumPy, PyTorch, and loader randomness where supported, but a fixed seed does not guarantee identical results across all hardware and software.
* Run each candidate with 3 to 5 seeds and compare its mean and variability, rather than declaring a winner from one favorable run.
* Use the same seed set and split for fair architecture comparisons. `MODEL_OVERRIDES` permits architecture-specific seeds only when intentionally documented.
* Rank individual runs using validation macro F1 and validation loss, then confirm that the selected configuration remains competitive across seeds.

## 5. Observability and Code Parity
To ensure a smooth transition between local development and cloud training:
* **Weights & Biases (W&B) Tracking**: We integrated industry-standard MLOps observability. Every run streams its loss curves, hardware utilization, and hyperparameters live to a cloud dashboard. This allows us to visually compare 5-10 different attempts side-by-side to easily pick the champion model.
* **Environment Parity (Absolute Paths)**: We structured the codebase to be entirely decoupled. Using `os.path.abspath`, our scripts dynamically resolve their file paths. This means the exact same code runs flawlessly whether it is executed in a local Windows IDE or inside a Linux-based Google Colab notebook, completely eliminating "file not found" errors during cloud deployment.

## 6. Architecture and Fine-Tuning Status
* Architectures A, B, and C remain unchanged and keep `paraphrase-multilingual-MiniLM-L12-v2` frozen for reproducible comparison with previous runs.
* Architecture D fine-tunes the final SBERT transformer layer. Architecture E fine-tunes the final two layers.
* Architecture F keeps SBERT frozen and learns a gate that combines story and services embeddings before classification.
* D and E use a `1e-5` backbone learning rate, a separately configurable classifier learning rate, and a GELU, LayerNorm, Dropout head that returns logits for `BCEWithLogitsLoss`.
* The Colab grid can compare hidden sizes 128, 256, and 512 with dropout 0.3, 0.4, and 0.5. Select candidates using validation results; these options do not imply measured improvement until experiments are completed.

## 7. Threshold and Champion Policy
* Tune per-category thresholds only on validation predictions. Store them with the checkpoint and reuse them unchanged for test and production inference.
* Use F-beta with beta 1 for balanced macro F1, beta below 1 when false positives cost more, or beta above 1 when false negatives cost more.
* Select the champion by highest validation macro F1, breaking ties with lower validation loss. Evaluate only that accepted champion once on the held-out test set.
