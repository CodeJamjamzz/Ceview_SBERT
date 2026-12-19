# Machine Learning Experimentation Methodology

This document serves as a detailed record of the specific engineering practices, workflows, and optimization techniques we employed while training the Ceview SBERT multi-class classifier. Our goal was to ensure that the entire training pipeline adhered to industry-level standards for data science and machine learning.

## Current version 2 experimentation protocol

The revised training dataset contains 1,093 training, 121 validation, 158 reserved test and 8 excluded duplicate records. The version 2 staged experiment compares D, E and F, including the effects of partial fine-tuning, classifier capacity, dropout, weight decay, early stopping, weighted BCE and focal loss. It evaluates the matched loss controls, samples additional configurations with seed 42, and tunes individual category thresholds on validation predictions after checkpoint restoration.

The recommended extended session uses 20 trials per architecture (60 screening runs) and up to three finalists evaluated across seeds 42, 123 and 2026 (up to six additional runs). The promotion requirements are minimum per-category recall of 70%, macro precision of 90%, and a training-validation macro F1 gap of at most five percentage points. To select a champion, the configuration must satisfy these requirements on every finalist seed and achieve mean validation macro F1 of at least 88%. Rank qualifying configurations by mean validation macro F1, then mean unweighted validation BCE. Use the saved champion checkpoint and thresholds for the optional final test.

See [the training guide](training.md#recommended-colab-configuration-version-2) for the complete input reference and [version 2 experiment procedure](training.md#version-2-experiment-procedure) for the implemented execution and reporting details. These sections describe the current notebook. The earlier methodology and original improvement plan below document the development history, including proposals that were superseded or have yet to be implemented.

## Version 2 experiment results and research interpretation

### Experimental setup and rationale

The December 18, 2026 experiment completed 66 training runs in Google Colab. The screening phase evaluated 20 configurations each for architectures D, E and F with seed 42. All three selected finalists used architecture E, with two further runs per configuration using seeds 123 and 2026. The uploaded dataset fingerprint matched the repository's revised CSV (`43b68e15370c821890a8404265ebac1ea2aadcb93a61161bcf684e8d8690c5bc`). Each candidate used the same 1,093 training and 121 validation records. The 158 reserved test records remained outside model training, checkpoint selection and threshold optimization.

The model uses two separate multilingual SBERT embeddings for the business story and its products or services. This representation allows the classifier to use both contextual business descriptions and specific offerings when predicting the eight supported labels. Comparing D, E and F tests how the amount of backbone fine-tuning and the method of combining embeddings affect performance on the same development split. A smaller classifier head, increased dropout, stronger weight decay and early stopping aim to limit memorization. Separate backbone and classifier learning rates allow the classifier to adapt while limiting changes to pretrained language representations. Weighted BCE and focal loss address unequal label representation or difficult predictions, while independent category thresholds allow the precision and recall balance to reflect the behavior of each label.

Checkpoint selection uses validation macro F1 at a global threshold of 0.5 or unweighted validation BCE, depending on the experiment configuration. After restoring the best checkpoint, the notebook searches thresholds from 0.05 to 0.95 in increments of 0.05 for each label. It maximizes validation F-beta (beta 1 in this session) among thresholds satisfying the recall constraint whenever feasible. It then uses the same saved thresholds to compute training and validation classification metrics. Each finalist repeats this procedure independently across three seeds. This measures sensitivity to training randomness while maintaining a consistent validation population. The final held-out test provides independent evidence of generalization after the configuration and thresholds are locked.

### Leading finalist configuration

The highest-ranked configuration by mean validation macro F1 used the following settings.

| Parameter | Value | Purpose |
| --- | --- | --- |
| Architecture | E | Fine-tune the last two SBERT transformer layers. |
| Classifier hidden size | 128 | Limit classifier capacity. |
| Dropout | 0.60 | Regularize hidden activations during training. |
| Weight decay | 0.05 | Regularize model weights with AdamW. |
| Classifier learning rate | 0.0001 | Use smaller classifier parameter updates. |
| SBERT learning rate | 0.00002 | Fine-tune the pretrained representation with a separate learning rate. |
| Batch size | 16 | Define the number of training examples in each optimizer update. |
| Early-stopping patience | 3 | Stop after three consecutive epochs without a checkpoint improvement. |
| Loss | Weighted BCE | Increase the contribution of positive examples according to training label frequencies. |
| Positive weight cap | 2.0 | Limit the strength of label reweighting. |
| Checkpoint criterion | `val_f1_macro` | Select the checkpoint using fixed-threshold validation macro F1. |

The three finalists achieved the following aggregate results. Macro F1 and validation BCE are means across seeds. Minimum recall and precision represent the worst observed seed, and the F1 gap represents the maximum observed seed.

| Finalist | Mean macro F1 | Minimum category recall | Minimum macro precision | Maximum F1 gap | F1 standard deviation | Mean validation BCE | Eligible |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| E, weighted BCE, 128 units, cap 2 | 91.07% | 72.73% | 91.87% | 5.48 pp | 0.16 pp | 0.16613 | No |
| E, weighted BCE, 256 units, cap 5 | 89.99% | 72.73% | 88.87% | 2.15 pp | 1.21 pp | 0.18294 | No |
| E, BCE, 256 units | 89.56% | 72.73% | 89.46% | 5.02 pp | 0.60 pp | 0.14910 | No |

The first configuration ranked highest by mean validation macro F1. Its results across individual seeds were as follows.

| Seed | Training macro F1 | Validation macro F1 | Validation macro precision | Minimum category recall | F1 gap | Fixed-threshold validation macro F1 | Fixed-threshold F1 gap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 93.52% | 90.99% | 94.64% | 72.73% | 2.53 pp | 87.50% | 6.46 pp |
| 123 | 96.77% | 91.29% | 91.87% | 77.27% | 5.48 pp | 88.57% | 8.76 pp |
| 2026 | 95.20% | 90.92% | 93.67% | 72.73% | 4.28 pp | 89.00% | 7.67 pp |

The mean fixed-threshold validation macro F1 was 88.36%, increasing to 91.07% after per-category threshold optimization, a difference of 2.71 percentage points. The fixed-threshold F1 gaps indicate that the learned classifier still has a generalization gap before threshold adjustment. Urban & City had the lowest recall for the leading configuration across all three seeds, with 16 of 22 positives recalled for seeds 42 and 2026 and 17 of 22 for seed 123.

### Comparison with the earlier Model E baseline

| Metric | Previously reported baseline | Leading version 2 finalist | Observed difference |
| --- | ---: | ---: | ---: |
| Validation macro F1 | 85.27% | 91.07% | +5.80 pp |
| Training-validation macro F1 gap | 8.60 pp | 5.48 pp | -3.12 pp |
| Minimum category recall | 55.56% | 72.73% | +17.17 pp |

The reported results indicate stronger validation classification performance, better recognition of the least accurately recalled category, and a smaller observed F1 gap after threshold tuning. The earlier baseline used a different dataset revision, while the version 2 figures aggregate three seeds. The comparison therefore reflects the combined dataset and training changes. Estimating the independent contribution of each change would require matched experiments on the same split and evaluation protocol. The revised model's performance on unseen test examples remains unmeasured in this session.

### Champion selection outcome

The experiment recorded `no_eligible_champion`. The leading finalist satisfied the original mean macro F1, minimum recall and macro precision requirements, but its seed 123 F1 gap was 5.4846 percentage points, exceeding the five-point limit by approximately 0.48 percentage points. The second configuration failed the macro precision requirement. The third configuration failed the macro precision and maximum F1-gap requirements. The optional final-test cell requires an eligible champion's experiment ID, and the session did not produce one. The leading configuration remains a development candidate for further evaluation.

## Proposed production acceptance criteria

Ceview requires a multilabel classifier that recognizes diverse tourism businesses and provides reliable categories to the backend. The following proposed targets extend the version 2 development objectives for production acceptance. They are project-specific engineering goals based on the desired balance of classification quality, category coverage, generalization and reproducibility. The notebook's existing champion selection criteria remain the criteria applied to the completed experiment.

| Metric | Proposed production target | Leading version 2 finalist | Validation target met |
| --- | ---: | ---: | --- |
| Mean macro F1 | ≥90% | 91.07% | Yes |
| Minimum macro precision across seeds | ≥90% | 91.87% | Yes |
| Minimum category recall across seeds | ≥75% | 72.73% | No |
| Maximum training-validation F1 gap across seeds | ≤5 pp | 5.48 pp | No |
| Macro F1 standard deviation across seeds | ≤2 pp | 0.16 pp | Yes |

### Rationale and measurement

| Criterion | What it measures | Why it matters for Ceview |
| --- | --- | --- |
| Macro F1 ≥90% | Average of the per-category harmonic means of precision and recall, giving every label equal weight. | Targets strong overall classification while accounting equally for less frequently represented tourism categories. |
| Macro precision ≥90% | Average per-category proportion of predicted positives that are correct. | Targets fewer incorrect category assignments, helping businesses appear in relevant tourism classifications. Individual categories may still have different precision levels. |
| Minimum category recall ≥75% | Lowest proportion of actual positives correctly identified among the eight categories. | Requires every category to recognize at least three quarters of its positive examples, limiting the risk that weaker categories are systematically missed. |
| F1 gap ≤5 pp | Training macro F1 minus validation macro F1 at the same thresholds. | Limits the observed performance difference between training and validation and helps identify possible overfitting. Examine fixed and optimized gaps together because validation threshold tuning can change the gap. |
| Macro F1 standard deviation ≤2 pp | Variation in validation macro F1 across repeated training seeds using the same split. | Targets reproducibility across initialization, dropout and training order. A small standard deviation indicates stability across these runs. |

These numerical goals define proposed acceptance thresholds for the research. Their suitability depends on the consequences of classification errors, category representation and intended application. The thresholds do not establish a universal production standard or guarantee reliable predictions for every new business. In particular, the 121-record validation pool provides limited per-category support, and performance may vary on businesses outside that sample.

### Production readiness decision

1. Review the development results against the documented acceptance criteria using the fixed validation split. Select an eligible configuration and retain its checkpoint, hyperparameters, seed and category thresholds.
2. Evaluate the selected checkpoint once on the reserved 158-record test set using the locked thresholds. Assess whether held-out macro F1, macro precision and minimum category recall meet the proposed classification targets, and inspect per-category support, confusion matrices and error patterns. Measure the training-validation gap and seed variability during development.
3. Confirm that backend inference uses the identical tokenizer, input construction, architecture, model weights, category order and thresholds. Verify the two required inputs, error handling, representative multi-label and out-of-scope requests, and inference behavior described in [the integration contract](integration.md).
4. Record the held-out metrics and integration verification alongside the selected checkpoint before making the deployment decision. If a test fails, document the outcome and any subsequent development changes. Repeated optimization against the same held-out results would compromise their independence.

The completed version 2 session demonstrates progress toward the proposed goals. It remains in development because the minimum recall and maximum F1-gap targets have not both been achieved across seeds, the notebook selected no champion, and this session contains no final held-out evaluation.

### Research records

The latest reported measurements come from the December 18, 2026 Colab session's downloaded `reports (1)` archive. The `experiment_plan.json` records the search design, `data_split.json` records the dataset and split membership, `comparison.json` contains the 66 individual run records, `aggregate_comparison.json` contains the three finalist aggregates, and `champion_selection.json` records the eligibility decision. The previous baseline metrics come from the version 2 model improvement plan. These records support the quantitative comparisons and should be retained with the research results.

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

## 8. Performance Problem That Motivated the Improvement Plan
The Model E run `E_seed-42_thr-auto-fbeta-1_h-128_drop-0p5_loss-auto_20261203T140457027094Z` reached a training macro F1 of 0.9846 and a validation macro F1 of 0.8844. The 0.1002 gap indicates that the model fits the training data more closely than it generalizes to validation examples. Dropout 0.5 and early stopping were active, but the run retained weight decay 0.01 and patience 5.

The per-category report also showed uneven behavior. Urban & City had the lowest F1 at 0.5714 and recalled only 4 of 9 positives. Theme Parks / Entertainment recalled 5 of 9 positives, while Cultural & Heritage recalled 5 of 8. Culinary & Gastronomy and Adventure & Nature achieved high recall but produced 6 and 4 false positives, respectively. These results show that aggregate macro F1 alone can conceal label-specific weaknesses.

Three engineering gaps remain:

* The training pipeline supports standard BCE and focal loss, but standard BCE does not use class-specific positive weights.
* The current search space can vary dropout, hidden size, and other settings, but it does not yet implement the agreed staged randomized search and recall eligibility rule.
* Architecture E already fine-tunes the final two SBERT layers with a separate `1e-5` backbone learning rate. This recommendation is complete and should remain configurable for comparisons with other architectures.

The attached run used 849 training and 80 validation samples, while the current repository dataset uses 781 training and 84 validation samples. Treat its metrics as the motivation for the next experiment cycle, not as final measurements for the current dataset revision.

## 9. Original Model Improvement Plan (historical)

### 9.1 Success Criteria
* Use validation macro F1 as the primary selection metric.
* Require at least 0.70 recall for every class.
* Break ties using lower validation loss.
* If no candidate meets the recall requirement, report that no eligible champion exists instead of silently selecting one.

### 9.2 Configurable Architecture Search
* Allow any subset of architectures A through F, plus future registered architectures.
* Default routine experiments to architectures D and E while retaining an `ALL` option.
* Centralize architecture behavior, including output type, compatible losses, unfrozen SBERT layers, and learning-rate groups.
* Use `TRIALS_PER_ARCHITECTURE = 10` by default. Ten trials across D and E produce 20 Stage 1 runs; all six architectures produce 60 runs.

### 9.3 Imbalance-Aware Losses
Compare the following loss strategies:

* Standard BCE.
* Weighted BCE using `negative_count / positive_count`, calculated from the training split only and capped at 5.0.
* Focal loss with gamma 1.5.
* Focal loss with gamma 2.0.

Record label counts and final positive weights in every run report. Never calculate weights from validation or test labels. Preserve support for both logits-based and probability-output architectures.

### 9.4 Stage 1 Randomized Search
Use a fixed search seed to sample unique configurations reproducibly. Search the following values:

| Parameter | Candidate values |
| --- | --- |
| Hidden size | 128, 256 |
| Dropout | 0.4, 0.5, 0.6 |
| Weight decay | 0.01, 0.02, 0.05 |
| Early-stopping patience | 3, 5 |
| Classifier learning rate | `1e-4`, `3e-4`, `1e-3` |
| SBERT learning rate | `1e-5`, `2e-5`, `3e-5` |
| Loss | BCE, weighted BCE, focal 1.5, focal 2.0 |
| Maximum epochs | 20 |

Frozen architectures ignore the SBERT learning rate. Use a fixed 0.5 decision threshold during Stage 1 so threshold optimization does not influence the initial model comparison.

### 9.5 Finalist Stability and Threshold Calibration
* Select the three best eligible Stage 1 configurations.
* Rerun each finalist with seeds 42, 123, and 2026.
* Compare mean macro F1, standard deviation, minimum per-class recall, and validation loss.
* Generate out-of-fold development predictions for finalists and optimize one threshold per class from the pooled predictions.
* Report both fixed-threshold and optimized-threshold metrics.
* Lock the selected configuration and thresholds before final testing.

### 9.6 Reporting and Session History
Preserve the existing session artifacts:

* `comparison.json` for individual runs.
* `aggregate_comparison.json` for configuration averages across seeds.
* `champion_selection.json` for the selection decision.

Add `comparison_history.json` as a cumulative cross-session index. Each record should include the session ID and date, dataset fingerprint, architecture, hyperparameters, loss and positive weights, seeds, fixed and optimized thresholds, per-class metrics, mean and standard deviation, recall eligibility, and champion status. Never overwrite the original artifacts from earlier sessions.

### 9.7 Final Test Safeguard
Keep `RUN_FINAL_TEST=False` throughout search, finalist evaluation, and threshold calibration. Enable it manually only after accepting one champion with locked hyperparameters and thresholds. Require a matching dataset fingerprint and refuse to overwrite an existing `test_results.json`. The test set remains a one-time final assessment and never participates in training, weighting, checkpointing, threshold tuning, or champion selection.

### 9.8 Execution Order
1. Add weighted BCE and centralized architecture configuration.
2. Add reproducible randomized search with a configurable per-architecture trial count.
3. Add the 0.70 per-class recall eligibility rule.
4. Add three-seed finalist evaluation.
5. Add out-of-fold threshold calibration.
6. Add cumulative comparison history.
7. Run D and E with 10 trials each as the first improvement session.
8. Review weak-label errors and expand the architecture set only when the evidence supports it.
9. Lock the champion and run the final test once.
