# Ceview SBERT Model Improvement Plan, Version 4

## Objective

Recover Cultural & Heritage precision while preserving Version 3's recall and Urban & City improvements. Correct the notebook's architecture selection and automatically export the eligible champion checkpoint at the end of the Colab workflow.

## 1. Version 3 results and remaining problem

The leading three-seed configuration used Architecture E with a Cultural & Heritage positive weight of 2.5.

| Metric | Target | V3 result | Status |
|---|---:|---:|---|
| Mean macro F1 | ≥90% | 90.46% | Pass |
| Minimum macro precision across seeds | ≥90% | 88.82% | Fail |
| Minimum recall across categories and seeds | ≥75% | 85.00% | Pass |
| Maximum training-validation macro F1 gap | ≤5 pp | 4.36 pp | Pass |
| Macro F1 standard deviation across seeds | ≤2 pp | 0.30 pp | Pass |

The provided V3 individual report has the following results. These are individual-run metrics, distinct from the aggregate results above.

| Category | V2 precision | V3 precision | V2 recall | V3 recall | V2 F1 | V3 F1 |
|---|---:|---:|---:|---:|---:|---:|
| Urban & City | 80.95% | 81.82% | 77.27% | 90.00% | 79.07% | 85.71% |
| Cultural & Heritage | 91.67% | 75.00% | 81.48% | 88.89% | 86.28% | 81.36% |

Cultural & Heritage false positives increased from 2 to 8, while false negatives decreased from 5 to 3. Urban & City validation membership is the same, but the reviewed Urban labels reduced positive support from 22 to 20. This qualifies the direct V2-to-V3 category comparison.

## 2. Restore a better precision-recall balance

V3 set the Cultural & Heritage recall target to 88%. When the threshold search cannot satisfy both recall and precision targets, it chooses the highest F1 threshold among recall-eligible candidates. A threshold of 0.35 in the provided report increased recall but produced additional false positives. Category loss weighting can also influence score distributions. Review saved development predictions to establish the contribution of each change.

### V4 threshold settings

| Category | Minimum recall target for tuning | Minimum precision target for tuning |
|---|---:|---:|
| Urban & City | 85% | 85% |
| Cultural & Heritage | 80% | 90% |
| Other categories | 75% | No category-specific floor |

Lower Cultural & Heritage's tuning recall target from 88% to 80%, retaining its precision goal. Keep the Urban recall target at 85%. These tuning targets guide threshold selection; the five production acceptance criteria remain unchanged. When a tuning target cannot be satisfied, record the achieved precision and recall and review the constraint failure.

Use validation probabilities from the restored checkpoint to compare the existing 0.05–0.95 threshold grid with the revised constraints. For a controlled comparison, recalibrate the existing V3 predictions under the new constraints before attributing any improvement to retraining. Report Cultural & Heritage precision, recall, F1, TP, FP and FN and inspect Urban and the remaining six labels for regression. Compare optional finer grids or grouped out-of-fold calibration only if the initial approach is insufficient.

### Controlled training experiments

Use the corrected V3 dataset, preserving the existing train/validation/test assignments and dataset fingerprint. Keep the leading E settings as a reference: hidden size 128, dropout 0.60, weight decay 0.05, classifier LR 1e-4, backbone LR 2e-5, batch size 16 and patience 3.

- Compare the original cap-2 weighted BCE against a Cultural & Heritage positive weight of 2.5 and the revised threshold constraints.
- Compare Urban positive weights 2.5 and 3.0 and the existing targeted label loss multiplier treatment (Urban 1.25, Cultural 1.15).
- Retain the existing checkpoints selected by validation macro F1 and validation BCE, stronger weight decay and group-balanced data controls.
- For D and E, compare smaller backbone learning rates of 1e-5 and 5e-6. Frozen architectures do not need these trials.
- Screen using seed 42, then evaluate the leading eligible configurations with seeds 123 and 2026. Each seed uses its own restored checkpoint and category thresholds.

## 3. Architecture selection must respect user input

The previous targeted ablation path hardcoded Architecture E for its data and training experiments and added D as a comparison. Changing the Colab `ARCHITECTURE` setting to `D,E,F` therefore did not train F in that mode.

In Version 4, the comma-separated `ARCHITECTURE` setting governs every experiment mode. Valid inputs are any distinct subset of A, B, C, D, E, F or `ALL`. For example, `D,E,F` evaluates D, E and F exclusively, `F` evaluates only F, and `ALL` evaluates all six. For each selected architecture, the targeted workflow runs two data controls, selects that architecture's better data treatment and runs applicable loss and regularization trials. The final candidates compete across the architectures selected by the user. Unselected architectures receive zero runs.

The notebook retains conventional staged search and manual/grid modes. `RUN_V3_ABLATION` remains the existing switch for the targeted workflow. The new architecture handling applies when that switch is enabled. With the baseline settings, each selected frozen architecture receives up to eight screening runs, and each selected fine-tuned architecture receives up to ten, plus finalist runs. The user can select fewer architectures to manage the Colab budget.

## 4. Champion acceptance and automatic model download

Require every configuration to complete all configured finalist seeds. A champion must meet all five requirements.

| Requirement | Acceptance criterion |
|---|---|
| Mean validation macro F1 | ≥0.90 |
| Minimum validation macro precision | ≥0.90 in every seed |
| Minimum category recall | ≥0.75 for every category in every seed |
| Maximum training-validation macro F1 gap | ≤0.05 in every seed |
| Standard deviation of validation macro F1 | ≤0.02 across seeds |

Rank eligible configurations by mean validation macro F1, breaking ties using mean unweighted validation BCE. The selected checkpoint is the highest-ranked individual run within the winning configuration. Store its architecture, preprocessing, hidden size, dropout, label order and decision thresholds in its matching result configuration.

The notebook's final code cell creates the report archive and automatically requests a direct download of `best_model.pth` only when `champion_selection.json` reports `selected`. The archive contains the matching `results.json` and selection record needed to reproduce inference. If no configuration meets the requirements, report the failure and retain the existing development reports. No separate champion model download occurs. The optional held-out test remains a deliberate, one-time evaluation of the accepted checkpoint before production integration.

## 5. Execution and verification

1. Upload the updated notebook and corrected V3 CSV to Colab and select a GPU runtime.
2. Select the desired architectures in the settings. Run the targeted workflow with the revised threshold constraints.
3. Compare original and revised threshold predictions, measure category errors and check performance across all seeds.
4. Review the comparison and champion selection files. The final notebook cell downloads the eligible champion model and reports automatically.
5. Run the optional reserved test evaluation and use the checkpoint with its matching saved thresholds for integration if the final held-out metrics meet the applicable targets.

Project references: [Version 3 improvement plan](model_improvement_plan_v3.md), [dataset improvement plan](dataset_improvement_plan_v3.md), [Colab notebook](../training/train_model.ipynb), and the user-provided Version 3 experiment table and validation report.
