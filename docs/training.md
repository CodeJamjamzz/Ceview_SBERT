# Training Workflow

## Environment
Run real SBERT training only in Google Colab. Local checks use a tiny fake backbone. Never train on the test set or commit model weights.

## Business CSV dataset
The active source for the version 2 experiments is `dataset/tourism-classification-enhanced-balanced.csv`. It contains 1,380 rows: 1,093 train, 121 validation, 158 test, and 8 excluded duplicates. Use the explicit assignments already stored in the revised CSV.

Validation positives in category order are 21, 22, 27, 20, 22, 18, 38, and 11. Counts overlap because a business may have multiple labels. Recheck these counts whenever labels or split assignments change.

The loader also accepts the previous semicolon-separated `labels` format, but a file must use one label format, not both.

Required survey columns:
- `Business name`
- `Business type`
- `Location (city / municipality)`
- `What products, activities, or services do you offer?`
- `What can guests actually experience during a visit?`
- `What facilities, resources, or notable features do you have?`
- `Testing or Only training`

The loader normalizes whitespace in headers, including the supplied multiline experience header. Quote values containing commas as normal CSV fields. All business-detail fields and split markers must be nonempty. `Website Links` is optional and excluded from model inputs.

## Two model inputs
The loader assembles the business story using the name, type, location, offerings, guest experience, and features. The offerings column also supplies the separate services/products input. This matches the story template while making specific offerings available independently. Both inputs use the same tokenizer as inference, with a 128-token limit per field. The classifier combines two 384-feature embeddings into 768 features; existing 1,152-feature checkpoints must be replaced by a new Colab run.

## Split policy
- For explicit `train`, `val`, and `test` assignments, preserve them exactly and omit `excluded_duplicate` rows from all loaders.
- Reject normalized business names appearing in multiple active splits and reject mixed legacy/explicit formats.
- For legacy `Only training` / `Testing` files, reserve Testing and split Only training businesses 90/10 by normalized business group with seed 42. Balance validation against the prevalence of every label in the development pool.
- Multilabel stratification targets proportional representation, not identical category counts. Exact equality may be impossible because labels overlap, category totals differ, and a business group cannot be divided.
- Use the updated repository CSV in Colab, not the original Downloads copy. The loader cannot infer previous test membership from an arbitrary upload.
- Validation has positive support for all eight classes, including 11 out-of-scope examples. Interpret category metrics cautiously.

Use `training/data_analysis.ipynb` to inspect inputs, assigned splits, and category counts. Training always requires reviewed labels, including on reserved test records, but test records never enter the experiment training or validation loop.

## Architecture experiments and HTML reports

Upload `training/train_model.ipynb` to Google Colab and select a GPU runtime. The notebook includes the current Python modules, accepts your uploaded labeled CSV, and prompts for your own W&B login and optional Google Drive mount. It does not require pushing a branch before uploading the notebook.

- Select a comma-separated architecture list such as `D,E,F`, or `ALL` to compare all six using the same data split.
- A uses ReLU and raw logits with BCEWithLogitsLoss and Adam with weight decay 0.01. The screenshot did not specify its optimizer or loss; these are implementation defaults.
- B uses GELU and Sigmoid with BCELoss and Adam with weight decay 0.01.
- C adds LayerNorm after GELU and uses Sigmoid, BCELoss, and AdamW (weight decay 0.01).
- D keeps the C-style GELU, LayerNorm, and Dropout head, removes Sigmoid, uses BCEWithLogitsLoss and AdamW, and fine-tunes the final SBERT transformer layer.
- E matches D but fine-tunes the final two SBERT transformer layers.
- F keeps SBERT frozen and replaces concatenation with learned gated fusion, allowing the model to weight story and services evidence before the GELU, LayerNorm, and Dropout head.
- D and E use separate optimizer groups: `BACKBONE_LEARNING_RATE=1e-5` for unfrozen SBERT parameters and `LEARNING_RATE` for the classifier. A, B, and C remain unchanged and keep SBERT frozen.
- The version 2 staged search runs 10 trials per architecture D, E and F. Each starts with six matched loss controls (BCE, weighted BCE with caps 2 and 5, and focal gamma 1, 1.5 and 2). The remaining trials sample smaller heads, dropout 0.4-0.6, weight decay 0.01-0.1, patience 2-5, and lower backbone learning rates.
- Weighted BCE derives weights from the training split. It increases the weight of positives for less common categories using their negative-to-positive ratio, floors weights at 1, and caps them at 5 by default. The run records label counts and applied weights.
- The three best candidates with at least 0.70 recall in every category, 0.90 macro precision, and a training-validation macro F1 gap of at most 0.05 advance to multiple-seed evaluation. The default seeds are `[42, 123, 2026]`, so the notebook reuses the screening run and adds up to six runs after the default 30 screening trials. The champion must meet the recall, precision and gap requirements on every finalist seed and achieve mean validation macro F1 of at least 0.88. It ranks eligible configurations by mean macro F1 and uses unweighted validation BCE as a common tie-breaker across loss strategies.
- Set `RUN_STAGED_SEARCH=False` for the manual settings, architecture overrides, or the regular hyperparameter grid. `SEEDS` controls repetitions in both modes.
- Legacy splitting evaluates all eight labels over 2,000 deterministic candidate group assignments and selects the validation assignment closest to the development label proportions. Explicit CSV assignments remain unchanged.
- Each run saves `best_model.pth`, `results.json`, and `{architecture_type}_report.html` in a unique configuration folder. Checkpointing and early stopping can prioritize validation macro F1, training-objective validation loss, or unweighted validation BCE.
- Run folders and W&B names use `{architecture}_seed-{seed}_{threshold}_h-{hidden}_drop-{dropout}_loss-{loss}_{timestamp}`. Global thresholds include their value, per-category thresholds list all eight values in category order, and validation-optimized thresholds use `thr-auto-fbeta-{beta}`. Decimal points appear as `p`, for example `0p4`, so names remain filesystem-safe.
- Reports contain configuration, training and validation loss curves, validation macro F1 curves, per-category metrics, confusion matrices, duration, parameter counts, and a W&B link when available. Final training metrics use the restored checkpoint with dropout disabled.
- The notebook also saves dataset fingerprint/split records, a comparison table, and a downloadable report archive. Google Drive storage is enabled by default to preserve checkpoints after runtime disconnection.
- Experiment reports do not evaluate the test set. Choose the final model using validation results before conducting a separate final test.

Load a checkpoint with its matching architecture configuration. A, D, E, and F output logits; apply sigmoid before thresholding. B and C already return probabilities. The inference helper handles both output types.

The notebook bundles copies of `model.py`, `preprocessing.py`, `evaluate.py`, `report.py`, and `train.py`. Keep those cells synchronized when changing the source modules. Run `python -m unittest training.test_inputs training.test_experiments -v` for offline checks using a tiny fake backbone, without downloading SBERT or running heavy training.

## Recommended Colab configuration (version 2)

Use the following settings in the **Experiment settings** cell to conduct a wider search for configurations that reduce overfitting and improve weak-category recall. The notebook ships with 10 trials per architecture. Increase this to 20 for the recommended extended experiment when GPU time permits. The larger search explores more combinations of hyperparameters, and improvement depends on the measured validation results.

| Input | Recommended value | Purpose and behavior |
| --- | --- | --- |
| `ARCHITECTURE` | `D,E,F` | Compare one unfrozen transformer layer (D), two unfrozen layers (E), and frozen SBERT with gated fusion (F). These variants help determine how much fine-tuning the dataset supports. |
| `RUN_STAGED_SEARCH` | `True` | Run the automated screening and finalist evaluation procedure. |
| `TRIALS_PER_ARCHITECTURE` | `20` | Number of screening configurations for each architecture, including the matched loss controls. |
| `FINALIST_COUNT` | `3` | Maximum number of eligible configurations across all architectures that advance to additional seeds. |
| `SEARCH_SEED` | `42` | Controls random configuration sampling and the seed used for the initial screening runs. |
| `SEEDS` | `[42, 123, 2026]` | Defines the seeds used to measure finalist stability across initialization, dropout and training data order. |
| `MIN_CATEGORY_RECALL` | `0.70` | Minimum validation recall for every category. Also guides automatic threshold optimization in staged search. |
| `TARGET_MACRO_F1` | `0.88` | Minimum mean validation macro F1 required of the winning configuration across finalist seeds. |
| `MIN_MACRO_PRECISION` | `0.90` | Minimum validation macro precision required for screening and each finalist seed. Limits false positives. |
| `MAX_F1_GAP` | `0.05` | Maximum permitted training macro F1 minus validation macro F1 at the saved thresholds, expressed as a proportion (5 percentage points). |
| `POSITIVE_WEIGHT_CAP` | `5.0` | Upper bound on positive class weights. Staged search compares weighted BCE with caps of 2 and this value. |
| `LOSS_FUNCTION` | `auto` | Select the architecture-compatible BCE loss in manual mode. Staged search automatically compares its own loss strategies. |
| `SELECTION_METRIC` | `val_f1_macro` | Select the checkpoint criterion in manual mode. Staged loss controls use fixed-threshold macro F1, and sampled trials compare macro F1 and unweighted validation BCE. |
| `THRESHOLD_MODE` | `optimize_macro_f1` | Optimize thresholds individually using validation predictions in manual mode. Staged search always uses this mode. |
| `RUN_HYPERPARAMETER_GRID` | `False` | The regular grid is a separate manual experiment mode. Staged search samples its own configurations. |
| `MODEL_OVERRIDES` | `{}` | Optional manual architecture-specific seed and threshold settings. Leave empty during staged search. |
| `WANDB_MODE` | `online` | Send experiment metrics to Weights & Biases after login. `offline` records locally and `disabled` turns tracking off. |
| `WANDB_ENTITY` | `None` | Use the default W&B account, or specify a team when required. |
| `SAVE_TO_DRIVE` | `True` | Store checkpoints, reports and session records in Google Drive so they survive Colab runtime disconnection. |

With D, E and F, 20 trials per architecture produce 60 screening runs. Up to three eligible configurations then run with the two additional seeds, for up to six more runs (66 total). The screening seed is already included in `SEEDS`, so its results are reused. At the notebook default of 10 trials, the equivalent maximum is 36 runs. The number of finalist runs can be smaller when fewer configurations qualify.

### Training, regularization and threshold inputs

The following settings define the matched baseline controls or the manual configuration. Staged search samples its own values where indicated.

| Input | Baseline value | Purpose | Staged search values |
| --- | --- | --- | --- |
| `EPOCHS` | `20` | Maximum number of full passes through training data per run. Early stopping may end a run sooner. | 20 |
| `LEARNING_RATE` | `0.001` | Classifier learning rate. Smaller steps can improve optimization stability. | `1e-4`, `3e-4`, `1e-3` |
| `BACKBONE_LEARNING_RATE` | `1e-5` | Learning rate for unfrozen SBERT layers in D and E. Small updates help retain pretrained representations. | `5e-6`, `1e-5`, `2e-5` |
| `PATIENCE` | `5` | Consecutive epochs without a checkpoint-metric improvement before stopping. | 2, 3, 5 |
| `BATCH_SIZE` | `16` | Number of training examples processed in one batch. Affects memory use and optimizer updates. | Configured batch size |
| `HIDDEN_SIZE` | `256` | Number of units in the classifier's hidden layer. A smaller head can reduce memorization. | 128, 256 |
| `DROPOUT` | `0.3` | Fraction of hidden activations randomly zeroed during training. Higher values can reduce reliance on individual features. | 0.4, 0.5, 0.6 |
| `WEIGHT_DECAY` | `0.01` | Optimizer regularization that discourages large weights. | 0.01, 0.02, 0.05, 0.1 |
| `FOCAL_GAMMA` | `2.0` | Focal loss focusing parameter. Larger gamma reduces the contribution of easy examples and emphasizes difficult predictions. | 1.0, 1.5, 2.0 for focal loss |
| `GLOBAL_THRESHOLD` | `0.5` | A single probability cutoff for all categories in manual global mode and before automatic tuning. | Fixed at 0.5 for checkpoint metrics |
| `CLASS_THRESHOLDS` | `[0.5] * 8` | Eight manual thresholds in the category order in [model.md](model.md). Used only in manual per-category mode. | Automatically optimized |
| `THRESHOLD_MINIMUM_RECALL` | `0.0` | Optional minimum recall constraint for manual automatic tuning. | Uses `MIN_CATEGORY_RECALL` |
| `THRESHOLD_BETA` | `1.0` | F-beta objective for threshold tuning. Values above 1 favor recall, while values below 1 favor precision. | Configured beta |

The six matched loss controls use the baseline hyperparameters to isolate the effect of different loss functions (BCE, weighted BCE with caps 2 and 5, and focal gamma 1.0, 1.5 and 2.0). With 20 trials, the other 14 per architecture are unique configurations sampled reproducibly from the staged search space. `GRID_HEAD_LEARNING_RATES`, `GRID_BACKBONE_LEARNING_RATES`, `GRID_WEIGHT_DECAYS`, `GRID_BATCH_SIZES`, `GRID_HIDDEN_SIZES`, `GRID_DROPOUTS`, `GRID_PATIENCES`, and `GRID_LOSS_FUNCTIONS` define the Cartesian product of manual hyperparameter options when staged search is disabled and the regular grid is enabled.

## Version 2 experiment procedure

1. Open `training/train_model.ipynb` in Colab, select a GPU runtime, enter the recommended settings, and run the setup and bundled-module cells. Upload `dataset/tourism-classification-enhanced-balanced.csv` in the dataset cell. The notebook preserves the 1,093 training, 121 validation and 158 testing assignments and saves `data_split.json` with the dataset fingerprint and membership.
2. **Screening:** Run the six matched loss controls and reproducibly sampled configurations per architecture using seed 42. Each run learns only from training data, evaluates checkpoints on validation data, and restores the best checkpoint after early stopping or the epoch limit. `val_f1_macro` favors classification performance at threshold 0.5. `val_bce` favors lower unweighted validation binary cross-entropy, a probability-based criterion shared across different training losses.
3. **Threshold optimization:** On the restored checkpoint, evaluate thresholds from 0.05 to 0.95 in steps of 0.05 for each of the eight categories. Predictions use the strict comparison `probability > threshold`. Maximize validation F-beta among thresholds meeting the recall floor when feasible. When no threshold reaches the floor, use the highest attainable recall and then the best F-beta. Ties in F-beta favor thresholds closest to 0.5. Save the selected thresholds and compute training and validation metrics using the same thresholds. Retain fixed-threshold metrics and F1 gaps for comparison before and after tuning.
4. **Screening eligibility:** Require at least 70% recall in every category, at least 90% macro precision, and a training-validation macro F1 gap of at most 5 percentage points. Rank eligible runs by highest validation macro F1, breaking ties by lowest unweighted validation BCE. Advance up to three configurations. The 88% macro F1 target applies to the finalist mean, so a screening run below 88% can still advance.
5. **Finalist evaluation:** Repeat the selected configurations with seeds 123 and 2026, using the same dataset split and hyperparameters. Each run selects its own checkpoint and tunes thresholds independently on validation data. Calculate the mean and standard deviation of macro F1 and the mean unweighted validation BCE. Require the recall, precision, and F1-gap targets on every seed and mean macro F1 of at least 88%. A lower-performing seed cannot be hidden by an average for these eligibility criteria.
6. **Champion selection:** Rank eligible configurations by highest mean validation macro F1, then lowest mean unweighted validation BCE. Within the winning configuration, select the individual checkpoint with the highest validation macro F1 and then lowest validation BCE. If no configuration qualifies, review the reported weak categories, gaps and individual runs before another development experiment. The notebook records `no_eligible_champion` and provides no accepted checkpoint for final testing in that session.
7. **Final test:** After reviewing the selection, enter the champion's experiment ID into `ACCEPTED_EXPERIMENT_ID` in the optional final-test cell. The notebook verifies the dataset fingerprint and evaluates the reserved test set using the selected checkpoint and saved thresholds. Keep this cell empty throughout screening and finalist evaluation. The session prevents a second final-test result from overwriting the first.

### Interpret the results

| Artifact | Purpose |
| --- | --- |
| `data_split.json` | Dataset fingerprint and exact split membership for reproducibility. |
| `experiment_plan.json` | Staged search configurations, seeds, thresholds and performance targets. |
| `results.json` and architecture HTML report | Individual run settings, learning curves, weights, thresholds, category metrics, F1 gaps and confusion matrices. |
| `comparison.json` | Ranked individual screening and finalist runs, including per-category recall and target flags. |
| `aggregate_comparison.json` | Finalist configuration means, macro F1 standard deviation, minimum recall and precision, and maximum F1 gap across seeds. |
| `champion_selection.json` | Winning configuration, checkpoint path, locked decision thresholds and selection status. |
| `test_results.json` | Optional final held-out evaluation for the accepted champion. |
| `reports.zip` | Downloadable archive of JSON records and HTML reports. Checkpoints are stored separately. |

The fixed-threshold F1 gap helps identify improvements in the learned classifier before calibration. The optimized F1 gap measures training and validation performance using the saved category thresholds. Consider both gaps alongside recall, precision, unweighted validation BCE, and seed variability. Thresholds and configurations are selected using the same validation set, so the final held-out test provides the independent assessment of generalization. The thresholds, hyperparameters and performance targets specify the experiments and selection process. Their ability to reduce overfitting remains subject to the measured results.

For the completed December 18, 2026 experiment, see [version 2 experiment results and research interpretation](experimentation_methodology.md#version-2-experiment-results-and-research-interpretation). The [proposed production acceptance criteria](experimentation_methodology.md#proposed-production-acceptance-criteria) define the rationale for the stricter proposed goals of 90% mean macro F1, 90% minimum macro precision, 75% minimum category recall, a maximum F1 gap of 5 percentage points and F1 standard deviation of at most 2 percentage points. These goals support the research's production readiness decision. The current notebook enforces these Version 3 targets in staged and manual experiments, including the standard deviation limit and complete configured seed coverage. If no configuration qualifies, it records the failed requirements and exports the highest-validation-F1 individual checkpoint for development. Only an accepted champion can enter the final test. The final download includes the selected checkpoint and reports. The earlier Version 2 settings and procedure above are historical.

## Regularization and thresholds
The default head uses 256 hidden units, dropout 0.3, and weight decay 0.01. A through C and F keep SBERT frozen. D and E partially fine-tune it. Early stopping restores the checkpoint selected by the configured validation metric. The staged search compares fixed-threshold validation macro F1 and unweighted validation BCE for checkpointing and early stopping.

Set `HIDDEN_SIZE`, `DROPOUT`, `WEIGHT_DECAY`, and `GLOBAL_THRESHOLD` for the manual experiment or the matched loss controls. The staged search selects checkpoints using unweighted validation BCE or macro F1 at a fixed 0.5 threshold, then optimizes each category threshold from restored-checkpoint validation predictions. It records both fixed and optimized metrics and F1 gaps.

Reload checkpoints with `get_model(architecture=config["architecture_type"], hidden_size=config["hidden_size"], dropout=config["dropout"])`, where config comes from results.json. For previous 512-unit checkpoints, pass `hidden_size=512, dropout=0.1`. The new default head is incompatible with their dimensions.

Manual threshold modes are `global`, `per_category`, and `optimize_macro_f1`. Automatic tuning uses validation predictions from the restored checkpoint and stores eight thresholds in category order. During checkpoint selection, automatic mode uses the fixed global threshold. `THRESHOLD_BETA=1.0` maximizes per-category F1. Values below 1 favor precision and values above 1 favor recall. Staged tuning maximizes F-beta among candidate thresholds meeting the minimum category recall whenever feasible. If none meet the floor, it chooses the best F-beta among the highest-recall candidates. Final eligibility uses the actual measured recall and macro precision. W&B and `results.json` record the mode, beta, global threshold, and final category thresholds.

The notebook records per-run recall in `comparison.json`, seed variability in `aggregate_comparison.json`, and the decision in `champion_selection.json`. To run the separate final test, enter the accepted champion's experiment ID in the optional final-test cell. The cell checks the dataset fingerprint and refuses to overwrite an existing `test_results.json` in the same session.


## Version 3 Colab workflow

Upload `dataset/tourism-classification-enhanced-balanced-v3.csv` using `training/train_model.ipynb`. The notebook defaults to `RUN_V3_ABLATION=True` and `RUN_STAGED_SEARCH=True`. It compares the Version 2 architecture E settings on the revised training set with and without one-description-per-business sampling, selects the stronger data treatment, and runs the isolated loss and regularization trials including architecture D. Up to two qualifying configurations advance to the remaining seeds. The previous random staged search is available through `RUN_V3_ABLATION=False`. Manual trials use `GROUP_BALANCED`, `POSITIVE_WEIGHT_OVERRIDES`, and `LABEL_LOSS_MULTIPLIERS` with `RUN_STAGED_SEARCH=False`.

Targeted weighting uses the cap-2 training-derived positive weights and replaces only explicitly selected category weights. Label multipliers apply to both positive and negative BCE terms and are normalized to average one. Group-balanced training samples one description per normalized business name each epoch and calculates class weights from unique businesses. Final training metrics evaluate every training description with dropout disabled.

`TARGETED_THRESHOLDS=True` uses the category-specific precision and recall goals from the V3 plan during validation threshold tuning. The reports also record metrics using the V2-style validation threshold method for comparison. `validation_predictions.json` and `training_predictions.json` contain source record identifiers, labels, scores, thresholds, token lengths, truncation, category confusion counts, precision-recall curves, and equally business-weighted metrics. The 128-token input contract is retained. Review truncation before experimenting with input changes.

The revised CSV preserves test records and membership but changes two Urban validation annotations for N Hotel. Set `COMPARE_ORIGINAL_VALIDATION=True` and upload the original V2 CSV to compare both versions of the annotations at the same saved thresholds. The notebook checks matching validation descriptions and membership and records the original fingerprint. Validation-based calibration is the default. To confirm a finalist with grouped out-of-fold calibration, set `RUN_STAGED_SEARCH=False`, select its architecture and exact hyperparameters, and set `CALIBRATION_FOLDS=5`. Each fold separates fit, early-stopping, and calibration businesses within the training pool. The pooled predictions tune thresholds, then the full-training checkpoint uses those fixed thresholds on validation. Compare the resulting multi-seed metrics against the validation-calibrated finalist. The download includes the champion or highest-F1 development checkpoint and its configuration, and failed acceptance criteria remain visible in `champion_selection.json`.


## Version 4 Colab workflow

Use `training/train_model.ipynb` with `dataset/tourism-classification-enhanced-balanced-v3.csv`. The corrected V3 dataset and reserved splits are retained. Choose `ARCHITECTURE` as a comma-separated subset of A through F, or `ALL`. With staged search and the existing `RUN_V3_ABLATION` switch enabled, each selected architecture receives two data controls, followed by six targeted trials using its preferred data treatment. D and E also receive two smaller backbone learning rate trials. Up to two eligible configurations across the selected architectures advance to the remaining seeds. Manual and conventional staged search remain available.

The targeted threshold grid has 0.05 increments from 0.05 to 0.95. Cultural & Heritage uses minimum recall 0.80 and minimum precision 0.90. Urban & City uses 0.85 for both. The other labels use recall 0.75 with no specific precision floor. Reports include achieved category precision, recall, F1, confusion counts and target flags. Newly trained validation predictions also include a comparison with the V3 threshold constraints.

Before retraining, enable `COMPARE_V3_PREDICTIONS` and upload the V3 report archive when prompted. The notebook checks the dataset fingerprint and validation row membership and labels, then recalibrates the saved validation scores under the revised constraints. It saves original and revised category metrics and thresholds in `v3_recalibration.json`. This controlled comparison uses the same probabilities for both threshold treatments.

The five V3 production acceptance targets and complete finalist seed coverage remain in force. The final cell downloads the reports archive and automatically requests a separate `best_model.pth` download when a champion is selected. The archive includes the associated `results.json`, which records the architecture, hidden size, dropout, backbone, input order, token limit, label order and selected decision thresholds. If no configuration qualifies, the development reports remain available and the standalone champion download is skipped. The optional held-out test still requires explicit acceptance of the champion ID.

### Controlled V3 prediction recalibration

The saved V3 report archive (`reports (2)`, dataset SHA-256 `38c50b38b8d84807776de16be6f06fb59986c78fde3acd5de2bff07e083279bf`) matches the repository V3 CSV. Recalibration of Architecture E with Cultural & Heritage positive weight 2.5 produced the following validation results using the original scores.

| Seed | Cultural precision (V3 to V4) | Cultural recall (V3 to V4) | Cultural F1 (V3 to V4) | TP / FP / FN (V3 to V4) | Macro F1 (V3 to V4) | Macro precision (V3 to V4) |
| --- | --- | --- | --- | --- | --- | --- |
| 42 | 75.00% to 92.00% | 88.89% to 85.19% | 81.36% to 88.46% | 24 / 8 / 3 to 23 / 2 / 4 | 90.73% to 91.62% | 91.72% to 93.84% |
| 123 | 62.50% to 91.67% | 92.59% to 81.48% | 74.63% to 86.27% | 25 / 15 / 2 to 22 / 2 / 5 | 90.61% to 92.06% | 88.82% to 92.47% |
| 2026 | 77.42% to 88.00% | 88.89% to 81.48% | 82.76% to 84.62% | 24 / 7 / 3 to 22 / 3 / 5 | 90.05% to 90.28% | 89.01% to 90.34% |

Urban & City and the other six labels had identical category metrics for all three seeds. Cultural precision still misses the 90% tuning target for seed 2026. The three recalibrated validation scores meet the macro F1 and macro precision goals individually. These results come from threshold tuning on validation, and fresh Colab experiments must establish the full acceptance outcome, including training-validation gaps and held-out performance.
