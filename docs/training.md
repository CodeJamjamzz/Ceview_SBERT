# Training Workflow

## Environment
Run real SBERT training only in Google Colab. Local checks use a tiny fake backbone. Never train on the test set or commit model weights.

## Business CSV dataset
The active source is `dataset/Business Classification Data.csv`, updated from `Business Classification Data - Sheet1 (1).csv`. It contains 1,095 rows: 781 train, 84 validation, 222 test, and 8 excluded duplicates. All business fields and binary labels match the supplied file; only development split assignments changed.

The import restored 64 previous test businesses from the supplied validation pool to test. Preprocessing groups development rows by normalized business name and uses deterministic multilabel group balancing to select 10% of business groups for validation. It minimizes the difference between validation and development prevalence across all eight labels, rather than considering only one proxy label. The repository CSV now stores the resulting 781/84 development assignment, which the loader preserves exactly. Previously held-out businesses never enter training or validation.

The loader accepts `split` and `Out of Scope` as aliases for the legacy split header and `OUT_OF_SCOPE`. There are 66 positive out-of-scope examples: 45 train, 5 validation, and 16 test. Blank, nonbinary, all-zero, or contradictory labels raise errors.

The balanced validation pool contains 19 Coastal & Island, 22 Adventure & Nature, 19 Cultural & Heritage, 14 Theme Parks / Entertainment, 16 Urban & City, 14 Culinary & Gastronomy, 30 Accommodation & Staycation, and 5 OUT_OF_SCOPE positives. These counts overlap because a business may have multiple labels. Recheck and document these counts whenever labels or split assignments change.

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
- Validation has positive support for all eight classes, but only five out-of-scope examples. Interpret category metrics cautiously.

Use `training/data_analysis.ipynb` to inspect inputs, assigned splits, and category counts. Training always requires reviewed labels, including on reserved test records, but test records never enter the experiment training or validation loop.

## Architecture experiments and HTML reports

Upload `training/train_model.ipynb` to Google Colab and select a GPU runtime. The notebook includes the current Python modules, accepts your uploaded labeled CSV, and prompts for your own W&B login and optional Google Drive mount. It does not require pushing a branch before uploading the notebook.

- Select `A`, `B`, `C`, `D`, `E`, `F`, or `ALL`. `ALL` trains sequentially using the same data split.
- A uses ReLU and raw logits with BCEWithLogitsLoss and Adam with weight decay 0.01. The screenshot did not specify its optimizer or loss; these are implementation defaults.
- B uses GELU and Sigmoid with BCELoss and Adam with weight decay 0.01.
- C adds LayerNorm after GELU and uses Sigmoid, BCELoss, and AdamW (weight decay 0.01).
- D keeps the C-style GELU, LayerNorm, and Dropout head, removes Sigmoid, uses BCEWithLogitsLoss and AdamW, and fine-tunes the final SBERT transformer layer.
- E matches D but fine-tunes the final two SBERT transformer layers.
- F keeps SBERT frozen and replaces concatenation with learned gated fusion, allowing the model to weight story and services evidence before the GELU, LayerNorm, and Dropout head.
- D and E use separate optimizer groups: `BACKBONE_LEARNING_RATE=1e-5` for unfrozen SBERT parameters and `LEARNING_RATE` for the classifier. A, B, and C remain unchanged and keep SBERT frozen.
- Use `SEEDS` for the default 3-to-5 seed set and `MODEL_OVERRIDES` when an architecture needs its own seeds or threshold settings.
- Set `RUN_HYPERPARAMETER_GRID=True` to evaluate combinations of head/backbone learning rates, weight decay, batch size, hidden size, dropout, patience, and loss function. The notebook prints the planned run count before training. Keep it false for a single configuration.
- Change `SEEDS` to repeat each architecture. The default is `[42]`; seeds improve repeatability but do not guarantee identical results across hardware or software.
- Legacy splitting evaluates all eight labels over 2,000 deterministic candidate group assignments and selects the validation assignment closest to the development label proportions. Explicit CSV assignments remain unchanged.
- Each run saves `best_model.pth`, `results.json`, and `{architecture_type}_report.html` in a unique configuration folder. `SELECTION_METRIC` determines whether checkpointing and early stopping prioritize validation macro F1 or validation loss.
- Run folders and W&B names use `{architecture}_seed-{seed}_{threshold}_h-{hidden}_drop-{dropout}_loss-{loss}_{timestamp}`. Global thresholds include their value, per-category thresholds list all eight values in category order, and validation-optimized thresholds use `thr-auto-fbeta-{beta}`. Decimal points appear as `p`, for example `0p4`, so names remain filesystem-safe.
- Reports contain configuration, training and validation loss curves, validation macro F1 curves, per-category metrics, confusion matrices, duration, parameter counts, and a W&B link when available. Final training metrics use the restored checkpoint with dropout disabled.
- The notebook also saves dataset fingerprint/split records, a comparison table, and a downloadable report archive. Google Drive storage is enabled by default to preserve checkpoints after runtime disconnection.
- Experiment reports do not evaluate the test set. Choose the final model using validation results before conducting a separate final test.

Load a checkpoint with its matching architecture configuration. A, D, E, and F output logits; apply sigmoid before thresholding. B and C already return probabilities. The inference helper handles both output types.

The notebook bundles copies of `model.py`, `preprocessing.py`, `evaluate.py`, `report.py`, and `train.py`. Keep those cells synchronized when changing the source modules. Run `python -m unittest training.test_inputs training.test_experiments -v` for offline checks using a tiny fake backbone, without downloading SBERT or running heavy training.

## Regularization and thresholds
The default head uses 256 hidden units, dropout 0.3, and weight decay 0.01. A through C keep SBERT frozen; D and E partially fine-tune it. Early stopping restores the minimum-validation-loss checkpoint. These are candidate settings, not measured improvements. Compare hidden sizes 128/256/512 and dropout 0.3/0.4/0.5 on validation data using several seeds.

Set `HIDDEN_SIZE`, `DROPOUT`, `WEIGHT_DECAY`, and `THRESHOLD` in the Colab settings cell. The scalar threshold defaults to 0.5 and controls validation/training metrics and HTML reports, not the loss or checkpoint criterion. Tune it on validation only and use the same threshold in `predict_business(..., threshold=0.4)`. A lower threshold generally selects more labels; inspect both precision and recall. Category-specific thresholds are not implemented.

Reload checkpoints with `get_model(architecture=config["architecture_type"], hidden_size=config["hidden_size"], dropout=config["dropout"])`, where config comes from results.json. For previous 512-unit checkpoints, pass `hidden_size=512, dropout=0.1`. The new default head is incompatible with their dimensions.

Threshold modes are `global`, `per_category`, and `optimize_macro_f1`. Optimization searches validation predictions only and stores eight thresholds in category order. `THRESHOLD_BETA=1.0` maximizes per-category F1; values below 1 favor precision and values above 1 favor recall. W&B and `results.json` record the mode, beta, global fallback, and final category thresholds.

The notebook ranks configurations by mean validation macro F1 across their seeds and then mean validation loss, recording variability in `aggregate_comparison.json` and the decision in `champion_selection.json`. It selects a representative checkpoint only from the winning configuration. Keep `RUN_FINAL_TEST=False` throughout experimentation. After accepting the validation-selected champion, set it to true for one held-out test evaluation; the notebook refuses to overwrite an existing `test_results.json` in the same session.
