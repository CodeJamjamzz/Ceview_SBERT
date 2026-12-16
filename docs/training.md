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

- Select a comma-separated architecture list such as `D,E,F`, or `ALL` to compare all six using the same data split.
- A uses ReLU and raw logits with BCEWithLogitsLoss and Adam with weight decay 0.01. The screenshot did not specify its optimizer or loss; these are implementation defaults.
- B uses GELU and Sigmoid with BCELoss and Adam with weight decay 0.01.
- C adds LayerNorm after GELU and uses Sigmoid, BCELoss, and AdamW (weight decay 0.01).
- D keeps the C-style GELU, LayerNorm, and Dropout head, removes Sigmoid, uses BCEWithLogitsLoss and AdamW, and fine-tunes the final SBERT transformer layer.
- E matches D but fine-tunes the final two SBERT transformer layers.
- F keeps SBERT frozen and replaces concatenation with learned gated fusion, allowing the model to weight story and services evidence before the GELU, LayerNorm, and Dropout head.
- D and E use separate optimizer groups: `BACKBONE_LEARNING_RATE=1e-5` for unfrozen SBERT parameters and `LEARNING_RATE` for the classifier. A, B, and C remain unchanged and keep SBERT frozen.
- The default staged search runs 10 trials per architecture with a fixed 0.5 threshold. It starts with four matched loss controls (BCE, weighted BCE, focal gamma 1.5, and focal gamma 2.0) and fills the remaining trials with reproducibly sampled settings.
- Weighted BCE derives weights from the training split. It increases the weight of positives for less common categories using their negative-to-positive ratio, floors weights at 1, and caps them at 5 by default. The run records label counts and applied weights.
- The three best candidates with at least 0.70 validation recall in every category advance to multiple-seed evaluation. The default seeds are `[42, 123, 2026]`, so the notebook reuses the screening run and adds up to six runs after the default 30 screening trials. The champion must meet the recall floor on every finalist seed. It ranks eligible configurations by mean macro F1 and uses unweighted validation BCE as a common tie-breaker across loss strategies.
- Set `RUN_STAGED_SEARCH=False` for the manual settings, architecture overrides, or the regular hyperparameter grid. `SEEDS` controls repetitions in both modes.
- Legacy splitting evaluates all eight labels over 2,000 deterministic candidate group assignments and selects the validation assignment closest to the development label proportions. Explicit CSV assignments remain unchanged.
- Each run saves `best_model.pth`, `results.json`, and `{architecture_type}_report.html` in a unique configuration folder. `SELECTION_METRIC` determines whether checkpointing and early stopping prioritize validation macro F1 or validation loss.
- Run folders and W&B names use `{architecture}_seed-{seed}_{threshold}_h-{hidden}_drop-{dropout}_loss-{loss}_{timestamp}`. Global thresholds include their value, per-category thresholds list all eight values in category order, and validation-optimized thresholds use `thr-auto-fbeta-{beta}`. Decimal points appear as `p`, for example `0p4`, so names remain filesystem-safe.
- Reports contain configuration, training and validation loss curves, validation macro F1 curves, per-category metrics, confusion matrices, duration, parameter counts, and a W&B link when available. Final training metrics use the restored checkpoint with dropout disabled.
- The notebook also saves dataset fingerprint/split records, a comparison table, and a downloadable report archive. Google Drive storage is enabled by default to preserve checkpoints after runtime disconnection.
- Experiment reports do not evaluate the test set. Choose the final model using validation results before conducting a separate final test.

Load a checkpoint with its matching architecture configuration. A, D, E, and F output logits; apply sigmoid before thresholding. B and C already return probabilities. The inference helper handles both output types.

The notebook bundles copies of `model.py`, `preprocessing.py`, `evaluate.py`, `report.py`, and `train.py`. Keep those cells synchronized when changing the source modules. Run `python -m unittest training.test_inputs training.test_experiments -v` for offline checks using a tiny fake backbone, without downloading SBERT or running heavy training.

## Regularization and thresholds
The default head uses 256 hidden units, dropout 0.3, and weight decay 0.01. A through C and F keep SBERT frozen. D and E partially fine-tune it. Early stopping restores the checkpoint selected by the configured validation metric. The staged search uses macro F1.

Set `HIDDEN_SIZE`, `DROPOUT`, `WEIGHT_DECAY`, and `GLOBAL_THRESHOLD` for the manual experiment or the matched loss controls. The staged search fixes the decision threshold at 0.5 for every candidate and finalist.

Reload checkpoints with `get_model(architecture=config["architecture_type"], hidden_size=config["hidden_size"], dropout=config["dropout"])`, where config comes from results.json. For previous 512-unit checkpoints, pass `hidden_size=512, dropout=0.1`. The new default head is incompatible with their dimensions.

Manual threshold modes are `global`, `per_category`, and `optimize_macro_f1`. Automatic tuning uses validation predictions from the restored checkpoint and stores eight thresholds in category order. During checkpoint selection, automatic mode uses the fixed global threshold. `THRESHOLD_BETA=1.0` maximizes per-category F1. Values below 1 favor precision and values above 1 favor recall. W&B and `results.json` record the mode, beta, global threshold, and final category thresholds.

The notebook records per-run recall in `comparison.json`, seed variability in `aggregate_comparison.json`, and the decision in `champion_selection.json`. To run the separate final test, enter the accepted champion's experiment ID in the optional final-test cell. The cell checks the dataset fingerprint and refuses to overwrite an existing `test_results.json` in the same session.
