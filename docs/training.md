# Training Workflow

## Environment
Run real SBERT training only in Google Colab. Local checks use a tiny fake backbone. Never train on the test set or commit model weights.

## Business CSV dataset
The active source is `dataset/Business Classification Data.csv`, updated from `Business Classification Data - Sheet1 (1).csv`. It contains 1,095 rows: 783 train, 82 validation, 222 test, and 8 excluded duplicates. All business fields and binary labels match the supplied file; only split assignments changed.

The import restored 64 previous test businesses from the supplied validation pool to test. It regrouped the remaining 865 development rows by normalized business name and split them 90/10 using seed 42 and the alphabetically first category as the stratification proxy. Previously held-out businesses never enter training or validation. The CSV stores the resulting explicit assignments.

The loader accepts `split` and `Out of Scope` as aliases for the legacy split header and `OUT_OF_SCOPE`. There are 66 positive out-of-scope examples: 45 train, 5 validation, and 16 test. Blank, nonbinary, all-zero, or contradictory labels raise errors.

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
- For legacy `Only training` / `Testing` files, reserve Testing and split Only training businesses 90/10 by group with seed 42.
- Use the updated repository CSV in Colab, not the original Downloads copy. The loader cannot infer previous test membership from an arbitrary upload.
- Validation has positive support for all eight classes, but only five out-of-scope examples. Interpret category metrics cautiously.

Use `training/data_analysis.ipynb` to inspect inputs, assigned splits, and category counts. Training always requires reviewed labels, including on reserved test records, but test records never enter the experiment training or validation loop.

## Architecture experiments and HTML reports

Upload `training/train_model.ipynb` to Google Colab and select a GPU runtime. The notebook includes the current Python modules, accepts your uploaded labeled CSV, and prompts for your own W&B login and optional Google Drive mount. It does not require pushing a branch before uploading the notebook.

- Select `A`, `B`, `C`, or `ALL`. `ALL` trains sequentially using the same data split.
- A uses ReLU and raw logits with BCEWithLogitsLoss and Adam with weight decay 0.01. The screenshot did not specify its optimizer or loss; these are implementation defaults.
- B uses GELU and Sigmoid with BCELoss and Adam with weight decay 0.01.
- C adds LayerNorm after GELU and uses Sigmoid, BCELoss, and AdamW (weight decay 0.01).
- Every variant freezes SBERT and keeps its dropout disabled, while the classification head trains normally.
- Change `SEEDS` to repeat each architecture. The default is `[42]`; seeds improve repeatability but do not guarantee identical results across hardware or software.
- The split groups training records by normalized business name and uses the alphabetically first category in each group as a stratification proxy. It does not guarantee exact proportions for every label.
- Each run saves `best_model.pth`, `results.json`, and `{architecture_type}_report.html` in a unique architecture/seed/time folder. Minimum validation loss determines the checkpoint and early stopping.
- Reports contain configuration, training and validation loss curves, validation macro F1 curves, per-category metrics, confusion matrices, duration, parameter counts, and a W&B link when available. Final training metrics use the restored checkpoint with dropout disabled.
- The notebook also saves dataset fingerprint/split records, a comparison table, and a downloadable report archive. Google Drive storage is enabled by default to preserve checkpoints after runtime disconnection.
- Experiment reports do not evaluate the test set. Choose the final model using validation results before conducting a separate final test.

Load a checkpoint with its matching `get_model(architecture="A")`, `"B"`, or `"C"` configuration. A outputs logits; apply sigmoid before thresholding. B and C already return probabilities. The inference helper applies sigmoid for A and accepts probabilities from B and C.

The notebook bundles copies of `model.py`, `preprocessing.py`, `evaluate.py`, `report.py`, and `train.py`. Keep those cells synchronized when changing the source modules. Run `python -m unittest training.test_inputs training.test_experiments -v` for offline checks using a tiny fake backbone, without downloading SBERT or running heavy training.

## Regularization and thresholds
The default head uses 256 hidden units, dropout 0.3, and weight decay 0.01. SBERT remains frozen and early stopping still restores the minimum-validation-loss checkpoint. These are starting settings, not measured improvements. Compare against the previous 512-unit, 0.1-dropout baseline using validation and several seeds.

Set `HIDDEN_SIZE`, `DROPOUT`, `WEIGHT_DECAY`, and `THRESHOLD` in the Colab settings cell. The scalar threshold defaults to 0.5 and controls validation/training metrics and HTML reports, not the loss or checkpoint criterion. Tune it on validation only and use the same threshold in `predict_business(..., threshold=0.4)`. A lower threshold generally selects more labels; inspect both precision and recall. Category-specific thresholds are not implemented.

Reload checkpoints with `get_model(architecture=config["architecture_type"], hidden_size=config["hidden_size"], dropout=config["dropout"])`, where config comes from results.json. For previous 512-unit checkpoints, pass `hidden_size=512, dropout=0.1`. The new default head is incompatible with their dimensions.

W&B records the threshold value, global mode, strict `probability > threshold` comparison, and manual selection method in run configuration. The run summary also includes the threshold alongside final validation metrics. Set `WANDB_MODE = "online"` and sign in in Colab to upload these details.
