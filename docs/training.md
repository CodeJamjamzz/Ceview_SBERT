# Training Workflow

## Environment
Run real SBERT training only in Google Colab. Local checks use a tiny fake backbone. Never train on the test set or commit model weights.

## Business CSV dataset
The active source is `dataset/Business Classification Data.csv`, copied unchanged from the supplied survey CSV. The old consolidated JSON is historical and is not loaded by the training notebook. No old description/UVP conversion is performed.

The CSV has 586 records: 371 marked `Only training` and 215 marked `Testing`. It matches the supplied `Business Classification Data - Sheet1.csv` byte for byte. Seven category columns use `0` and `1` to specify the reviewed labels; the loader preserves those assignments without relabeling. All rows have at least one positive category.

Use the exact seven category names from `docs/model.md` as column headers. An optional `OUT_OF_SCOPE` binary column supports explicit out-of-scope examples, but the supplied file has none. Its eighth target is therefore zero throughout this dataset; this dataset alone does not provide positive training examples for detecting out-of-scope businesses. Blank, nonbinary, all-zero, or contradictory labels raise errors.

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
- Keep every `Testing` row held out for the final evaluation, never training or model selection.
- Split `Only training` businesses 90/10 into training and validation using seed 42 and the alphabetically first label per business group as the stratification proxy.
- Keep repeated normalized business names together within the training/validation split. Reject any business name assigned to both training and testing.
- The supplied CSV repeats five business names within Testing. These rows remain unchanged; review whether they represent distinct examples before final evaluation, since repeated examples can influence metrics.
- Fail clearly if labels or category counts cannot support the stratified split; do not silently fall back to another dataset or split.

Use `training/data_analysis.ipynb` to inspect inputs, assigned splits, and category counts. Training always requires reviewed labels, including on reserved test records, but test records never enter the experiment training or validation loop.

## Architecture experiments and HTML reports

Upload `training/train_model.ipynb` to Google Colab and select a GPU runtime. The notebook includes the current Python modules, accepts your uploaded labeled CSV, and prompts for your own W&B login and optional Google Drive mount. It does not require pushing a branch before uploading the notebook.

- Select `A`, `B`, `C`, or `ALL`. `ALL` trains sequentially using the same data split.
- A uses ReLU and raw logits with BCEWithLogitsLoss and Adam. The screenshot did not specify its optimizer or loss; these are implementation defaults.
- B uses GELU and Sigmoid with BCELoss and Adam.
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
