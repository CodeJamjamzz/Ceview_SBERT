# Ceview SBERT Model Improvement Plan, Version 3

## 1. Objective

Improve Urban & City and Cultural & Heritage classification while preserving the performance of the other six labels. Build on the leading Version 2 architecture E configuration and meet all five production readiness targets across repeated runs before accepting a checkpoint for held-out testing.

### Version 2 reference results

| Metric | Production target | Leading V2 configuration | Status |
|---|---:|---:|---|
| Mean validation macro F1 | ≥ 90% | 91.07% | Met |
| Minimum validation macro precision across seeds | ≥ 90% | 91.87% | Met |
| Minimum category recall across seeds | ≥ 75% | 72.73% | Improve |
| Maximum training-validation macro F1 gap | ≤ 5 pp | 5.48 pp | Improve |
| Validation macro F1 standard deviation | ≤ 2 pp | 0.16 pp | Met |

The leading configuration used seeds 42, 123 and 2026. The provided category report matches the recorded seed 123 aggregate (91.29% macro F1, 91.87% macro precision, 77.27% minimum recall). Its category results give the following starting point.

| Category | Precision | Recall | F1 | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|
| Urban & City | 80.95% | 77.27% | 79.07% | 17 | 4 | 5 |
| Cultural & Heritage | 91.67% | 81.48% | 86.28% | 22 | 2 | 5 |

Urban & City recalled 16 of 22 positive rows in each of seeds 42 and 2026, and 17 in seed 123. Recovering one missed positive in each weaker seed would reach 77.27% recall, above the global 75% floor. Improving precision is also important because the current seed predicts four false positives. Cultural & Heritage primarily needs stronger coverage of its positive cases.

### V3 category improvement targets

These additional development goals guide candidate selection. Evaluate them on the existing validation split across all three seeds.

| Category | Precision goal | Recall goal | F1 goal |
|---|---:|---:|---:|
| Urban & City | ≥ 85% | ≥ 85% | ≥ 85% |
| Cultural & Heritage | ≥ 90% | ≥ 88% | ≥ 89% |

At current validation support, Urban & City can achieve the combined goals by correctly identifying at least 19 of 22 positives with at most three false positives when exactly 19 are identified (86.36% precision and recall). Cultural & Heritage can achieve its goals by correctly identifying at least 24 of 27 positives with at most two false positives when exactly 24 are identified (92.31% precision, 88.89% recall and 90.57% F1). These counts describe practical targets for the existing validation set. The overall production criteria remain the acceptance requirements.

## 2. Dataset audit

Source: `dataset/tourism-classification-enhanced-balanced.csv`. The current dataset contains 1,380 rows, including 1,093 training, 121 validation, 158 test and eight excluded duplicates. The audit uses only training and validation labels and business descriptions. Reserved test membership remains fixed.

| Category | Training rows | Distinct training names | Validation rows | Distinct validation names |
|---|---:|---:|---:|---:|
| Coastal & Island | 186 | 108 | 21 | 16 |
| Adventure & Nature | 197 | 118 | 22 | 14 |
| Cultural & Heritage | 241 | 157 | 27 | 15 |
| Theme Parks / Entertainment | 184 | 133 | 20 | 13 |
| Urban & City | 196 | 148 | 22 | 13 |
| Culinary & Gastronomy | 167 | 107 | 18 | 14 |
| Accommodation & Staycation | 345 | 204 | 38 | 29 |
| OUT_OF_SCOPE | 99 | 99 | 11 | 11 |

Distinct names use case-insensitive, trimmed business names. Category counts overlap because classification is multilabel. There are 778 training and 86 validation business-name groups. Of these, 315 training groups and 35 validation groups have two rows each. No exact duplicate rows or inconsistent label vectors within a same-name group were found in either split. Some paired rows describe the same business at different lengths, such as the full and abbreviated Star City descriptions. This makes business-level diversity and group-aware measurement important.

### 2.1 Urban & City

| Observed finding | Implication |
|---|---|
| 103 of 196 training positives have only the Urban label, versus just 5 of 22 validation positives. | Validation contains more overlapping labels (77.3% versus 47.4% of training positive rows). |
| Training overlaps include 36 Accommodation, 33 Cultural, 30 Culinary and 22 Theme Parks rows. | The classifier must distinguish independent urban experiences from services offered by these businesses. |
| Of 14 training rows whose business type contains `city hotel`, 12 carry Urban; all 5 containing `business hotel` lack Urban. | Review the boundary between urban experiences and city-based accommodation. These counts alone cannot establish labeling errors. |
| All 28 rows with `shopping mall` and all 17 with `observation deck` in their type carry Urban. | Familiar business types provide clear examples, but broad coverage of urban tourism needs additional experiences and realistic counterexamples. |

At business level, 57 of 148 Urban training groups are multilabel, compared with 10 of 13 validation groups. A model relying on location or obvious business types may struggle with overlapping offerings. This is a hypothesis to verify with predictions and annotations.

### 2.2 Cultural & Heritage

| Observed finding | Implication |
|---|---|
| 241 training positives come from 157 distinct business names. | The label already has substantial representation. Add underrepresented experiences and review label consistency before increasing total rows. |
| 89 of 94 training rows containing `museum` in the business type carry Cultural. | Museums are a strong contextual signal, but wax, bubble, and illusion museums demonstrate important entertainment boundaries. |
| 22 of 28 rows containing `heritage` and 7 of 11 containing `historic` in the business type carry Cultural. | The contribution of historical interpretation, traditions, and cultural programming needs consistent annotation. |
| Cultural overlaps most frequently with Culinary (51 rows), Accommodation (42), and Urban (33). | Heritage dining, historic lodging, cultural districts and commercial tourist attractions require explicit multilabel criteria. |

These are descriptive findings. Identifying actual false positives and false negatives requires predictions from the V2 checkpoint.

## 3. Dataset improvements

### 3.1 Establish consistent annotation rules

Use the existing category contract in `docs/model.md` and adopt a short set of examples for the following decisions.

| Situation | Urban & City | Cultural & Heritage |
|---|---|---|
| City hotel providing accommodation and routine amenities | Apply only if a meaningful urban tourism experience is offered. | Apply only if the property provides a cultural or heritage experience. |
| Shopping district, observation deck, urban walking tour | Apply when urban exploration, shopping or city sightseeing is central. | Apply when historic interpretation, architecture, cultural activities or heritage experiences are substantive. |
| Restaurant or food market | Apply if the destination offers a meaningful city exploration or market experience. | Apply if the experience meaningfully introduces local traditions, historic foodways or cultural interpretation. Culinary may also apply. |
| Museums, galleries and historic buildings | Apply when an independent urban experience is part of the offering. | Apply for meaningful historical, cultural, artistic, religious or educational interpretation. |
| Theme parks, wax or illusion museums | Apply when the experience meaningfully includes urban tourism offerings. | Apply when cultural or historical interpretation is substantive. |
| Heritage hotel or historic neighborhood | Apply where city experiences are intentionally provided. | Apply where guests can engage with heritage, guided interpretation, exhibits or traditions. |

Review existing training examples against these guidelines, especially city hotels, ordinary restaurants, amusement venues and heritage-branded properties. Preserve the multilabel nature of the task. Record the business name, original labels, reviewed labels, evidence from the description, reviewer and reason for each correction. Use a second reviewer for ambiguous cases and resolve disagreements before training.

### 3.2 Develop a targeted training-only collection

Collect an initial 100–150 new distinct business identities with verified offerings, excluding any identity or alias in an existing validation or test split. Review all eight labels for each record. The proposed quotas are starting points and can overlap for multilabel businesses.

| Collection target | New distinct businesses | Desired diversity |
|---|---:|---|
| Urban positives | 40–55 | Urban walking tours, city transport sightseeing, public markets, creative districts, shopping and mixed-use destinations, city viewpoints and nightlife. Include both single-label and overlapping experiences. |
| Cultural positives | 35–45 | Heritage walks, living traditions, artisan workshops, indigenous cultural experiences, religious heritage, festivals, architecture tours, small galleries and community museums. |
| Hard negatives and ambiguous boundary cases | 25–40 | City-based routine hotels, ordinary restaurants, contemporary entertainment with museum-style branding, historic-branded properties with routine lodging, and commercial venues near landmarks. |

Select businesses independently of particular validation errors. Prioritize local Philippine tourism businesses alongside diverse international descriptions. Write truthful descriptions that capture guest activities, facilities and specific services. Avoid adding generic category phrases merely to make classification easier. Use naturally varied vocabulary and maintain the existing seven survey input fields and eight binary category columns.

Review evidence in original business descriptions before assigning labels. Add one primary record per new business first. If short versions are useful, create them afterward for a controlled augmentation run and keep every version in the same training group. Track source provenance, description variant and label review in a companion audit record.

### 3.3 Control description variants and class balance

Compare two training treatments with the same underlying business population: current row-level training and group-balanced training. For group-balanced training, select one description per business per epoch or weight each description by `1 / group_size` and normalize the batch loss. This limits the advantage of businesses represented by multiple descriptions while retaining their linguistic diversity. Calculate class-frequency weights on the matching effective training units.

The current training distribution has 196 Urban and 241 Cultural positive rows. Under V2 weighted BCE with cap 2, both labels already hit the cap (negative-to-positive ratios of about 4.58 and 3.54). Additional uniform upweighting would also affect other labels. V3 should compare controlled label-specific weights only after data review.

### 3.4 Preserve evaluation integrity

Keep the existing validation records and their labels as the V2 comparison benchmark. If a separate annotation audit finds genuine validation-label errors, document each correction and report both original and reviewed metrics with separate fingerprints. Do not change validation membership or labels to make results pass. Keep all 158 test records reserved and exclude duplicate or related business identities from any new training record.

Report per-row metrics for historical comparability and group-aware metrics that give each distinct validation business equal weight. For an additional check, score the predetermined primary description of each validation business and report short-description performance separately. The 22 Urban validation rows represent just 13 distinct names, so one underlying business can affect multiple reported errors. Report support and uncertainty accordingly.

## 4. Model and training improvements

### 4.1 Retain the leading Version 2 configuration as the control

| Parameter | Starting value |
|---|---|
| Architecture | E, final two SBERT layers trainable |
| Hidden size | 128 |
| Dropout | 0.60 |
| Weight decay | 0.05 |
| Classifier learning rate | `1e-4` |
| Backbone learning rate | `2e-5` |
| Batch size | 16 |
| Patience | 3 |
| Maximum epochs | 20 |
| Loss | Weighted BCE, cap 2 |
| Selection metric | `val_f1_macro` at global threshold 0.5 |
| Threshold optimization | Per-category F1, current V2 procedure |
| Seeds | 42, 123, 2026 |

### 4.2 Diagnose before changing the model

Export development predictions for the control checkpoint including row identity, business group, true label vector, scores, thresholds and predicted label vector. Create an error table for all eight categories with TP, FP, FN and TN, then inspect Urban and Cultural errors alongside co-occurring labels. Check whether errors occur in both descriptions of a business or only abbreviated ones. Measure precision-recall curves and average precision, and compare scores before and after per-category tuning. Record false-positive and false-negative scores near the decision threshold.

Test these hypotheses with the error records: incidental city-location cues, missing heritage cues in short descriptions, helpful experiences truncated in long stories, and confusion on overlapping labels. Inspect tokenized lengths for both 128-token input fields, including the proportion truncated by label. The screenshot alone does not identify which businesses were misclassified.

### 4.3 Targeted loss and regularization experiments

After selecting the best data treatment, compare the following one-factor changes against E. Retain all other settings from the control in each comparison.

| Experiment | Candidate settings | Motivation |
|---|---|---|
| Urban positive weight | 2.5 and 3.0, other labels retain cap-2 weights | Improve recall for missed Urban positives. Reject if precision deteriorates beyond goals. |
| Cultural positive weight | 2.5, other labels retain cap-2 weights | Test whether modest emphasis recovers heritage positives. |
| Targeted label loss multiplier | Urban 1.25, Cultural 1.15, other labels 1.0 | Increase contribution of positive and negative errors for weak labels, useful when both precision and recall matter. Normalize the loss scale. |
| Checkpoint selection | Unweighted `val_bce` in place of `val_f1_macro` | Test smoother checkpoint selection and probability generalization. |
| Backbone learning rate | `1e-5` and `5e-6` | Reduce fine-tuning updates and assess whether the F1 gap decreases. |
| Weight decay | 0.10 | Test modest additional regularization alongside existing dropout. |
| Partial fine-tuning control | Architecture D, last SBERT layer trainable | Determine whether reduced trainable capacity preserves category quality and reduces the gap. |

Treat the loss changes as separate trials. Combine changes only after individual effects are measured. Record applied weights and all training settings. Existing training code supports standard global positive-weight caps; label-specific controls and group-balanced training require implementation before running these trials.

If diagnostics reveal meaningful input truncation, compare a compact story placing visitor experiences and offerings first against the current story template. A 192-token limit can be a secondary experiment if needed. Any input construction or length change must use identical preprocessing during training and inference and be stored in the checkpoint configuration. Preserve the two-input contract and eight output indices.

### 4.4 Improve threshold calibration

V2 optimized independent thresholds over 0.05–0.95 in 0.05 steps on the validation set. Keep this as the comparison method. For the strongest V3 configurations, compare it with thresholds calibrated from grouped out-of-fold predictions on the training pool. Use grouped multilabel folds, with all descriptions of a business assigned to one fold. Fit each fold only on its training portion, then pool held-out fold probabilities to select thresholds. Use a broader grid followed by a local 0.01 step refinement only on the calibration predictions.

For Urban, choose the highest F1 among candidate thresholds satisfying the 85% precision and 85% recall goals where feasible. For Cultural, use the 90% precision and 88% recall goals. For other categories require at least 75% recall where feasible. If no threshold satisfies the constraints, report the shortfall and use the best F1 among feasible recall candidates, documenting any constraint failure. Evaluate the fitted thresholds on the fixed validation benchmark and verify transfer to the refitted checkpoint. Compare fixed, calibrated and V2-style optimized metrics before selecting the configuration. Avoid test-set threshold tuning.

Out-of-fold calibration reduces direct tuning on the small validation benchmark, but it requires additional fits and may yield different score distributions from the final full-training checkpoint. Validate both approaches under the same seeds and select based on recorded results.

## 5. Experimental procedure

| Stage | Runs | Purpose |
|---|---:|---|
| 0. Reproduce control | 3 | Validate the V2 E configuration and generate error records for each seed. Reuse existing reports/predictions only if dataset, checkpoint and configuration match. |
| 1. Data ablation | 3 | Seed 42, compare reviewed training labels, reviewed plus new businesses, and reviewed plus new businesses with group-balanced training. Keep the original control available. |
| 2. Targeted model ablation | Up to 9 | Seed 42, run the isolated loss, checkpoint, learning-rate, decay and D controls in section 4.3 on the selected data treatment. |
| 3. Finalists | Up to 4 additional | Choose up to two strongest configurations on seed 42 and repeat with seeds 123 and 2026. |
| 4. Calibration and confirmation | Additional fold fits as needed | Compare calibration strategy on the finalists with consistent seeds, then rank using the production criteria. |
| 5. Final held-out evaluation | 1 | Evaluate the accepted checkpoint using locked thresholds and preprocessing. |

The initial budget is up to 19 training runs before optional grouped calibration. Add any diagnostic input experiment separately. Rank screening runs by validation macro F1 after imposing macro precision ≥90%, recall ≥75% in every category and F1 gap ≤5 pp. If the first screening seed fails, preserve its results for diagnosis. Advance only qualifying candidates. Within closely performing candidates favor improved Urban and Cultural F1 and lower validation BCE. All finalists must meet the production constraints across seeds.

## 6. Acceptance and final evaluation

| Requirement | V3 acceptance |
|---|---|
| Mean validation macro F1 | ≥ 90% across seeds 42, 123, 2026 |
| Validation macro precision | ≥ 90% in every seed |
| Minimum category recall | ≥ 75% for every category in every seed |
| Training-validation macro F1 gap | ≤ 5 percentage points in every seed, using the same saved thresholds on both sets |
| Macro F1 standard deviation | ≤ 2 percentage points across the three seeds, using the same definition as V2 |
| Urban & City and Cultural & Heritage | Track the category goals in section 1 for all seeds; document any remaining shortfall before acceptance. |

Use the same benchmark for the V2 and V3 row-level comparisons. Also report group-aware metrics, scores across seeds and category-level regression checks for every label. Investigate any remaining category performance regression and choose configurations that preserve the strong V2 categories. Require an eligible champion before using the test set. Record the selected checkpoint, fingerprint, architecture, loss, weights, preprocessing, seed, and thresholds. Perform one evaluation on the existing 158 reserved records and compare held-out macro F1, macro precision and minimum recall with the production targets. The training-validation gap and seed stability are development measurements.

## 7. Implementation and deliverables

1. Review Urban and Cultural annotation boundaries and collect a training-only extension. Save the V2 CSV unchanged and assign a versioned dataset filename and fingerprint.
2. Implement development prediction export, per-business evaluation and targeted loss controls. Add group-balanced training as an optional treatment.
3. Expose production targets and finalist criteria in the Colab experiment settings. The V2 implementation currently uses a 0.70 recall floor and 0.88 macro F1 target. Set these to 0.75 and 0.90 for V3 and add the 0.02 seed standard-deviation gate.
4. Synchronize bundled Notebook modules when Python code changes. Verify preprocessing, split isolation, weighting, reporting and candidate selection locally using lightweight tests. Run actual SBERT training in Colab.
5. Run the staged ablation and compare results using the existing experiment plan, comparison, aggregate comparison, champion selection and dataset split artifacts. Extend reporting with per-row development predictions, business-group metrics, class weights, annotation change logs, and V2-to-V3 deltas.
6. Lock the accepted configuration and run the final held-out test. If no configuration qualifies, log the failure and continue development without using the test set.

## References and project records

- [Version 2 experiment results and acceptance criteria](experimentation_methodology.md#version-2-experiment-results-and-research-interpretation)
- [Current training workflow](training.md)
- [Model contract and category definitions](model.md)
- [Backend integration contract](integration.md)
- [Version 2 training dataset](../dataset/tourism-classification-enhanced-balanced.csv)
- [Training implementation](../model/train.py), [preprocessing](../model/preprocessing.py), and [Colab notebook](../training/train_model.ipynb)
- User-provided validation report and production target screenshot.
