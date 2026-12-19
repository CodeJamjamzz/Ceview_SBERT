"""Lightweight offline checks; uses a tiny fake backbone, never real SBERT training."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch, MagicMock

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from model.model import get_model
from model.evaluate import collect_predictions, optimize_class_thresholds
from model.report import write_report


class TinyBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=4)
        self.embedding = nn.Embedding(10, 4)
        self.dropout = nn.Dropout(0.5)
        self.encoder = nn.Module()
        self.encoder.layer = nn.ModuleList([nn.Linear(4, 4) for _ in range(3)])

    def forward(self, input_ids, attention_mask):
        output = self.dropout(self.embedding(input_ids))
        for layer in self.encoder.layer:
            output = layer(output)
        return (output,)


class ExperimentTests(unittest.TestCase):
    def batch(self):
        item = {f'{field}_{kind}': torch.ones(3, dtype=torch.long)
                for field in ('story', 'services')
                for kind in ('input_ids', 'attention_mask')}
        item['labels'] = torch.tensor([1., 0., 1., 0., 0., 0., 0., 0.])
        return item

    @patch('model.model.AutoModel.from_pretrained', side_effect=lambda *a, **k: TinyBackbone())
    def test_architectures_and_loss(self, mocked):
        for architecture in ('A', 'B', 'C', 'D', 'E', 'F'):
            model = get_model(architecture)
            model.train()
            self.assertFalse(model.sbert.training)
            self.assertTrue(model.classifier.training)
            trainable_backbone = [p for p in model.sbert.parameters() if p.requires_grad]
            self.assertEqual(bool(trainable_backbone), architecture in ('D', 'E'))
            batch = next(iter(DataLoader([self.batch(), self.batch()], batch_size=2)))
            labels = batch.pop('labels')
            output = model(**batch)
            self.assertEqual(tuple(output.shape), (2, 8))
            criterion = nn.BCEWithLogitsLoss() if architecture in ('A', 'D', 'E', 'F') else nn.BCELoss()
            criterion(output, labels).backward()
            self.assertIsNotNone(model.classifier[0].weight.grad)
            self.assertIsNone(model.sbert.embedding.weight.grad)
            self.assertEqual(any(isinstance(layer, nn.LayerNorm) for layer in model.classifier),
                             architecture in ('C', 'D', 'E', 'F'))
            if architecture in ('D', 'E'):
                self.assertTrue(any(p.grad is not None for p in trainable_backbone))
            loss, targets, probabilities = collect_predictions(model, DataLoader([self.batch()]), criterion)
            self.assertTrue(np.isfinite(loss))
            self.assertTrue(np.all((probabilities >= 0) & (probabilities <= 1)))
            expected = model(**{key: value[:1] for key, value in batch.items()}).detach()
            if architecture in ('A', 'D', 'E', 'F'):
                expected = expected.sigmoid()
            np.testing.assert_allclose(probabilities, expected.numpy(), rtol=1e-6)

    def test_threshold_changes_metrics(self):
        from model.evaluate import classification_metrics
        targets = np.array([[1, 0], [0, 1]])
        probabilities = np.array([[0.45, 0.1], [0.1, 0.45]])
        self.assertEqual(classification_metrics(targets, probabilities)["f1_macro"], 0)
        self.assertEqual(classification_metrics(targets, probabilities, 0.4)["f1_macro"], 1)
        with self.assertRaises(ValueError):
            classification_metrics(targets, probabilities, 1.1)
        thresholds = optimize_class_thresholds(targets, probabilities)
        self.assertEqual(thresholds.shape, (2,))
        self.assertEqual(classification_metrics(targets, probabilities, thresholds)["f1_macro"], 1)

    def test_threshold_optimization_can_prioritize_minimum_recall(self):
        targets = np.array([[1], [1], [0], [0], [0], [0]])
        probabilities = np.array([[0.9], [0.3], [0.4], [0.4], [0.4], [0.4]])
        unconstrained = optimize_class_thresholds(targets, probabilities, candidates=[0.2, 0.5])
        constrained = optimize_class_thresholds(targets, probabilities, candidates=[0.2, 0.5],
                                                minimum_recall=0.7)
        np.testing.assert_allclose(unconstrained, [0.5])
        np.testing.assert_allclose(constrained, [0.2])

    def test_run_names_distinguish_threshold_experiments(self):
        from model.train import build_run_name
        global_name = build_run_name('D', 42, 'global', 0.4, None, 1.0,
                                     256, 0.3, 'auto', 'timestamp')
        per_category_name = build_run_name('D', 42, 'per_category', 0.5,
                                           [0.4] * 8, 1.0, 256, 0.3,
                                           'auto', 'timestamp')
        self.assertIn('D_seed-42_thr-global-0p4_h-256_drop-0p3_loss-auto', global_name)
        self.assertIn('thr-percat-0p4-0p4-0p4-0p4-0p4-0p4-0p4-0p4', per_category_name)
        self.assertNotEqual(global_name, per_category_name)

    def test_weighted_bce_uses_training_counts_and_weights_only_positives(self):
        from model.train import build_loss, training_positive_weights

        labels = torch.zeros((8, 8))
        labels[0, :3] = 1
        labels[1:5, 0] = 1
        labels[1:4, 2] = 1
        row_data = [{"labels": row} for row in labels]
        weight_config = training_positive_weights(row_data)
        self.assertEqual(weight_config["positive_weights"], [1.0, 5.0, 1.0] + [1.0] * 5)
        target = labels[:1]
        logits = torch.zeros_like(target)
        expected = nn.functional.binary_cross_entropy_with_logits(
            logits, target, pos_weight=torch.tensor(weight_config["positive_weights"])
        )
        for outputs_logits in (True, False):
            criterion = build_loss(SimpleNamespace(outputs_logits=outputs_logits), "weighted_bce",
                                   positive_weights=weight_config["positive_weights"])
            outputs = logits if outputs_logits else logits.sigmoid()
            torch.testing.assert_close(criterion(outputs, target), expected)

    def test_report(self):
        result = {'config': {'architecture_type': 'A', 'seed': 42, 'threshold': 0.5, 'example': '<script>'},
                  'history': [{'epoch': 1, 'train_loss': 0.7, 'val_loss': 0.6, 'val_f1_macro': 0.2}],
                  'best_epoch': 1, 'seconds': 1.0, 'metrics': {'val_loss': 0.6}, 'wandb_url': ''}
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'A_report.html'
            write_report(result, np.zeros((2, 8)), np.zeros((2, 8)), path)
            content = path.read_text(encoding='utf-8')
            self.assertIn('&lt;script&gt;', content)
            self.assertNotIn('<script>', content)
            self.assertEqual(content.count('data:image/png;base64,'), 2)
            self.assertIn('Validation results by category', content)

    @patch('model.model.AutoModel.from_pretrained', side_effect=lambda *a, **k: TinyBackbone())
    def test_training_saves_checkpoint_and_report(self, mocked):
        from model.train import train_model
        loader = DataLoader([self.batch(), self.batch()], batch_size=2)
        with tempfile.TemporaryDirectory() as temp:
            run = MagicMock()
            run.url = ''
            with patch('model.train.wandb.init', return_value=run), patch('model.train.__file__', str(Path(temp) / 'model/train.py')):
                for architecture in ('A', 'B', 'C', 'D', 'E', 'F'):
                    trained = train_model(loader, loader, num_epochs=1, architecture=architecture,
                                          output_dir=temp, wandb_mode='disabled', threshold=0.4,
                                          threshold_mode=('optimize_macro_f1'
                                                          if architecture == 'F' else 'global'))
                    result = trained.experiment_result
                    folder = Path(result['run_directory'])
                    self.assertTrue((folder / 'best_model.pth').exists())
                    self.assertTrue((folder / f'{architecture}_report.html').exists())
                    self.assertEqual(result['best_epoch'], 1)
                    self.assertEqual(result['config']['threshold'], 0.4)
                    self.assertEqual(result['config']['threshold_mode'],
                                     'optimize_macro_f1' if architecture == 'F' else 'global')
                    self.assertEqual(run.summary.update.call_args.args[0]['threshold'], 0.4)
                    self.assertEqual(result['config']['hidden_size'], 256)
                    self.assertEqual(result['config']['dropout'], 0.3)
                    self.assertEqual(result['config']['weight_decay'], 0.01)
                    self.assertEqual(result['config']['optimizer'],
                                     'AdamW' if architecture in ('C', 'D', 'E', 'F') else 'Adam')
                    self.assertEqual(result['config']['unfrozen_backbone_layers'],
                                     {'D': 1, 'E': 2}.get(architecture, 0))
                    self.assertEqual(result['config']['backbone_learning_rate'],
                                     1e-5 if architecture in ('D', 'E') else None)
                    self.assertEqual(result['config']['loss_function'],
                                     'BCEWithLogitsLoss' if architecture in ('A', 'D', 'E', 'F') else 'BCELoss')
                    self.assertEqual(result['config']['category_thresholds'] is not None,
                                     architecture == 'F')
                    self.assertEqual(json.loads((folder / 'results.json').read_text())['status'], 'completed')
            self.assertEqual(run.finish.call_count, 6)

    def test_business_group_sampling_and_targeted_weights(self):
        from model.preprocessing import BusinessGroupSampler, TourismDataset
        from model.train import training_positive_weights, WeightedBCELoss

        dataset = TourismDataset.__new__(TourismDataset)
        dataset.num_classes = 8
        dataset.data = [
            {"business_name": "Hotel", "labels": ["Urban & City"]},
            {"business_name": " hotel ", "labels": ["Urban & City"]},
            {"business_name": "Museum", "labels": ["Cultural & Heritage"]},
        ]
        sampler = BusinessGroupSampler(dataset, 42)
        for _ in range(4):
            indices = list(sampler)
            self.assertEqual(len(indices), 2)
            self.assertIn(2, indices)
            self.assertEqual(sum(i in (0, 1) for i in indices), 1)
        weights = training_positive_weights(dataset, 2, {"Urban & City": 3}, group_balanced=True)
        self.assertEqual(weights["training_label_counts"]["Urban & City"]["positive"], 1)
        self.assertEqual(weights["positive_weights"][4], 3)
        self.assertEqual(weights["positive_weights"][2], 1)
        criterion = WeightedBCELoss(True, [1] * 8, [1, 1, 1.15, 1, 1.25, 1, 1, 1])
        self.assertAlmostEqual(criterion.label_multipliers.mean().item(), 1.0, places=6)
        self.assertGreater(criterion.label_multipliers[4], criterion.label_multipliers[0])

    def test_threshold_precision_and_recall_constraints(self):
        targets = np.zeros((4, 8))
        targets[:2, 4] = 1
        probabilities = np.zeros((4, 8))
        probabilities[:, 4] = [0.9, 0.7, 0.6, 0.2]
        thresholds = optimize_class_thresholds(
            targets, probabilities, candidates=[0.5, 0.65, 0.8],
            minimum_recall={"Urban & City": 1.0}, minimum_precision={"Urban & City": 1.0},
        )
        self.assertAlmostEqual(thresholds[4], 0.65)
        fallback = optimize_class_thresholds(
            targets, probabilities, candidates=[0.5, 0.8],
            minimum_recall={"Urban & City": 1.0}, minimum_precision={"Urban & City": 1.0},
        )
        self.assertAlmostEqual(fallback[4], 0.5)

    def test_grouped_calibration_folds_hold_out_each_business_once(self):
        from model.preprocessing import grouped_calibration_folds

        records = [{"business_name": f"Business {i}", "labels": ["Urban & City"]}
                   for i in range(10) for _ in range(2)]
        folds = grouped_calibration_folds(records, fold_count=3)
        self.assertEqual(len(folds), 3)
        self.assertEqual(len(set.union(*folds)), 10)
        self.assertEqual(sum(map(len, folds)), 10)
        self.assertTrue(all(folds))

    @patch('model.model.AutoModel.from_pretrained', side_effect=lambda *a, **k: TinyBackbone())
    def test_v3_training_exports_ordered_diagnostics(self, mocked):
        from model.preprocessing import TourismDataset
        from model.train import train_model

        def tokenizer(text, **kwargs):
            return {"input_ids": torch.ones((1, 3), dtype=torch.long),
                    "attention_mask": torch.ones((1, 3), dtype=torch.long)} if kwargs.get("return_tensors") else {"input_ids": [1, 1, 1]}

        records = [{"row_id": index, "business_name": name, "business_story": "Story", "services": "Tours", "labels": [label]}
                   for index, (name, label) in enumerate((("Hotel", "Urban & City"), ("Hotel", "Urban & City"), ("Museum", "Cultural & Heritage")))]
        with patch('model.preprocessing.AutoTokenizer.from_pretrained', return_value=tokenizer):
            dataset = TourismDataset(records)
        loader = DataLoader(dataset, batch_size=2, shuffle=False)
        with tempfile.TemporaryDirectory() as temp:
            run = MagicMock(url='')
            with patch('model.train.wandb.init', return_value=run), patch('model.train.__file__', str(Path(temp) / 'model/train.py')):
                model = train_model(loader, loader, num_epochs=1, architecture='E', group_balanced=True,
                                    loss_function='weighted_bce', positive_weight_overrides={'Urban & City': 3},
                                    label_loss_multipliers={'Cultural & Heritage': 1.15}, output_dir=temp,
                                    threshold_mode='optimize_macro_f1', calibration_thresholds=[0.4] * 8)
            result = model.experiment_result
            self.assertEqual(result['config']['effective_train_samples_per_epoch'], 2)
            self.assertEqual(result['config']['category_thresholds'], [0.4] * 8)
            self.assertEqual(result['validation_group_count'], 2)
            predictions = json.loads((Path(result['run_directory']) / 'validation_predictions.json').read_text())
            self.assertEqual([row['row_id'] for row in predictions['rows']], [0, 1, 2])
            self.assertEqual(predictions['first_description_count'], 2)

    def test_notebook_matches_modules(self):
        root = Path(__file__).resolve().parents[1]
        notebook = json.loads((root / 'training/train_model.ipynb').read_text(encoding='utf-8'))
        count = 0
        for cell in notebook['cells']:
            source = ''.join(cell['source'])
            if source.startswith('%%writefile '):
                header, body = source.split('\n', 1)
                self.assertEqual(body, (root / header.removeprefix('%%writefile ')).read_text(encoding='utf-8'))
                compile(body, header, 'exec')
                count += 1
            elif cell['cell_type'] == 'code':
                compile('\n'.join(line for line in source.splitlines() if not line.startswith('%')), '<notebook>', 'exec')
        self.assertEqual(count, 5)


if __name__ == '__main__':
    unittest.main()
