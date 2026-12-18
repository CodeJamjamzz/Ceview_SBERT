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
