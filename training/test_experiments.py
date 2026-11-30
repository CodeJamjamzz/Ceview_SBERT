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
from model.evaluate import collect_predictions
from model.report import write_report


class TinyBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=4)
        self.embedding = nn.Embedding(10, 4)
        self.dropout = nn.Dropout(0.5)

    def forward(self, input_ids, attention_mask):
        return (self.dropout(self.embedding(input_ids)),)


class ExperimentTests(unittest.TestCase):
    def batch(self):
        item = {f'{field}_{kind}': torch.ones(3, dtype=torch.long)
                for field in ('story', 'services')
                for kind in ('input_ids', 'attention_mask')}
        item['labels'] = torch.tensor([1., 0., 1., 0., 0., 0., 0., 0.])
        return item

    @patch('model.model.AutoModel.from_pretrained', side_effect=lambda *a, **k: TinyBackbone())
    def test_architectures_and_loss(self, mocked):
        for architecture in ('A', 'B', 'C'):
            model = get_model(architecture)
            model.train()
            self.assertFalse(model.sbert.training)
            self.assertTrue(model.classifier.training)
            self.assertTrue(all(not p.requires_grad for p in model.sbert.parameters()))
            batch = next(iter(DataLoader([self.batch(), self.batch()], batch_size=2)))
            labels = batch.pop('labels')
            output = model(**batch)
            self.assertEqual(tuple(output.shape), (2, 8))
            criterion = nn.BCEWithLogitsLoss() if architecture == 'A' else nn.BCELoss()
            criterion(output, labels).backward()
            self.assertIsNotNone(model.classifier[0].weight.grad)
            self.assertIsNone(model.sbert.embedding.weight.grad)
            self.assertEqual(any(isinstance(layer, nn.LayerNorm) for layer in model.classifier), architecture == 'C')
            loss, targets, probabilities = collect_predictions(model, DataLoader([self.batch()]), criterion)
            self.assertTrue(np.isfinite(loss))
            self.assertTrue(np.all((probabilities >= 0) & (probabilities <= 1)))
            expected = model(**{key: value[:1] for key, value in batch.items()}).detach()
            if architecture == 'A':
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
                for architecture in ('A', 'B', 'C'):
                    trained = train_model(loader, loader, num_epochs=1, architecture=architecture,
                                          output_dir=temp, wandb_mode='disabled', threshold=0.4)
                    result = trained.experiment_result
                    folder = Path(result['run_directory'])
                    self.assertTrue((folder / 'best_model.pth').exists())
                    self.assertTrue((folder / f'{architecture}_report.html').exists())
                    self.assertEqual(result['best_epoch'], 1)
                    self.assertEqual(result['config']['threshold'], 0.4)
                    self.assertEqual(result['config']['threshold_mode'], 'global')
                    self.assertEqual(run.summary.update.call_args.args[0]['threshold'], 0.4)
                    self.assertEqual(result['config']['hidden_size'], 256)
                    self.assertEqual(result['config']['dropout'], 0.3)
                    self.assertEqual(result['config']['weight_decay'], 0.01)
                    self.assertEqual(result['config']['optimizer'], 'AdamW' if architecture == 'C' else 'Adam')
                    self.assertEqual(json.loads((folder / 'results.json').read_text())['status'], 'completed')
            self.assertEqual(run.finish.call_count, 3)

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
