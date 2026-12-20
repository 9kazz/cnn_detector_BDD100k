import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from src.arch import DetectionCNN
from src.train.train import run_training


class EarlyStoppingTests(unittest.TestCase):
    def test_patience_delta_and_reset(self):
        cases = [
            # A plateau exhausts patience after two epochs.
            ([1.0, 1.0, 1.0, 1.0], 0.0, 3),
            # Small changes do not reset patience.
            ([1.0, 0.96, 0.94, 0.92], 0.1, 3),
            # A significant improvement resets patience.
            ([1.0, 0.96, 0.8, 0.79, 0.78, 0.77], 0.1, 5),
            # Continued improvements allow every requested epoch.
            ([1.0, 0.8, 0.6, 0.4], 0.1, 4),
        ]
        for losses, delta, expected_epochs in cases:
            with self.subTest(losses=losses), TemporaryDirectory() as temp:
                model = DetectionCNN(3, 2)
                optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
                loader = [(torch.zeros(1, 3, 32, 32), [], [])]
                log = Path(temp) / "train.csv"
                with (
                    patch("src.train.train.calc_batch_loss",
                          side_effect=lambda *args: model.head.predict_anchors.weight.square().mean()),
                    patch("src.train.train.calc_val_loss", side_effect=losses) as validate,
                ):
                    result = run_training(
                        model, loader, loader, optimizer, len(losses), "cpu",
                        log_dir=log, early_stop_epoch=2, early_stop_delta=delta,
                    )
                self.assertIs(result, model)
                self.assertEqual(validate.call_count, expected_epochs)
                with log.open() as file:
                    rows = list(csv.DictReader(file))
                self.assertEqual([int(row["epoch"]) for row in rows],
                                 list(range(1, expected_epochs + 1)))
