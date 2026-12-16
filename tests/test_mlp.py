"""Tests verifying the saved PyTorch TabularPhishMLP checkpoint loads and infers cleanly."""

import importlib
import unittest
from pathlib import Path

import torch


class TestPyTorchMLP(unittest.TestCase):
    def setUp(self) -> None:
        self.ckpt_path = Path("ml/artifacts/model/tabular_mlp.pt")
        self.assertTrue(self.ckpt_path.exists(), "Run ml/02b_train_mlp.py first")
        self.mlp_mod = importlib.import_module("ml.02b_train_mlp")

    def test_checkpoint_loads_and_predicts_valid_probabilities(self) -> None:
        ckpt = torch.load(self.ckpt_path, map_location="cpu", weights_only=True)
        self.assertEqual(ckpt["input_dim"], 90)

        model = self.mlp_mod.TabularPhishMLP(input_dim=ckpt["input_dim"])
        model.load_state_dict(ckpt["state_dict"])
        model.eval()

        dummy = torch.zeros((4, 90), dtype=torch.float32)
        with torch.no_grad():
            probs = torch.sigmoid(model(dummy))

        self.assertEqual(tuple(probs.shape), (4,))
        self.assertTrue(bool(torch.all((probs >= 0.0) & (probs <= 1.0))))


if __name__ == "__main__":
    unittest.main()
