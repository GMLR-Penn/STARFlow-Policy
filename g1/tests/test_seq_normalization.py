"""Run with the SuperMimic source on PYTHONPATH: python -m unittest discover -s tests."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from supermimic.vla.seq_data import ClipStore


class ClipStoreNormalizationTest(unittest.TestCase):
    def test_training_rows_only_including_augmented_takes(self):
        names = ["walk", "jump", "turn", "walk", "jump"]
        lengths = np.array([10_007, 30, 12_000, 8_013, 35])
        starts = np.cumsum(lengths) - lengths
        train_ids = [i for i, name in enumerate(names) if name != "jump"]
        rows = np.concatenate([np.arange(starts[i], starts[i] + lengths[i]) for i in train_ids])
        rng = np.random.default_rng(534)
        state = rng.normal(size=(sum(lengths), 3)).astype(np.float16)
        action = rng.normal(size=(sum(lengths), 2)).astype(np.float16)
        state[:, 0] = 8  # exercise the minimum standard deviation
        max_samples = 20_003  # crosses a streaming batch boundary and requires subsampling
        sampled = rows[np.arange(max_samples) * len(rows) // max_samples]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            torch.save({"names": names, "start": torch.from_numpy(starts), "len": torch.from_numpy(lengths)}, path / "meta.pt")
            for heldout_value in (700, -1500):
                for i in (1, 4):
                    heldout = slice(starts[i], starts[i] + lengths[i])
                    state[heldout] = heldout_value
                    action[heldout] = heldout_value
                np.save(path / "state.npy", state)
                np.save(path / "act.npy", action)
                store = ClipStore(path, "cpu", warm=True)
                stats = store.normalization_stats(train_ids, max_samples)
                for name, data in (("state", state), ("act", action)):
                    selected = data[sampled].astype(np.float64)
                    np.testing.assert_allclose(stats[f"{name}_mean"], selected.mean(axis=0), atol=1e-6)
                    np.testing.assert_allclose(stats[f"{name}_std"], selected.std(axis=0, ddof=1).clip(1e-3, None), atol=1e-6)
                self.assertFalse(np.allclose(stats["act_mean"], action.mean(axis=0, dtype=np.float64)))
                with self.assertRaisesRegex(ValueError, "training frame"):
                    store.normalization_stats([])


if __name__ == "__main__":
    unittest.main()
