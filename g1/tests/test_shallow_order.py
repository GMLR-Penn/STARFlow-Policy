"""Check temporal scans in the likelihood and inverse paths of both G1 policies."""

import unittest

import torch

from supermimic.vla.model import TarFlowVLA, VLAConfig, checkpoint_order
from supermimic.vla.seq_model import SeqTarFlowVLA, SeqVLAConfig


class ShallowOrderTest(unittest.TestCase):
    def test_training_and_sampling(self):
        torch.manual_seed(42)
        tiny = dict(hidden=128, ffn_dim=256, act_dim=3, chunk=4, shallow_layers=1, deep_layers=1)
        for config, policy in [(VLAConfig, TarFlowVLA), (SeqVLAConfig, SeqTarFlowVLA)]:
            for requested, expected in [(None, "RFR"), ("FRF", "FRF"), ("r f f", "RFF")]:
                with self.subTest(model=policy.__name__, order=requested):
                    cfg = config(**tiny, shallow_order=requested)
                    model = policy(cfg)
                    self.assertEqual(cfg.shallow_order, expected)
                    trace = []
                    for block in model.shallow:
                        torch.nn.init.normal_(block.head.proj.weight, std=0.01)
                        block.register_forward_pre_hook(lambda b, _: trace.append("R" if b.reverse else "F"))
                    x = torch.randn(1, cfg.chunk, cfg.act_dim)
                    if isinstance(model, TarFlowVLA):
                        self.assertFalse(model.deep.reverse)
                        ctx = torch.randn(1, model.deep.prefix, cfg.hidden)
                        mask = torch.ones(ctx.shape[:2], dtype=torch.bool)
                        z, ld = model(x, ctx, mask)
                        y = model.deep.inverse(z, ctx, mask)
                    else:
                        z, ld = model.shallow_fwd(x)
                        y = z
                    self.assertEqual("".join(trace), expected[::-1])
                    (0.5 * z.square().sum() - ld.sum()).backward()
                    for block, scan in zip(reversed(model.shallow), expected):
                        self.assertEqual(block.reverse, scan == "R")
                        self.assertTrue(torch.isfinite(block.head.proj.weight.grad).all())
                        y = block.inverse(y, None)
                    torch.testing.assert_close(y, x, atol=2e-5, rtol=2e-5)

    def test_config_and_legacy_checkpoints(self):
        self.assertEqual(checkpoint_order({}), "FRF")
        self.assertEqual(checkpoint_order({"shallow_blocks": 2}), "RF")
        self.assertEqual(checkpoint_order({"shallow_order": "RFR"}), "RFR")
        with self.assertRaises(ValueError):
            checkpoint_order({}, "RFR")
        for invalid in ["RF", "RFRF", "RFX"]:
            with self.assertRaises(ValueError):
                VLAConfig(shallow_order=invalid)
