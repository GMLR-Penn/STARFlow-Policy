"""Check of the layer-wise score recursion on a minimal multi-block flow (CPU, float64, a few seconds).

The action head encodes x through its shallow blocks. A conditional block stands in for the VLM deep block.
All affine heads get random weights (they are zero = identity at init, where a wrong formula would also pass).

Decode order is the reverse. Along the decode every block hands (sample, score) to the next:
    s_out = J^T s_in + grad log|det J|,   J = d(block input) / d(block output)        (ShallowBlock.score)
starting from the base score s_z = -z: one forward and one backward per block. Compared on the same sample with
  * the full score: autograd of log p(x | condition) through the whole flow at the final x;
  * central differences of log p(x | condition);
  * a negative control: the same recursion without the log-det term (must NOT match).

usage (starVLA root): python examples/TarFlow/tools/check_layerwise_score.py [--seed 0] [--shallow-order RFR]
"""
import argparse
from types import SimpleNamespace

import torch
import torch.nn as nn

torch.Tensor.float = torch.Tensor.double  # test only: the block code hard-codes an fp32 residual stream; run it in double
from starVLA.model.modules.action_model.TarFlow_ActionHeader import LOG_2PI, ShallowBlock, TarFlowActionHead  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--shallow-order", help="three scans in sampling order, e.g. RFR or FRF")
args = ap.parse_args()
torch.manual_seed(args.seed)
B, K, D, H, CTX = 3, 16, 14, 128, 32


class CondBlock(ShallowBlock):
    """ShallowBlock whose start token carries a fixed condition."""

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.ctx_in, self.ctx = nn.Linear(CTX, H), None

    def _start_token(self, batch_size):
        return super()._start_token(batch_size) + self.ctx_in(self.ctx)[:, None]


class ActionConfig(SimpleNamespace):
    def get(self, key, default=None):
        return getattr(self, key, default)


action = ActionConfig(action_dim=D, action_horizon=K, shallow_hidden=H, shallow_ffn=256, shallow_layers=2,
                      shallow_order=args.shallow_order, sos_init_std=0.5)
head = TarFlowActionHead(SimpleNamespace(framework=SimpleNamespace(action_model=action)), H)
deep = CondBlock(D, K, H, 256, 2, reverse=False, sigma_floor=1e-4, eps=1e-6, rope_theta=512.0, sos_init_std=0.5)
encode = nn.ModuleList([*head.shallow, deep]).double().eval()
for blk in encode:
    nn.init.normal_(blk.head.proj.weight, std=0.08)
    nn.init.normal_(blk.head.proj.bias, std=0.3)
deep.ctx = torch.randn(B, CTX, dtype=torch.float64)
decode = list(reversed(encode))
order = "".join("R" if blk.reverse else "F" for blk in decode[1:])
assert order == ("RFR" if args.shallow_order is None else "".join(args.shallow_order.split()).upper())
print(f"Training: {order[::-1]} -> deep F | sampling: deep F -> {order}")


def log_p(x):
    u, logdet = head.shallow_forward(x)
    x, ld = deep(u)
    logdet = logdet + ld
    return -0.5 * x.square().sum((1, 2)) - 0.5 * K * D * LOG_2PI + logdet


def score_without_logdet(blk, x, s_y):
    x = x.detach().requires_grad_(True)
    (s_x,) = torch.autograd.grad((s_y * blk(x)[0]).sum(), x)
    return s_x


z = torch.randn(B, K, D, dtype=torch.float64)
y, s, s_bad = z, -z, -z
for blk in decode:  # the decode with the layer-wise hand-off
    x = blk.inverse(y)
    torch.testing.assert_close(blk(x)[0], y, rtol=1e-10, atol=1e-10)
    s, s_bad = blk.score(x, s), score_without_logdet(blk, x, s_bad)
    y = x
leaf = x.detach().clone().requires_grad_(True)
(s_full,) = torch.autograd.grad(log_p(leaf).sum(), leaf)

rel = lambda a, b: float((a - b).norm() / b.norm())  # noqa: E731
g, h, fd = torch.Generator().manual_seed(1), 1e-5, []
for _ in range(12):
    i, j, d = (int(torch.randint(n, (1,), generator=g)) for n in (B, K, D))
    e = torch.zeros_like(x)
    e[i, j, d] = h
    with torch.no_grad():
        fd.append(abs(float((log_p(x + e)[i] - log_p(x - e)[i]) / (2 * h)) - float(s[i, j, d])))
print(f"|score| {float(s_full.norm()):.2f}")
print(f"layer-wise vs full autograd      max abs {float((s - s_full).abs().max()):.2e}   relative {rel(s, s_full):.2e}")
print(f"layer-wise vs central differences (12 coordinates) max abs {max(fd):.2e}")
print(f"no log-det (negative control)    max abs {float((s_bad - s_full).abs().max()):.2e}   relative {rel(s_bad, s_full):.2e}")
assert rel(s, s_full) < 1e-10 and max(fd) < 1e-5 and rel(s_bad, s_full) > 1e-3
print("OK")
