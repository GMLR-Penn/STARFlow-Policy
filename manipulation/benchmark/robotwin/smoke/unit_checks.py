#!/usr/bin/env python3
"""Checks of starflow_infer.py against the repository's own code on a tiny random Qwen3-VL
(CPU float32; the bf16 loader check uses the GPU when there is one).

    $SERVER_PY benchmark/robotwin/smoke/unit_checks.py

1. StarFlowRunner.sample   == QwenStarFlowPolicy.sample                    (same z)
2. StarFlowRunner.nll      == H*D * (0.5 z^2 - logdets) of QwenStarFlowPolicy.encode, same z
3. score from the cached pass == autograd through the full teacher-forced pass (QwenStarFlowPolicy.encode)
4. Tweedie step, analytic case: identity flow => p = N(0, I) => denoised = (1 - sigma^2) * y
5. Tweedie step, Gaussian data: a flow that is exactly N(m, s^2 + sigma^2) per dim recovers E[a | y]
6. load_model: strict, tensor-exact (fp32); bf16 rule = the training forward under autocast (GPU)
7. prepare_images: same crop box as starflow_policy.data.robotwin.prepare_images; interpolation="cubic"
   reproduces it byte for byte on 240 x 320 frames; how far the benchmark default (bilinear) is from it
8. StarFlowRunner.infer with denoise_strength 0: the raw sample, and numeric statistics for the server
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
BENCH = Path(__file__).resolve().parents[1]
REPO = BENCH.parents[1]
for p in (BENCH, REPO):
    sys.path.insert(0, str(p))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from starflow_infer import HostEmbedding, StarFlowRunner, load_model, prepare_images  # noqa: E402
from starflow_policy import QwenStarFlowPolicy, StarFlowPolicyConfig  # noqa: E402
from starflow_policy.flow import INV_SOFTPLUS_1  # noqa: E402

torch.manual_seed(0)

# The model of these checks: a random Qwen3-VL small enough for the CPU, with two cameras.
IMAGE_TOKEN, VISION_START, VISION_END, PAD = 127, 125, 124, 0
IMAGE_SIZE = (64, 96)  # -> 2 x 3 = 6 image tokens per camera
NUM_CAMERAS = 2
TOKENS_PER_IMAGE = (IMAGE_SIZE[0] // 32) * (IMAGE_SIZE[1] // 32)


def make_tiny_vlm() -> torch.nn.Module:
    from transformers import AutoModel
    from transformers.models.qwen3_vl import Qwen3VLConfig

    config = Qwen3VLConfig(
        vision_config=dict(
            depth=3, hidden_size=32, intermediate_size=64, num_heads=2, patch_size=16, spatial_merge_size=2,
            temporal_patch_size=2, out_hidden_size=64, num_position_embeddings=64, deepstack_visual_indexes=[0, 1],
        ),
        text_config=dict(
            hidden_size=64, intermediate_size=128, num_hidden_layers=3, num_attention_heads=4,
            num_key_value_heads=2, head_dim=16, vocab_size=128, pad_token_id=PAD,
            rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "mrope_section": [4, 2, 2]},
        ),
        image_token_id=IMAGE_TOKEN, video_token_id=126, vision_start_token_id=VISION_START,
        vision_end_token_id=VISION_END,
    )  # fmt: skip
    return AutoModel.from_config(config)


def make_policy(seed: int = 0, **overrides) -> QwenStarFlowPolicy:
    torch.manual_seed(seed)
    kwargs = dict(
        action_dim=4, num_actions=6, shallow_blocks=3, shallow_layers=2, shallow_hidden=32, shallow_heads=4,
        cameras=["a", "b"], image_size=list(IMAGE_SIZE), noise_std=0.05,
    )  # fmt: skip
    kwargs.update(overrides)
    model = QwenStarFlowPolicy(StarFlowPolicyConfig(**kwargs), vlm=make_tiny_vlm())
    # the heads are zero-initialised (identity flow); randomise them so the checks exercise real couplings
    for head in [model.deep_head, *[block.head for block in model.shallow]]:
        torch.nn.init.normal_(head.linear.weight, std=0.05)
        torch.nn.init.normal_(head.linear.bias, std=0.05)
    return model.eval()


def make_prompt(instruction_lengths: list[int], pad_to: int | None = None) -> dict[str, torch.Tensor]:
    """Left-padded prompts ``[cam 0][cam 1][instruction]`` with random instruction tokens."""
    generator = torch.Generator().manual_seed(1)
    rows = []
    for length in instruction_lengths:
        vision = ([VISION_START] + [IMAGE_TOKEN] * TOKENS_PER_IMAGE + [VISION_END]) * NUM_CAMERAS
        rows.append(vision + torch.randint(1, 100, (length,), generator=generator).tolist())
    width = max(len(r) for r in rows) if pad_to is None else pad_to
    input_ids = torch.full((len(rows), width), PAD, dtype=torch.long)
    attention_mask = torch.zeros((len(rows), width), dtype=torch.long)
    for i, row in enumerate(rows):
        input_ids[i, width - len(row) :] = torch.tensor(row)
        attention_mask[i, width - len(row) :] = 1
    return {"input_ids": input_ids, "attention_mask": attention_mask}


def make_images(batch: int, seed: int = 2) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(0, 256, (batch, NUM_CAMERAS, 3, *IMAGE_SIZE), generator=generator, dtype=torch.uint8)


def runner_for(model, **kwargs) -> StarFlowRunner:
    return StarFlowRunner(model, processor=None, normalizer=None, vlm_precision="fp32", **kwargs)


def full_nll(model, prompt, images, actions):
    """Reference: the repository's teacher-forced likelihood pass."""
    z, logdet_shallow, logdet_deep = model.encode(prompt["input_ids"], prompt["attention_mask"], images, actions)
    dims = actions.shape[1] * actions.shape[2]
    return dims * (0.5 * z.pow(2).mean(dim=(1, 2)) - logdet_shallow - logdet_deep), z


def main() -> None:
    model = make_policy()
    for p in model.parameters():
        p.requires_grad_(False)
    horizon, dim = model.config.num_actions, model.config.action_dim
    # batch of 2 with different instruction lengths: exercises the left padding as well
    prompt, images = make_prompt([5, 9]), make_images(2)
    runner = runner_for(model)
    state = runner.encode_prefix(prompt["input_ids"], prompt["attention_mask"], images)

    # 1. sampler
    z = torch.randn(2, horizon, dim)
    mine = runner.sample(state, z)
    reference = model.sample(prompt["input_ids"], prompt["attention_mask"], images, z=z)
    err = (mine - reference).abs().max().item()
    print(f"1. sample vs QwenStarFlowPolicy.sample: max abs diff {err:.2e}")
    assert err < 1e-5

    # 2. likelihood (and the sampler inverts it)
    actions = torch.randn(2, horizon, dim)
    with torch.no_grad():
        nll_mine, z_mine = runner.nll(state, actions)
        nll_ref, z_ref = full_nll(model, prompt, images, actions)
        back = runner.sample(state, z_mine)
    print(f"2. nll vs QwenStarFlowPolicy.encode: {nll_mine.tolist()} vs {nll_ref.tolist()}, "
          f"z max abs diff {(z_mine - z_ref).abs().max():.2e}, round trip {(back - actions).abs().max():.2e}")
    assert torch.allclose(nll_mine, nll_ref, atol=1e-4, rtol=1e-5) and (z_mine - z_ref).abs().max() < 1e-5
    assert (back - actions).abs().max() < 1e-3

    # 3. score
    y = actions.clone().requires_grad_(True)
    (grad_ref,) = torch.autograd.grad(full_nll(model, prompt, images, y)[0].sum(), y)
    runner.noise_std, runner.denoise_strength = 0.05, 1.0
    denoised, nll_before = runner.denoise(state, actions)
    grad_mine = (actions - denoised) / 0.05**2
    rel = ((grad_mine - grad_ref).norm() / grad_ref.norm()).item()
    print(f"3. score vs autograd through the full pass: relative error {rel:.2e} (|grad| {grad_ref.norm():.2f})")
    assert rel < 1e-3 and torch.allclose(nll_before, nll_ref, atol=1e-4, rtol=1e-5)
    # and it is a descent direction of the nll
    with torch.no_grad():
        nll_after, _ = runner.nll(state, denoised)
    print(f"   nll {nll_before.tolist()} -> {nll_after.tolist()} after the step")
    assert (nll_after < nll_before).all()

    # 4. identity flow: p(y) = N(0, I)
    identity = make_policy()
    for head in [identity.deep_head, *[block.head for block in identity.shallow]]:
        torch.nn.init.zeros_(head.linear.weight)
        torch.nn.init.zeros_(head.linear.bias)
    for p in identity.parameters():
        p.requires_grad_(False)
    runner_id = runner_for(identity, noise_std=0.3)
    state_id = runner_id.encode_prefix(prompt["input_ids"], prompt["attention_mask"], images)
    denoised, nll = runner_id.denoise(state_id, actions)
    err = (denoised - (1 - 0.3**2) * actions).abs().max().item()
    print(f"4. identity flow: |denoised - (1 - sigma^2) y| max {err:.2e}; nll - 0.5|y|^2 max "
          f"{(nll - 0.5 * actions.pow(2).sum(dim=(1, 2))).abs().max():.2e}")
    assert err < 1e-5

    # 5. Gaussian data a ~ N(m, s^2), y = a + sigma * eps  =>  y ~ N(m, s^2 + sigma^2) and
    #    E[a | y] = y - sigma^2 (y - m) / (s^2 + sigma^2). Put that density in the deep head's bias.
    sigma, s, m = 0.05, 0.2, 0.7
    total = (s**2 + sigma**2) ** 0.5
    raw = torch.log(torch.expm1(torch.tensor(total))) - INV_SOFTPLUS_1  # softplus(raw + c) = total
    gauss = make_policy(soft_clip=0.0)
    for head in [gauss.deep_head, *[block.head for block in gauss.shallow]]:
        torch.nn.init.zeros_(head.linear.weight)
        torch.nn.init.zeros_(head.linear.bias)
    gauss.deep_head.linear.bias.data[:dim] = raw
    gauss.deep_head.linear.bias.data[dim:] = m
    for p in gauss.parameters():
        p.requires_grad_(False)
    runner_g = runner_for(gauss, noise_std=sigma)
    state_g = runner_g.encode_prefix(prompt["input_ids"], prompt["attention_mask"], images)
    clean = m + s * torch.randn(2, horizon, dim)
    noisy = clean + sigma * torch.randn_like(clean)
    denoised, _ = runner_g.denoise(state_g, noisy)
    expected = noisy - sigma**2 * (noisy - m) / total**2
    print(f"5. Gaussian data: |denoised - E[a|y]| max {(denoised - expected).abs().max():.2e}; "
          f"rms error to the clean chunk {(noisy - clean).pow(2).mean().sqrt():.4f} -> {(denoised - clean).pow(2).mean().sqrt():.4f}")
    assert (denoised - expected).abs().max() < 1e-5

    # 6. loader
    with tempfile.TemporaryDirectory() as tmp:
        model.save_checkpoint(tmp)
        loaded = load_model(tmp, device="cpu", vlm_precision="fp32", verbose=False)
        assert isinstance(loaded.vlm.language_model.embed_tokens, HostEmbedding)
        reference_state = model.state_dict()
        loaded_state = loaded.state_dict()
        embed_key = "vlm.language_model.embed_tokens.weight"
        assert set(loaded_state) == set(reference_state) - {embed_key}
        assert all(torch.equal(loaded_state[k], reference_state[k]) for k in loaded_state)
        assert torch.equal(loaded.vlm.language_model.embed_tokens.weight, reference_state[embed_key])
        with torch.no_grad():
            a = full_nll(loaded, prompt, images, actions)[0]
        print(f"6. load_model fp32: every tensor identical, nll {a.tolist()} (reference {nll_ref.tolist()})")
        assert torch.allclose(a, nll_ref, atol=1e-5)
        if torch.cuda.is_available():
            half = load_model(tmp, device="cuda", vlm_precision="bf16", verbose=False)
            dtypes = {}
            for name, p in half.named_parameters():
                dtypes.setdefault(str(p.dtype), []).append(name)
            fp32_vlm = sorted({n.split(".")[-2] + "." + n.split(".")[-1] for n in dtypes["torch.float32"] if n.startswith("vlm.")})
            print(f"   bf16 rule: {len(dtypes['torch.bfloat16'])} bf16 tensors (Linear / Conv), "
                  f"{len(dtypes['torch.float32'])} fp32; fp32 inside the VLM: {fp32_vlm}")
            assert all(n.startswith("vlm.") for n in dtypes["torch.bfloat16"])
            # the training forward: float32 weights under bf16 autocast, here against the pre-cast weights
            trained = make_policy().cuda()
            trained.load_state_dict(model.state_dict())
            gpu = {k: v.cuda() for k, v in prompt.items()}
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                z_train, ls_train, ld_train = trained.encode(gpu["input_ids"], gpu["attention_mask"], images.cuda(), actions.cuda())
                z_half, ls_half, ld_half = half.encode(gpu["input_ids"], gpu["attention_mask"], images.cuda(), actions.cuda())
            print(f"   encode under autocast, fp32 weights vs pre-cast bf16 weights: z max abs diff "
                  f"{(z_train - z_half).abs().max():.2e}, logdet diff {(ld_train - ld_half).abs().max():.2e} "
                  f"(bf16 vs fp32 model for scale: {(z_train.cpu() - z_ref).abs().max():.2e})")
            assert torch.equal(z_train, z_half) and torch.equal(ld_train, ld_half)

    # 7. image path against the repository's (the simulator renders 240 x 320, the model takes 256 x 320)
    try:
        from starflow_policy.data.robotwin import prepare_images as repo_prepare_images
    except ImportError as exc:  # h5py is only needed for this import
        print(f"7. skipped: starflow_policy.data.robotwin cannot be imported in this env ({exc})")
    else:
        rng = np.random.default_rng(0)
        base = rng.integers(0, 256, (3, 30, 40, 3), dtype=np.uint8)  # 8 x 8 blocks of random colour: hard edges
        frames = [np.ascontiguousarray(np.kron(b, np.ones((8, 8, 1), dtype=np.uint8))) for b in base]
        reference = repo_prepare_images(frames, (256, 320), image_aug=False, center_crop=True)
        cubic = prepare_images(frames, (256, 320), interpolation="cubic")
        linear = prepare_images(frames, (256, 320), interpolation="linear")
        diff = (linear.int() - reference.int()).abs().float()
        print(f"7. prepare_images: cubic identical to the repository's: {torch.equal(cubic, reference)}; "
              f"bilinear (benchmark default) differs by {diff.mean():.2f} grey levels on average, {int(diff.max())} at most")
        assert torch.equal(cubic, reference)
        plain = repo_prepare_images(frames, (240, 320), image_aug=False, center_crop=False)
        assert torch.equal(prepare_images(frames, (240, 320), center_crop=False), plain)

    # 8. infer() with the score step turned off (--denoise_strength 0): the raw sample comes back and the
    #    statistics the server sends stay numbers (nll of the sample: the same value as with the score step)
    class Processor:  # one prompt, in the format of PolicyProcessor
        def __call__(self, instructions):
            return make_prompt([5])

    class Normalizer:
        def unnormalize(self, x):
            return x

    rng = np.random.default_rng(1)
    frames = [rng.integers(0, 256, (*IMAGE_SIZE, 3), dtype=np.uint8) for _ in model.config.cameras]
    replies = {}
    for strength in (1.0, 0.0):
        infer_runner = StarFlowRunner(model, Processor(), Normalizer(), vlm_precision="fp32", center_crop=False, denoise_strength=strength)
        replies[strength] = infer_runner.infer(frames, "instruction", seed=3, return_stats=True)
    (denoised_actions, on), (raw_actions, off) = replies[1.0], replies[0.0]
    print(f"8. infer without the score step: nll of the sample {off['nll_before']!r} (with it: {on['nll_before']!r}), "
          f"step rms {off['step_rms']:.4f} (with it: {on['step_rms']:.4f})")
    assert isinstance(off["nll_before"], float) and abs(off["nll_before"] - on["nll_before"]) < 1e-4
    assert off["step_rms"] == 0.0 and np.allclose(raw_actions, on["sampled"][0].numpy()) and not np.allclose(raw_actions, denoised_actions)
    assert infer_runner.infer(frames, "instruction", seed=3).shape == raw_actions.shape  # the path without statistics
    print("all checks passed")


if __name__ == "__main__":
    main()
