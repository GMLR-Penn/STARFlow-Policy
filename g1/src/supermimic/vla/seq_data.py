"""Sequence-packed BC batches for SeqTarFlowVLA (see seq_model.py for the layout and the attention rules).

Clips come from the store of scripts/vla/build_seq_store.py (every clip played once from its first frame): state = the
first 64 dims of the 93-d policy observation (no previous action), target = the teacher's clean action. A packed unit is
a whole clip from frame 0 (a whole-clip description must see the motion from its start) or one temporal segment cut out
by time. Chunk starts inside a unit: t_1 ~ U{0..gap_max-1}, t_{k+1} = t_k + U{1..gap_max}, while t + K <= T. Units and
texts that do not fit are skipped, never truncated.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from supermimic.vla.seq_model import ACTION, PAD, STATE, TEXT, SeqVLAConfig


class ClipStore:
    """Memory-mapped store (build_seq_store.py): state.npy (N, 64) fp16, act.npy (N, 29) fp16, per-clip offset / length.
    All ranks of a node share one page-cached copy. warm: read the files once sequentially (fills the page cache from a
    network file system before random access)."""

    def __init__(self, path: Path, device: str, warm: bool = False):
        meta = torch.load(Path(path) / "meta.pt", weights_only=False)
        self.names, self.start, self.len = meta["names"], meta["start"], meta["len"]
        self.state = np.load(Path(path) / "state.npy", mmap_mode="r")
        self.act = np.load(Path(path) / "act.npy", mmap_mode="r")
        if warm:
            for arr in (self.state, self.act):
                for i in range(0, len(arr), 4_000_000):
                    arr[i : i + 4_000_000, 0].sum(dtype=np.float64)  # touch every page
        self.device = device

    def normalization_stats(self, clip_ids: list[int], max_samples: int = 2_000_000) -> dict[str, Tensor]:
        """Fit per-coordinate statistics to evenly spaced frames of the selected clips, including their augmented takes."""
        lengths = self.len[clip_ids].numpy()
        ends = lengths.cumsum()
        total = int(ends[-1]) if len(ends) else 0
        count = min(total, max_samples)
        if count < 1:
            raise ValueError("At least one training frame is required to fit normalization statistics")
        # Use positions in the concatenated training clips, then map back to physical rows in the memory-mapped store.
        offsets = self.start[clip_ids].numpy() - (ends - lengths)
        state_dim = self.state.shape[1]
        mean = np.zeros(state_dim + self.act.shape[1], dtype=np.float64)
        m2 = np.zeros_like(mean)
        for begin in range(0, count, 16_384):
            end = min(begin + 16_384, count)
            positions = np.arange(begin, end, dtype=np.int64) * total // count
            rows = positions + offsets[np.searchsorted(ends, positions, side="right")]
            values = np.concatenate((self.state[rows], self.act[rows]), axis=1).astype(np.float64)
            batch_mean = values.mean(axis=0)
            values -= batch_mean
            # Merge centered sums of squares to retain precision for nearly constant coordinates.
            delta = batch_mean - mean
            weight = len(rows) / end
            m2 += np.einsum("ij,ij->j", values, values) + delta**2 * (begin * weight)
            mean += delta * weight
        std = np.sqrt(m2 / max(1, count - 1)).clip(1e-3, None)
        mean, std = torch.from_numpy(mean.astype(np.float32)), torch.from_numpy(std.astype(np.float32))
        return {"state_mean": mean[:state_dim], "state_std": std[:state_dim],
                "act_mean": mean[state_dim:], "act_std": std[state_dim:]}


class ClipTexts:
    """Candidate descriptions per clip and the text-sampling policy for whole-clip units.

    kind weights (human / short / medium / detailed) pick the description type; "detailed" draws from the generated
    caption and its paraphrases. Texts longer than ``max_tokens`` Qwen tokens are never truncated: they are skipped and
    another description is drawn. Clips captioned in several windows (very long clips) use human descriptions only,
    because a window caption does not describe the whole clip."""

    def __init__(self, texts_pt: Path, captions_json: Path | None, paraphrases_json: Path | None = None,
                 kind_weights: tuple[float, float, float, float] = (0.25, 0.15, 0.20, 0.40), max_tokens: int | None = None,
                 tokenizer: str = "Qwen/Qwen3-0.6B"):
        t = torch.load(texts_pt, weights_only=False)
        self.T, self.desc = t["texts"], t["clip_desc"]
        self.cap = json.loads(Path(captions_json).read_text()) if captions_json and Path(captions_json).exists() else {}
        self.para = json.loads(Path(paraphrases_json).read_text()) if paraphrases_json and Path(paraphrases_json).exists() else {}
        self.w = kind_weights
        self.max_tokens = max_tokens
        self._len: dict[str, int] = {}
        self.skipped = 0
        if max_tokens is not None:
            from transformers import AutoTokenizer

            self.tok = AutoTokenizer.from_pretrained(tokenizer)

    def fits(self, text: str) -> bool:
        if self.max_tokens is None or not text:
            return True
        n = self._len.get(text)
        if n is None:
            n = self._len[text] = len(self.tok(text).input_ids)
        return n <= self.max_tokens

    def _draw(self, name: str, rng: random.Random) -> str:
        c = self.cap.get(name)
        if c and len(c["detailed"]) == 1:
            kind = rng.choices(("human", "short", "medium", "detailed"), weights=self.w)[0]
            if kind == "short":
                return c["short"][0]
            if kind == "medium":
                return c["medium"][0]
            if kind == "detailed":
                opts = [c["detailed"][0]] + list((self.para.get(name) or [None])[0] or [])
                return rng.choice(opts)
        ids = self.desc.get(name)
        return self.T[rng.choice(ids)] if ids else ""

    def sample(self, name: str, rng: random.Random) -> str:
        for _ in range(8):
            txt = self._draw(name, rng)
            if self.fits(txt):
                return txt
            self.skipped += 1
        return ""


class SeqPacker:
    def __init__(self, store: ClipStore, texts: ClipTexts, cfg: SeqVLAConfig, seed: int = 0, gap_max: int = 16,
                 p_human: float = 0.5, text_dropout: float = 0.1, clip_ids: list[int] | None = None,
                 segments: dict | None = None, p_segment: float = 0.0, dynamic_weight: float = 1.0, max_steps: int = 2000,
                 p_duration: float = 0.0):
        """segments (scripts/text/build_segment_table.py) + p_segment > 0: that fraction of the packed units is a single
        temporal segment cut out by time (context starts at the segment start, text = its human description with
        probability p_human, else its generated one; chunks inside the segment); dynamic segments (kicks, jumps, big
        turns, hands up) are drawn dynamic_weight x as often. Whole clips / segments longer than max_steps are skipped.
        p_duration: append the unit's duration to its text (" (about 4.5 s)") with this probability."""
        self.s, self.texts, self.cfg = store, texts, cfg
        self.rng = random.Random(seed)
        self.gap_max, self.p_human, self.text_dropout = gap_max, p_human, text_dropout
        ids = list(range(len(store.names))) if clip_ids is None else list(clip_ids)
        self.lens = store.len.tolist()
        self.pool = [i for i in ids if cfg.chunk + 1 <= self.lens[i] <= max_steps]  # whole-clip units
        self.p_duration = p_duration
        self.queue: list[int] = []
        self._pending = None
        self.p_segment = p_segment if segments else 0.0
        self.seg_units: list[tuple[int, int, int, str, str | None]] = []  # (clip, start step, length, human text, generated)
        w = []
        if segments:
            for ci in ids:
                for a_s, b_s, ht, gt, dyn in segments.get(store.names[ci], []):
                    a, b = int(round(a_s * 50)), min(int(round(b_s * 50)), self.lens[ci])
                    n = b - a
                    if cfg.chunk + 1 <= n <= max_steps:
                        self.seg_units.append((ci, a, n, ht, gt))
                        w.append(dynamic_weight if dyn else 1.0)
        self.seg_cum = np.cumsum(w) if w else None

    def _next_clip(self) -> int:
        if not self.queue:
            self.queue = self.rng.sample(self.pool, len(self.pool))
        return self.queue[-1]

    def _starts(self, T: int) -> list[int]:
        K, g = self.cfg.chunk, self.gap_max
        out, t = [], self.rng.randrange(g)
        while t + K <= T:
            out.append(t)
            t += self.rng.randint(1, g)
        return out

    def _segment_unit(self) -> tuple[int, int, int, str]:
        i = int(np.searchsorted(self.seg_cum, self.rng.random() * self.seg_cum[-1], side="right"))
        ci, a, n, ht, gt = self.seg_units[min(i, len(self.seg_units) - 1)]
        txt = gt if (gt and self.rng.random() >= self.p_human) else ht
        if not self.texts.fits(txt):
            txt = ht if self.texts.fits(ht) else ""
        return ci, a, n, txt

    def pack_one(self) -> dict:
        """One packed sequence: clips = [(clip, offset in the state area, length, first step inside the clip)], texts
        (one per unit, "" = dropped), chunks = [(unit index, start step inside the unit)]."""
        cfg = self.cfg
        clips, texts, chunks = [], [], []
        used_s = used_c = 0
        pending = self._pending
        while len(clips) < cfg.slots:
            if pending is not None:
                ci, a0, T, txt = pending
            elif self.p_segment > 0 and self.rng.random() < self.p_segment:
                ci, a0, T, txt = self._segment_unit()
            else:
                ci, a0, txt = self._next_clip(), 0, None
                T = self.lens[ci]
                self.queue.pop()
            st = self._starts(T)
            if len(st) > cfg.chunks:  # keep a uniform random subset over the whole unit (not its beginning)
                st = sorted(self.rng.sample(st, cfg.chunks))
            if used_s + T > cfg.state_len or used_c + len(st) > cfg.chunks:
                self._pending = (ci, a0, T, txt)  # first unit of the next sequence
                break
            pending = self._pending = None
            drop = self.rng.random() < self.text_dropout
            clips.append((ci, used_s, T, a0))
            if not drop and txt is None:
                txt = self.texts.sample(self.s.names[ci], self.rng)
            if not drop and txt and self.rng.random() < self.p_duration:
                txt = f"{txt} (about {max(0.5, round(T / 50 * 2) / 2):g} s)"
            texts.append("" if drop else txt)
            chunks += [(len(clips) - 1, t) for t in st]
            used_s += T
            used_c += len(st)
        return {"clips": clips, "texts": texts, "chunks": chunks}

    def collate(self, packs: list[dict], text_states: Tensor, text_valid: Tensor) -> dict:
        """packs -> GPU batch. text_states (B, S, Lt-1, D), text_valid (B, S, Lt-1) from the text encoder."""
        cfg, dev = self.cfg, self.s.device
        B, S, Lt, Ls, C, K = len(packs), cfg.slots, cfg.text_len, cfg.state_len, cfg.chunks, cfg.chunk
        N = cfg.seq_len
        clip = np.full((B, N), -1, np.int64)
        kind = np.full((B, N), PAD, np.int64)
        time = np.zeros((B, N), np.int64)
        cid = np.full((B, N), -1, np.int64)
        slot = np.zeros((B, N), np.int64)
        tvalid = np.zeros((B, N), bool)
        pos = np.zeros((B, N), np.int64)
        st_idx = np.full((B, Ls), -1, np.int64)
        act_idx = np.full((B, C, K), -1, np.int64)
        tv = text_valid.cpu().numpy()
        s0, c0 = S * Lt, S * Lt + Ls
        for b, p in enumerate(packs):
            for k, (ci, off, T, a0) in enumerate(p["clips"]):
                a = k * Lt
                clip[b, a : a + Lt], kind[b, a : a + Lt], slot[b, a : a + Lt] = k, TEXT, np.arange(Lt)
                tvalid[b, a] = True
                tvalid[b, a + 1 : a + Lt] = tv[b, k]
                r = slice(s0 + off, s0 + off + T)
                clip[b, r], kind[b, r], time[b, r], pos[b, r] = k, STATE, np.arange(T), np.arange(T)
                st_idx[b, off : off + T] = int(self.s.start[ci]) + a0 + np.arange(T)
            for j, (k, t) in enumerate(p["chunks"]):
                ci, a0 = p["clips"][k][0], p["clips"][k][3]
                r = slice(c0 + j * K, c0 + (j + 1) * K)
                clip[b, r], kind[b, r], time[b, r], cid[b, r], slot[b, r] = k, ACTION, t, j, np.arange(K)  # sees s_0..s_t
                pos[b, r] = t + np.arange(K)
                act_idx[b, j] = int(self.s.start[ci]) + a0 + t + np.arange(K)
        T_ = lambda x: torch.from_numpy(x).to(dev, non_blocking=True)  # noqa: E731
        st_i, ac_i = T_(st_idx), T_(act_idx)
        # padding state positions hold zeros and are never attended (kind PAD)
        state = torch.from_numpy(np.asarray(self.s.state[np.clip(st_idx, 0, None)])).to(dev, non_blocking=True).float() * (st_i >= 0)[..., None]
        actions = torch.from_numpy(np.asarray(self.s.act[np.clip(act_idx, 0, None)])).to(dev, non_blocking=True).float()
        meta = {"clip": T_(clip), "kind": T_(kind), "time": T_(time), "cid": T_(cid), "slot": T_(slot), "tvalid": T_(tvalid), "pos": T_(pos)}
        return {"text": text_states, "text_valid": text_valid, "state": state, "actions": actions,
                "chunk_valid": (ac_i[:, :, 0] >= 0), "meta": meta}


class QwenText:
    """Frozen Qwen3 text encoder (AutoModel, last_hidden_state per token), run online and padded per batch."""

    def __init__(self, device: str, model: str = "Qwen/Qwen3-0.6B"):
        from transformers import AutoModel, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(model)
        self.tok.padding_side = "right"  # valid tokens first in every slot
        self.enc = AutoModel.from_pretrained(model, dtype=torch.bfloat16).to(device).eval().requires_grad_(False)
        self.device = device

    @torch.no_grad()
    def __call__(self, texts: list[list[str]], max_tokens: int) -> tuple[Tensor, Tensor]:
        """texts (B lists of S strings, "" = no text) -> states (B, S, max_tokens, D) fp32, valid (B, S, max_tokens)."""
        B, S = len(texts), len(texts[0])
        D = self.enc.config.hidden_size
        out = torch.zeros(B, S, max_tokens, D, device=self.device)
        valid = torch.zeros(B, S, max_tokens, dtype=torch.bool, device=self.device)
        flat = [(b, s, t) for b in range(B) for s, t in enumerate(texts[b]) if t]
        if flat:
            enc = self.tok([t for _, _, t in flat], return_tensors="pt", padding=True, truncation=True, max_length=max_tokens).to(self.device)
            h = self.enc(input_ids=enc.input_ids, attention_mask=enc.attention_mask).last_hidden_state.float()
            L = h.shape[1]
            bi = torch.tensor([b for b, _, _ in flat], device=self.device)
            si = torch.tensor([s for _, s, _ in flat], device=self.device)
            out[bi, si, :L] = h
            valid[bi, si, :L] = enc.attention_mask.bool()
        return out, valid


def pad_texts(packs: list[dict], slots: int) -> list[list[str]]:
    return [p["texts"] + [""] * (slots - len(p["texts"])) for p in packs]
