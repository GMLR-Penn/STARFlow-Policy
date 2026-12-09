"""Compact, memory-mappable store of BC shards for train_seq_vla.py (all ranks of a node share one page-cached copy):
state.npy (N, 64) fp16 = the proprio part of the observation (no previous action), act.npy (N, 29) fp16,
meta.pt {names, start, len, files}. Shards are read one at a time; episodes the tracker failed are dropped.

  python scripts/vla/build_seq_store.py --dirs data/vla_bc data/vla_bc_aug1 data/vla_bc_aug2 --out data/seq_store
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import tyro

from supermimic.vla.obs import STATE_DIM


def main(dirs: list[Path], out: Path, shards: str = "shard_*_pass0.pt") -> None:
    out.mkdir(parents=True, exist_ok=True)
    files = [f for d in dirs for f in sorted(Path(d).glob(shards))]
    total = 0
    for f in files:  # pass 1: sizes
        d = torch.load(f, weights_only=False, mmap=True)
        total += int((~d["failed"][d["episode"].long()]).sum())
    st = np.lib.format.open_memmap(out / "state.npy", mode="w+", dtype=np.float16, shape=(total, STATE_DIM))
    ac = np.lib.format.open_memmap(out / "act.npy", mode="w+", dtype=np.float16, shape=(total, 29))
    names, starts, lens, off = [], [], [], 0
    for f in files:
        d = torch.load(f, weights_only=False)
        keep = ~d["failed"][d["episode"].long()]
        e, fr = d["episode"][keep].long(), d["frame"][keep].long()
        order = torch.argsort(e * (1 << 22) + fr)
        e, fr = e[order], fr[order]
        n = len(e)
        st[off : off + n] = d["obs"][keep][order][:, :STATE_DIM].numpy()
        ac[off : off + n] = d["action"][keep][order].numpy()
        bounds = torch.nonzero(e[1:] != e[:-1]).squeeze(-1) + 1
        a = torch.cat([torch.zeros(1, dtype=torch.long), bounds]).tolist()
        b = torch.cat([bounds, torch.tensor([n])]).tolist()
        for i, j in zip(a, b):
            assert int(fr[i]) == 0, "clips must start at frame 0"
            names.append(d["clips"][int(e[i])])
            starts.append(off + i)
            lens.append(j - i)
        off += n
        del d
        print(f"{f}: {n} rows, total {off}/{total}", flush=True)
    st.flush()
    ac.flush()
    torch.save({"names": names, "start": torch.tensor(starts), "len": torch.tensor(lens), "files": [str(f) for f in files]}, out / "meta.pt")
    print(f"done: {len(names)} clips, {total} rows -> {out}")


if __name__ == "__main__":
    tyro.cli(main)
