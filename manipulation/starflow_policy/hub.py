"""Checkpoints by name: a local directory, or a folder of a model repository on the Hugging Face Hub.

Every loader of this repository passes its checkpoint argument through ``resolve_checkpoint``
(``StarFlowPolicy`` / ``QwenStarFlowPolicy`` / ``ContextPolicy`` / ``ContextStarFlowPolicy.from_checkpoint``,
``load_low_memory``, ``finetune_from``, ``--resume_from``, the benchmark and deployment servers), so each of
them takes either of

* a directory                ``runs/<run>/ckpt-150000``
* a Hub reference            ``<user>/<repo>/<folder>``

The released checkpoints are in https://huggingface.co/Rayykia/STARFlow-Policy, one folder each:

    Rayykia/STARFlow-Policy/QwenStarFlow_RoboTwin_clean   QwenStarFlowPolicy, RoboTwin 2.0 demo_clean, step 142,000
                                                          (full checkpoint, 18.2 GB)
    Rayykia/STARFlow-Policy/ContextStarFlow_LIBERO        ContextStarFlowPolicy, LIBERO, step 200,000 (3.2 GB), as
                                                          nfvla wrote it, plus its statistics (norm_stats.json)

A directory that exists is always taken as it is, so a name is only looked up on the Hub when there is no such
directory. ``hf://`` in front names the Hub whatever is on the disk, and ``@<revision>`` at the end pins a
branch, tag or commit: ``hf://Rayykia/STARFlow-Policy/QwenStarFlow_RoboTwin_clean@main``.

The files of that one folder are downloaded into the Hub cache (``HF_HOME`` / ``HF_HUB_CACHE``, by default
``~/.cache/huggingface/hub``) the first time and read from there afterwards, also with ``HF_HUB_OFFLINE=1``.
A private repository needs a login on this computer (``hf auth login``, or ``HF_TOKEN``).
``scripts/download_checkpoint.py <name>`` downloads a checkpoint and prints its directory.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from .model import CONFIG_NAME

HUB_PREFIX = "hf://"
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")  # a user, an organisation or a repository on the Hub


@dataclass(frozen=True)
class HubReference:
    repo_id: str  # <user>/<repo>
    folder: str  # of the checkpoint inside the repository; "" when the repository is the checkpoint
    revision: str | None  # branch, tag or commit; None: the default branch

    def __str__(self) -> str:
        name = f"{self.repo_id}/{self.folder}" if self.folder else self.repo_id
        return f"{name}@{self.revision}" if self.revision else name


def parse_hub_reference(name: str) -> HubReference | None:
    """``[hf://]<user>/<repo>[/<folder>][@<revision>]`` -> its parts; ``None`` for a name that cannot be one
    (an absolute path, ``./`` or ``~`` in front, a single name). No request is made."""
    name, at, revision = _strip_prefix(name)[0].partition("@")
    parts = name.rstrip("/").split("/")
    if len(parts) < 2 or not all(_NAME.fullmatch(part) for part in parts[:2]):
        return None
    if any(part in ("", ".", "..") for part in parts[2:]) or (at and not revision):
        return None
    return HubReference("/".join(parts[:2]), "/".join(parts[2:]), revision or None)


def resolve_checkpoint(checkpoint: str | Path) -> Path:
    """The directory of a checkpoint named by a directory or by a Hub reference (module docstring).

    A directory is returned as it was given. A Hub reference is downloaded, or found in the Hub cache, and the
    directory inside the cache is returned; its files are links into the cache and must not be written to.
    """
    name, forced = _strip_prefix(str(checkpoint))
    if not forced and Path(checkpoint).is_dir():
        return Path(checkpoint)
    reference = parse_hub_reference(name)
    if reference is None:
        if forced:
            raise ValueError(
                f"{str(checkpoint)!r} is not a Hugging Face Hub reference: {HUB_PREFIX}<user>/<repo>[/<folder>][@<revision>]"
            )
        raise FileNotFoundError(
            f"no checkpoint directory {name!r} (a checkpoint on the Hugging Face Hub is named <user>/<repo>/<folder>)"
        )
    if forced:
        return download_checkpoint(reference)
    try:
        return download_checkpoint(reference)
    except FileNotFoundError as error:
        raise FileNotFoundError(f"no checkpoint directory {name!r}, and no checkpoint of that name on the Hugging Face Hub: {error}") from error


def download_checkpoint(reference: HubReference) -> Path:
    """The directory of a Hub checkpoint in the Hub cache, downloading what is not there yet.

    ``FileNotFoundError`` when there is no such repository, revision or checkpoint, or when it is neither in
    the cache nor reachable.
    """
    from huggingface_hub import hf_hub_download, snapshot_download
    from huggingface_hub.errors import (
        EntryNotFoundError,
        LocalEntryNotFoundError,
        RepositoryNotFoundError,
        RevisionNotFoundError,
    )

    repo, folder, revision = reference.repo_id, reference.folder, reference.revision
    prefix = f"{folder}/" if folder else ""
    try:
        # The config first: a few hundred bytes say whether there is a checkpoint at that place, before the
        # weights are asked for (without a folder the pattern below would be the whole repository).
        hf_hub_download(repo, prefix + CONFIG_NAME, revision=revision)
        snapshot = snapshot_download(repo, revision=revision, allow_patterns=[prefix + "*"] if folder else None)
    except RepositoryNotFoundError as error:
        raise FileNotFoundError(
            f"there is no model repository {repo!r} on the Hugging Face Hub, or it is private and this computer "
            "is not logged in to an account that may read it (`hf auth login`, or HF_TOKEN)"
        ) from error
    except RevisionNotFoundError as error:
        raise FileNotFoundError(f"the Hugging Face repository {repo!r} has no revision {revision!r}") from error
    except LocalEntryNotFoundError as error:  # before EntryNotFoundError, which it is a kind of
        raise FileNotFoundError(
            f"{reference} is not in the Hugging Face cache and the Hub cannot be reached (offline mode, or no connection)"
        ) from error
    except EntryNotFoundError as error:
        found = _checkpoint_folders(repo, revision)
        holds = f"; it holds {', '.join(f'{repo}/{f}' if f else repo for f in found)}" if found else ""
        raise FileNotFoundError(
            f"the Hugging Face repository {repo!r} has no checkpoint ({CONFIG_NAME}) {f'in {folder!r}' if folder else 'at its root'}{holds}"
        ) from error
    return Path(snapshot) / folder if folder else Path(snapshot)


def _strip_prefix(name: str) -> tuple[str, bool]:
    """``hf://a/b`` -> ``("a/b", True)``; also ``hf:/a/b``, which is what ``pathlib.Path`` makes of it."""
    if name.startswith("hf:/"):
        return name[len("hf:") :].lstrip("/"), True
    return name, False


def _checkpoint_folders(repo: str, revision: str | None) -> list[str]:
    """The folders of a repository that hold a checkpoint (a ``config.json``), for an error message."""
    from huggingface_hub import HfApi

    try:
        files = HfApi().list_repo_files(repo, revision=revision)
    except Exception:  # the message is complete without the list
        return []
    return sorted(file[: -len(CONFIG_NAME)].rstrip("/") for file in files if file.rsplit("/", 1)[-1] == CONFIG_NAME)
