from ..normalize import ActionNormalizer
from .robotwin import Collator, RoboTwinDataset, build_train_dataloader, load_metas, prepare_images
from .xarm7 import EMBODIMENT as XARM7, XArm7Dataset

__all__ = [
    "Collator",
    "RoboTwinDataset",
    "XArm7Dataset",
    "build_dataset",
    "build_train_dataloader",
    "load_metas",
    "prepare_images",
]


def build_dataset(
    episodes: list[dict],
    normalizer: ActionNormalizer,
    cameras: list[str],
    image_size: tuple[int, int] | list[int],
    num_actions: int = 50,
    training: bool = True,
    image_aug: bool = True,
    center_crop: bool | None = None,
) -> RoboTwinDataset:
    """The dataset that reads the episodes of an index, chosen by the ``embodiment`` recorded with them.

    ``scripts/prepare_xarm7.py`` writes ``xarm7`` (episode directories with videos, ``XArm7Dataset``); every
    embodiment indexed by ``scripts/prepare_robotwin.py`` is stored in the RoboTwin HDF5 layout.
    """
    embodiments = {episode["embodiment"] for episode in episodes}
    if XARM7 not in embodiments:
        dataset = RoboTwinDataset
    elif len(embodiments) == 1:
        dataset = XArm7Dataset
    else:
        raise ValueError(f"an index cannot mix xArm7 and RoboTwin episodes, got embodiments {sorted(embodiments)}")
    return dataset(episodes, normalizer, cameras, image_size, num_actions, training, image_aug, center_crop)
