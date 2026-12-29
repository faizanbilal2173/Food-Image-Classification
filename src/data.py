"""Multi-source food image pipeline.

Sources (pick any combination with `sources=`):

* ``food101`` - Food-101 (ethz/food101): 101 international dishes,
  750 train / 250 test images per class.
* ``desi``    - South Asian (Pakistani / Indian) dishes, merged from two
  Hugging Face datasets with their label names unified:
  rajistics/indian_food_images (20 classes) and
  bharat-raghunathan/indian-foods-dataset (15 classes, incl. biryani).
  Dishes that also exist in Food-101 (samosa, pizza, burger, fried rice)
  are mapped onto the Food-101 class so the label space has no duplicates.
* ``custom``  - your own photos in ``data/custom/<class_name>/*.jpg``
  (e.g. nihari, haleem, karahi). Any class name works; add a matching row
  to data/calories.csv.

Splits: each source's official test split is the test set; a stratified
`val_fraction` of the training split is held out for validation. Sources
without a test split (custom) get a stratified `test_fraction` carved out.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
CUSTOM_DIR = Path(__file__).resolve().parent.parent / "data" / "custom"


@dataclass
class Part:
    hf_id: str
    train: str = "train"
    test: str | None = "test"
    rename: dict = field(default_factory=dict)  # original label -> unified label
    data_dir: str | None = None                  # for local imagefolder parts


SOURCES: dict[str, list[Part]] = {
    "food101": [Part("ethz/food101", test="validation")],
    "desi": [
        Part(
            "rajistics/indian_food_images",
            rename={
                "burger": "hamburger", "butter_naan": "naan", "dal_makhani": "dal",
                "kaathi_rolls": "kathi_roll", "kadai_paneer": "paneer_curry",
                "masala_dosa": "dosa", "paani_puri": "pani_puri", "pakode": "pakora",
            },
        ),
        Part(
            "bharat-raghunathan/indian-foods-dataset",
            rename={
                "cholebhature": "chole_bhature", "kathiroll": "kathi_roll", "paneer": "paneer_curry",
                "panipuri": "pani_puri", "pavbhaji": "pav_bhaji", "vadapav": "vada_pav",
            },
        ),
    ],
    "custom": [Part("imagefolder", test=None, data_dir=str(CUSTOM_DIR))],
}


def build_transforms(img_size: int = 224):
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(img_size, scale=(0.6, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.25, hue=0.03),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        transforms.RandomErasing(p=0.2),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize(int(img_size * 1.14)),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return train_tf, eval_tf


class MultiSourceDataset(Dataset):
    """Rows drawn from several Hugging Face splits. items: (split_id, row, label)."""

    def __init__(self, splits: list, items: np.ndarray, transform):
        self.splits = splits
        self.items = items
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        s, row, label = (int(v) for v in self.items[i])
        img = self.splits[s][row]["image"].convert("RGB")  # some images are grayscale/CMYK/RGBA
        return self.transform(img), label


@dataclass
class DataBundle:
    train: MultiSourceDataset
    val: MultiSourceDataset
    test: MultiSourceDataset
    class_names: list[str]


def _load_part(part: Part, cache_dir):
    from datasets import load_dataset

    if part.data_dir:
        if not Path(part.data_dir).is_dir() or not any(Path(part.data_dir).iterdir()):
            print(f"[data] custom folder {part.data_dir} is empty - skipping")
            return None
        ds = load_dataset("imagefolder", data_dir=part.data_dir, cache_dir=cache_dir)
    else:
        ds = load_dataset(part.hf_id, cache_dir=cache_dir)
    return ds


def load_food(
    sources=("food101",),
    num_classes: int | None = None,
    max_train_per_class: int | None = None,
    max_test_per_class: int | None = None,
    val_fraction: float = 0.1,
    test_fraction: float = 0.2,
    img_size: int = 224,
    seed: int = 42,
    cache_dir: str | None = None,
) -> DataBundle:
    rng = np.random.default_rng(seed)
    splits: list = []
    # unified class -> {"train": [(split_id, row)...], "test": [...]}
    pool: dict[str, dict[str, list]] = {}

    for src in sources:
        for part in SOURCES[src]:
            ds = _load_part(part, cache_dir)
            if ds is None:
                continue
            names = ds[part.train].features["label"].names
            for role, split_name in (("train", part.train), ("test", part.test)):
                if split_name is None:
                    continue
                splits.append(ds[split_name])
                sid = len(splits) - 1
                labels = np.array(list(ds[split_name]["label"]))
                for row, lab in enumerate(labels):
                    cls = part.rename.get(names[lab], names[lab]).strip().lower().replace(" ", "_")
                    pool.setdefault(cls, {"train": [], "test": []})[role].append((sid, row))
            if part.test is None:  # carve a test split per class
                for cls in {part.rename.get(n, n).strip().lower().replace(" ", "_") for n in names}:
                    tr = pool[cls]["train"]
                    own = [t for t in tr if t[0] == sid]
                    rng.shuffle(own)
                    n_test = max(1, int(round(len(own) * test_fraction)))
                    pool[cls]["test"].extend(own[:n_test])
                    keep = set(own[:n_test])
                    pool[cls]["train"] = [t for t in tr if t not in keep]

    all_classes = sorted(pool)
    if num_classes and num_classes < len(all_classes):
        class_names = sorted(rng.choice(all_classes, size=num_classes, replace=False).tolist())
    else:
        class_names = all_classes

    train_items, val_items, test_items = [], [], []
    for label, cls in enumerate(class_names):
        tr = np.array(pool[cls]["train"], dtype=np.int64).reshape(-1, 2)
        te = np.array(pool[cls]["test"], dtype=np.int64).reshape(-1, 2)
        rng.shuffle(tr)
        rng.shuffle(te)
        if max_train_per_class:
            tr = tr[:max_train_per_class]
        if max_test_per_class:
            te = te[:max_test_per_class]
        n_val = max(1, int(round(len(tr) * val_fraction)))
        lab = lambda a: np.column_stack([a, np.full(len(a), label)])
        val_items.append(lab(tr[:n_val]))
        train_items.append(lab(tr[n_val:]))
        test_items.append(lab(te))

    train_tf, eval_tf = build_transforms(img_size)
    cat = lambda xs: np.concatenate(xs).astype(np.int64)
    return DataBundle(
        train=MultiSourceDataset(splits, cat(train_items), train_tf),
        val=MultiSourceDataset(splits, cat(val_items), eval_tf),
        test=MultiSourceDataset(splits, cat(test_items), eval_tf),
        class_names=class_names,
    )


def make_loader(dataset, batch_size: int, shuffle: bool, num_workers: int = 4, balance: bool = False):
    """balance=True draws classes with probability ~ sqrt(count) instead of count,
    so dishes with only a handful of photos (e.g. nihari) are seen more often."""
    sampler = None
    if balance:
        from torch.utils.data import WeightedRandomSampler

        labels = dataset.items[:, 2]
        counts = np.bincount(labels)
        weights = 1.0 / np.sqrt(counts[labels])
        sampler = WeightedRandomSampler(weights.tolist(), num_samples=len(labels), replacement=True)
        shuffle = False
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=num_workers,
        persistent_workers=num_workers > 0,
        pin_memory=False,
    )
