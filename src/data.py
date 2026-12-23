"""Loading and preparing the two datasets (Penn-Fudan pedestrians, liver ultrasound)."""
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

SIZE = 128


def resize_image(img):
    """RGB image -> 128x128, bilinear, values in [0, 1]."""
    img = img.convert("RGB").resize((SIZE, SIZE), Image.BILINEAR)
    return np.asarray(img, dtype="float32") / 255.0


def resize_mask(mask):
    """Binary mask (0/1 array) -> 128x128, nearest neighbour, so no new label values appear."""
    img = Image.fromarray(mask.astype("uint8")).resize((SIZE, SIZE), Image.NEAREST)
    return np.asarray(img, dtype="float32")[..., None]


def pedestrian_mask(path):
    """Instance mask (0 = background, 1..n = persons) -> one foreground class."""
    return (np.array(Image.open(path)) > 0).astype("uint8")


def polygon_mask(path, size):
    """The liver annotations are polygons in JSON: draw the filled polygon as a mask."""
    mask = Image.new("L", size, 0)
    points = [tuple(p) for p in json.loads(Path(path).read_text())]
    ImageDraw.Draw(mask).polygon(points, fill=1)
    return np.array(mask)


def list_pairs(task, root):
    """Return [(name, image path, mask path or None)], paired by file name."""
    root = Path(root)
    pairs = []
    if task == "pedestrian":
        base = root / "penn" / "PennFudanPed"
        for img in sorted((base / "PNGImages").glob("*.png")):
            pairs.append((img.stem, img, base / "PedMasks" / f"{img.stem}_mask.png"))
        return pairs
    base = root / "liver" / "7272660"
    for group in ("Benign", "Malignant", "Normal"):
        folder = base / group / group
        for img in sorted((folder / "image").glob("*.jpg"), key=lambda p: int(p.stem)):
            ann = folder / "segmentation" / task / f"{img.stem}.json"
            if ann.exists():
                pairs.append((f"{group}_{img.stem}", img, ann))
            elif task == "mass" and group == "Normal":
                pairs.append((f"{group}_{img.stem}", img, None))  # healthy liver: empty mask
    return pairs


def load(task, root):
    names, images, masks = [], [], []
    for name, img_path, ann in list_pairs(task, root):
        img = Image.open(img_path)
        if ann is None:
            mask = np.zeros((img.height, img.width), "uint8")
        elif task == "pedestrian":
            mask = pedestrian_mask(ann)
        else:
            mask = polygon_mask(ann, img.size)
        names.append(name)
        images.append(resize_image(img))
        masks.append(resize_mask(mask))
    return names, np.stack(images), np.stack(masks)


def split(names, seed=53):
    """70 / 15 / 15 split at image level. Liver images keep the class shares in every part."""
    rng = np.random.default_rng(seed)
    groups = {}
    for i, name in enumerate(names):
        key = name.split("_")[0] if "_" in name else name[:3]
        groups.setdefault(key, []).append(i)
    parts = {"train": [], "val": [], "test": []}
    for key in sorted(groups):
        idx = rng.permutation(groups[key])
        a, b = round(0.70 * len(idx)), round(0.85 * len(idx))
        parts["train"] += list(idx[:a])
        parts["val"] += list(idx[a:b])
        parts["test"] += list(idx[b:])
    return {k: np.array(sorted(v)) for k, v in parts.items()}
