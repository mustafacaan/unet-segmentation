"""Build the small files the web app needs from the full datasets and the training results.

Run once after training:  python -m src.prepare_app_data --data ../data
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .data import SIZE, list_pairs, load
from .model import build_unet

TASKS = ("pedestrian", "liver", "mass")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../data")
    root = ap.parse_args().data
    index, packed = {}, {}
    for task in TASKS:
        # keep only the weights, the training checkpoint also holds the optimizer state
        model = build_unet()
        model.load_weights(f"models/{task}.weights.h5")
        model.save_weights(f"models/{task}.weights.h5", overwrite=True)
        report = json.loads(Path(f"results/{task}/metrics.json").read_text())
        part_of = {n: part for part, names in report["split"].items() for n in names}
        names, _, masks = load(task, root)
        paths = {name: img for name, img, _ in list_pairs(task, root)}
        packed[task] = np.packbits(masks[..., 0].astype("uint8").reshape(len(names), -1), axis=1)
        for i, name in enumerate(names):
            md5 = hashlib.md5(paths[name].read_bytes()).hexdigest()
            index.setdefault(md5, {"name": name})[task] = [i, part_of[name]]
    np.savez_compressed("samples/masks.npz", size=SIZE, **packed)
    Path("samples/index.json").write_text(json.dumps(index))
    print("known images:", len(index))

    # sample images: test images of both problems, copied without any change
    ped = json.loads(Path("results/pedestrian/metrics.json").read_text())
    mass = json.loads(Path("results/mass/metrics.json").read_text())
    liver = json.loads(Path("results/liver/metrics.json").read_text())
    ped_paths = {n: p for n, p, _ in list_pairs("pedestrian", root)}
    mass_paths = {n: p for n, p, _ in list_pairs("mass", root)}

    order = sorted(ped["test_images"], key=lambda n: -ped["test_images"][n]["dice"])
    pick = [order[round(q * (len(order) - 1))] for q in (0, .15, .3, .5, .65, .8, .9, 1)]
    both = [n for n in mass["test_images"] if n in liver["test_images"]]
    us = []
    for group, k in (("Benign", 3), ("Malignant", 3), ("Normal", 2)):
        g = sorted((n for n in both if n.startswith(group)),
                   key=lambda n: -(mass if group != "Normal" else liver)["test_images"][n]["dice"])
        us += [g[round(q * (len(g) - 1))] for q in np.linspace(0.1, 0.8, k)]
    order_file = {}
    for folder, chosen, src in (("pedestrian", pick, ped_paths), ("liver", us, mass_paths)):
        out = Path("samples") / folder
        out.mkdir(parents=True, exist_ok=True)
        for old in out.glob("*"):
            old.unlink()
        for n in chosen:
            (out / f"{n}{src[n].suffix}").write_bytes(src[n].read_bytes())
        order_file[folder] = [f"{n}{src[n].suffix}" for n in chosen]
        print(folder, chosen)
    Path("samples/order.json").write_text(json.dumps(order_file, indent=1))

    # five image-mask pairs per problem for the "Dataset" page
    for task, src in (("pedestrian", ped_paths), ("mass", mass_paths), ("liver", mass_paths)):
        rep = json.loads(Path(f"results/{task}/metrics.json").read_text())
        train = [n for n in rep["split"]["train"] if not n.startswith("Normal")]
        names, x, y = load(task, root)
        ids = [names.index(train[i]) for i in np.linspace(0, len(train) - 1, 5).astype(int)]
        np.savez_compressed(f"results/{task}/examples.npz", names=[names[i] for i in ids],
                            image=(x[ids] * 255).astype("uint8"), mask=y[ids].astype("uint8"))
        test = list(rep["test_images"])
        ids = [names.index(n) for n in test]
        np.savez_compressed(f"results/{task}/test_images.npz", names=test,
                            image=(x[ids] * 255).round().astype("uint8"))


if __name__ == "__main__":
    main()
