"""Train one U-Net.  Example: python -m src.train pedestrian --data ../data --epochs 30"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import tensorflow as tf

from .data import load, split
from .metrics import evaluate
from .model import bce_dice_loss, build_unet


def make_dataset(x, y, batch, augment, seed):
    ds = tf.data.Dataset.from_tensor_slices((x, y)).shuffle(len(x), seed=seed)

    def aug(img, mask):
        if tf.random.uniform(()) < 0.5:
            img, mask = tf.image.flip_left_right(img), tf.image.flip_left_right(mask)
        if tf.random.uniform(()) < 0.7:  # random zoom: same crop for image and mask
            side = tf.random.uniform((), 96, 128, dtype=tf.int32)
            top = tf.random.uniform((), 0, 128 - side + 1, dtype=tf.int32)
            left = tf.random.uniform((), 0, 128 - side + 1, dtype=tf.int32)
            img = tf.image.resize(img[top:top + side, left:left + side], (128, 128))
            mask = tf.image.resize(mask[top:top + side, left:left + side], (128, 128),
                                   method="nearest")
        img = tf.image.random_brightness(img, 0.15)
        img = tf.image.random_contrast(img, 0.8, 1.2)
        img = tf.clip_by_value(img, 0.0, 1.0)
        img.set_shape((128, 128, 3))
        mask.set_shape((128, 128, 1))
        return img, mask

    if augment:
        ds = ds.map(aug, num_parallel_calls=4)
    return ds.batch(batch).prefetch(2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=["pedestrian", "liver", "mass"])
    ap.add_argument("--data", default="../data")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--loss", choices=["bce", "bce_dice"], default="bce_dice")
    ap.add_argument("--no-augment", action="store_true")
    ap.add_argument("--seed", type=int, default=53)
    ap.add_argument("--name", default=None)
    ap.add_argument("--init", default=None, help="start from the weights of another trained model")
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()
    name = a.name or a.task
    if a.threads:
        tf.config.threading.set_intra_op_parallelism_threads(a.threads)
    tf.keras.utils.set_random_seed(a.seed)

    names, x, y = load(a.task, a.data)
    parts = split(names)
    tr, va, te = parts["train"], parts["val"], parts["test"]
    print(name, "images:", len(names), "train/val/test:", len(tr), len(va), len(te),
          "foreground share: %.3f" % y.mean(), flush=True)

    model = build_unet()
    if a.init:
        model.load_weights(a.init)
    model.compile(tf.keras.optimizers.Adam(a.lr),
                  loss="binary_crossentropy" if a.loss == "bce" else bce_dice_loss,
                  metrics=["accuracy"])
    Path("models").mkdir(exist_ok=True)
    out = Path("results") / name
    out.mkdir(parents=True, exist_ok=True)
    weights = f"models/{name}.weights.h5"

    class Log(tf.keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            p = self.model.predict(x[va], batch_size=16, verbose=0)
            logs["val_dice"] = evaluate(y[va], p)[2]["dice"]
            print(f"{name} epoch {epoch + 1}/{a.epochs} " +
                  " ".join(f"{k}={v:.4f}" for k, v in logs.items()), flush=True)

    t0 = time.time()
    hist = model.fit(
        make_dataset(x[tr], y[tr], a.batch, not a.no_augment, a.seed),
        validation_data=(x[va], y[va]), epochs=a.epochs, verbose=0,
        callbacks=[Log(),
                   tf.keras.callbacks.ModelCheckpoint(weights, monitor="val_dice", mode="max",
                                                      save_best_only=True, save_weights_only=True),
                   tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                                        patience=4, min_lr=1e-5)])
    minutes = (time.time() - t0) / 60
    model.load_weights(weights)

    # threshold tuned on the validation images only
    pv = model.predict(x[va], batch_size=16, verbose=0)
    grid = np.round(np.arange(0.3, 0.71, 0.05), 2)
    best_t = float(max(grid, key=lambda t: evaluate(y[va], pv, t)[2]["dice"]))

    pt = model.predict(x[te], batch_size=16, verbose=0)
    per_image, mean, total = evaluate(y[te], pt, 0.5)
    _, mean_t, total_t = evaluate(y[te], pt, best_t)
    report = {
        "task": a.task, "epochs": a.epochs, "batch_size": a.batch, "learning_rate": a.lr,
        "loss": a.loss, "augmentation": not a.no_augment, "seed": a.seed, "init": a.init,
        "parameters": model.count_params(), "train_minutes": round(minutes, 1),
        "n_train": len(tr), "n_val": len(va), "n_test": len(te),
        "best_epoch": int(np.argmax(hist.history["val_dice"])) + 1,
        "test_mean_per_image": mean, "test_all_pixels": total,
        "tuned_threshold": best_t, "test_all_pixels_tuned": total_t,
        "test_mean_per_image_tuned": mean_t,
        "test_images": {names[i]: s for i, s in zip(te, per_image)},
        "split": {k: [names[i] for i in v] for k, v in parts.items()},
        "history": {k: [float(v) for v in vs] for k, vs in hist.history.items()},
    }
    (out / "metrics.json").write_text(json.dumps(report, indent=1))
    np.savez_compressed(out / "test_predictions.npz", names=[names[i] for i in te],
                        prob=pt.astype("float16"), true=y[te].astype("uint8"))
    print(f"DONE {name} {minutes:.1f} min  dice={total['dice']:.4f} iou={total['iou']:.4f} "
          f"acc={total['pixel_accuracy']:.4f} | mean per image dice={mean['dice']:.4f} "
          f"iou={mean['iou']:.4f} | threshold {best_t}: dice={total_t['dice']:.4f}", flush=True)


if __name__ == "__main__":
    main()
