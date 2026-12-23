"""Streamlit app: binary semantic segmentation with U-Net (pedestrians and liver ultrasound)."""
import hashlib
import io
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw, ImageOps

from src.data import SIZE, resize_image, resize_mask
from src.metrics import scores
from src.model import build_unet

ROOT = Path(__file__).parent
BLUE, ORANGE, INK, MUTED = "#257de0", "#f47230", "#191919", "#666666"
METRICS = [("dice", "Dice"), ("iou", "IoU"), ("pixel_accuracy", "Pixel accuracy"),
           ("precision", "Precision"), ("recall", "Recall")]
MODELS = {
    "pedestrian": {"target": "pedestrians", "color": (244, 114, 48)},
    "liver": {"target": "liver", "color": (0, 184, 148)},
    "mass": {"target": "liver mass", "color": (244, 114, 48)},
}
PROBLEMS = {
    "Pedestrians (street photo)": {"folder": "pedestrian", "models": ["pedestrian"]},
    "Liver ultrasound": {"folder": "liver", "models": ["liver", "mass"]},
}

SAMPLE_ORDER = json.loads((ROOT / "samples" / "order.json").read_text())

st.set_page_config(page_title="U-Net Segmentation", layout="wide")
st.markdown(
    """<style>
    [data-testid="stMainMenu"], [data-testid="stToolbarActions"], [data-testid="stStatusWidget"],
    [data-testid="stAppDeployButton"], [data-testid="stDecoration"] {display: none !important;}
    .block-container {padding-top: 2.5rem;}
    </style>""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------- loading
@st.cache_resource(show_spinner="Loading the model...")
def load_model(task):
    model = build_unet()
    model.load_weights(ROOT / "models" / f"{task}.weights.h5")
    model(np.zeros((1, SIZE, SIZE, 3), "float32"), training=False)  # warm-up
    return model


@st.cache_data
def load_report(task):
    return json.loads((ROOT / "results" / task / "metrics.json").read_text())


@st.cache_data
def load_arrays(path):
    with np.load(ROOT / path) as z:
        return {k: z[k] for k in z.files}


@st.cache_data
def known_images():
    return json.loads((ROOT / "samples" / "index.json").read_text())


def known_mask(task, row):
    bits = load_arrays("samples/masks.npz")[task][row]
    return np.unpackbits(bits)[: SIZE * SIZE].reshape(SIZE, SIZE)


# ---------------------------------------------------------------- helpers
def predict(task, img):
    return np.asarray(load_model(task)(resize_image(img)[None], training=False))[0, ..., 0]


def as_picture(mask):
    return Image.fromarray((np.asarray(mask) > 0).astype("uint8") * 255)


def full_size(prob, size):
    """Probability map -> size of the original picture (bilinear)."""
    return np.asarray(Image.fromarray(prob.astype("float32")).resize(size, Image.BILINEAR))


def overlay(img, layers):
    out = np.asarray(img.convert("RGB")).astype("float32")
    for mask, color in layers:
        out[mask] = 0.55 * out[mask] + 0.45 * np.array(color, "float32")
    return Image.fromarray(out.astype("uint8"))


def read_annotation(file, size):
    """Mask picture (every non-zero pixel is foreground) or polygon JSON of the liver dataset."""
    if file.name.lower().endswith(".json"):
        mask = Image.new("L", size, 0)
        ImageDraw.Draw(mask).polygon([tuple(p) for p in json.loads(file.getvalue())], fill=1)
        mask = np.array(mask)
    else:
        mask = np.array(Image.open(file))
        if mask.ndim == 3:
            mask = mask[..., :3].max(axis=-1)
        mask = (mask > 0).astype("uint8")
    return resize_mask(mask)[..., 0]


def looks_wrong(img, folder):
    """Very simple check of the input type, based only on the colours and the dark background."""
    hsv = np.asarray(img.convert("HSV").resize((64, 64)), "float32")
    gray = float((hsv[..., 1] < 25).mean())
    if folder == "liver" and gray < 0.6:
        return "This picture is colourful, so it does not look like an ultrasound scan."
    if folder == "liver" and (hsv[..., 2] < 20).mean() < 0.25:
        return "This picture has no dark background, so it does not look like an ultrasound scan."
    if folder == "pedestrian" and gray > 0.97:
        return "This picture has almost no colour, so it does not look like a street photo."
    return None


def metric_row(values):
    for col, (key, label) in zip(st.columns(5), METRICS):
        col.metric(label, f"{values[key]:.3f}")


def png_bytes(img):
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


# ---------------------------------------------------------------- page
st.title("Semantic Segmentation with U-Net", anchor=False)
st.write(
    "Upload an image and the U-Net marks every pixel as foreground or background. There are two "
    "problems: **pedestrians** in street photos (Penn-Fudan dataset) and the **liver** and "
    "**liver masses** in ultrasound scans."
)

tab_test, tab_results, tab_data, tab_model = st.tabs(
    ["Test an image", "Results on the test set", "Dataset", "Model and discussion"])

with tab_test:
    left, right = st.columns([1, 1])
    problem = left.radio("Problem", list(PROBLEMS), horizontal=True)
    threshold = right.slider("Threshold", 0.10, 0.90, 0.50, 0.05,
                             help="Pixels with a probability above this value become foreground.")
    folder, tasks = PROBLEMS[problem]["folder"], PROBLEMS[problem]["models"]

    samples = [ROOT / "samples" / folder / n for n in SAMPLE_ORDER[folder]]
    uploaded = left.file_uploader("Upload an image (JPG or PNG)", type=["jpg", "jpeg", "png"],
                                  key=f"img_{folder}")
    sample = right.selectbox("...or pick a sample test image (not used for training)",
                             samples, format_func=lambda p: p.stem.replace("_", " "),
                             disabled=uploaded is not None, key=f"sample_{folder}")

    raw = uploaded.getvalue() if uploaded else sample.read_bytes()
    try:
        image = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")
    except Exception:
        st.error("This file could not be opened as an image. Please try another JPG or PNG.")
        st.stop()

    # the true mask: known dataset image, or a mask uploaded by the user
    known = known_images().get(hashlib.md5(raw).hexdigest(), {})
    truth, part = {}, None
    for t in tasks:
        if t in known:
            row, part = known[t]
            truth[t] = known_mask(t, row)
    if not truth:
        with st.expander("Do you have the true mask? Add it to get Dice, IoU and pixel accuracy"):
            for t in tasks:
                f = st.file_uploader(f"True mask: {MODELS[t]['target']} (PNG, or polygon JSON)",
                                     type=["png", "json"], key=f"mask_{t}")
                if f:
                    try:
                        truth[t] = read_annotation(f, image.size)
                    except Exception:
                        st.error("This mask file could not be read.")

    warning = looks_wrong(image, folder)
    if warning:
        st.warning(warning + " The model was not trained for such images, so do not trust the result.")
    if part:
        st.caption(f"This image is in the dataset ({part} part), so its true mask is known "
                   "and the metrics are calculated automatically.")

    layers = []
    for t in tasks:
        info = MODELS[t]
        prob = predict(t, image)
        pred = prob >= threshold
        big = full_size(prob, image.size) >= threshold
        layers.append((big, info["color"]))

        st.subheader(info["target"].capitalize(), anchor=False)
        cols = st.columns(4)
        cols[0].image(image, caption="Original image", width="stretch")
        if t in truth:
            true_big = as_picture(truth[t]).resize(image.size, Image.NEAREST)
            cols[1].image(true_big, caption="True mask", width="stretch")
        else:
            cols[1].info("No true mask for this image.")
        cols[2].image(as_picture(big), caption="Predicted mask", width="stretch")
        cols[3].image(overlay(image, [(big, info["color"])]), caption="Prediction on the image",
                      width="stretch")

        if t in truth:
            metric_row(scores(truth[t], prob, threshold))
            if truth[t].sum() == 0:
                st.caption("The true mask is empty here (healthy liver), so Dice and IoU are 1 only "
                           "when the model also finds nothing.")
        else:
            test = load_report(t)["test_all_pixels"]
            st.caption(f"Without a true mask the metrics of this image cannot be calculated. On the "
                       f"test set this model has Dice {test['dice']:.3f}, IoU {test['iou']:.3f} and "
                       f"pixel accuracy {test['pixel_accuracy']:.3f}.")
        share = float(pred.mean())
        a, b, c = st.columns([1, 1, 2])
        a.metric("Predicted area", f"{share:.1%}", help="Share of the image marked as foreground.")
        b.metric("Mean probability in the mask", f"{prob[pred].mean():.2f}" if pred.any() else "-")
        if not pred.any():
            c.info(f"No {info['target']} found at this threshold.")
        c.download_button("Download the predicted mask", png_bytes(as_picture(big)),
                          file_name=f"{t}_mask.png", mime="image/png", key=f"dl_{t}")
        with st.expander("Probability map"):
            fig, ax = plt.subplots(figsize=(4.2, 3.4))
            shown = ax.imshow(prob, cmap="Blues", vmin=0, vmax=1)
            ax.axis("off")
            bar = fig.colorbar(shown, ax=ax, shrink=0.85)
            bar.set_label("Foreground probability", color=MUTED)
            bar.outline.set_visible(False)
            st.pyplot(fig, width="content")
            plt.close(fig)

    if len(tasks) == 2:
        st.subheader("Liver and mass together", anchor=False)
        both = st.columns([1, 1])
        both[0].image(overlay(image, layers), width="stretch",
                      caption="Green: liver, orange: mass")
        both[1].caption("This is a student project. It is not a medical tool and must not be used "
                        "for a diagnosis.")


def curves(history, best):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3))
    epochs = range(1, len(history["loss"]) + 1)
    axes[0].plot(epochs, history["loss"], color=BLUE, lw=2, label="Training loss")
    axes[0].plot(epochs, history["val_loss"], color=ORANGE, lw=2, label="Validation loss")
    axes[0].legend(frameon=False, labelcolor=INK)
    axes[0].set_title("Loss", loc="left", color=INK, fontsize=11)
    axes[1].plot(epochs, history["val_dice"], color=ORANGE, lw=2)
    axes[1].plot(best, history["val_dice"][best - 1], "o", ms=8, color=ORANGE, mec="white", mew=2)
    axes[1].annotate(f"best: epoch {best}", (best, history["val_dice"][best - 1]),
                     textcoords="offset points", xytext=(4, 12), ha="right", color=INK, fontsize=9)
    axes[1].set_title("Validation Dice", loc="left", color=INK, fontsize=11)
    axes[1].set_ylim(0, 1)
    for ax in axes:
        ax.set_xlabel("Epoch", color=MUTED)
        ax.tick_params(colors=MUTED, length=0)
        ax.grid(axis="y", color="#e6e6e6", lw=0.8)
        ax.set_axisbelow(True)
        for side in ax.spines.values():
            side.set_visible(False)
    fig.tight_layout()
    return fig


def gallery(task):
    """Figures: image | true mask | predicted mask, with a caption and a short comment"""
    rep = load_report(task)
    pred = load_arrays(f"results/{task}/test_predictions.npz")
    imgs = load_arrays(f"results/{task}/test_images.npz")["image"]
    names = [str(n) for n in pred["names"]]
    kind = "street image" if task == "pedestrian" else "ultrasound image"
    for number, (name, comment) in enumerate(FIGURES[task], 1):
        i, s = names.index(name), rep["test_images"][name]
        cols = st.columns([1, 1, 1, 1.5])
        cols[0].image(imgs[i], caption="(1) Original image", width="stretch")
        cols[1].image(as_picture(pred["true"][i, ..., 0]), caption="(2) True mask", width="stretch")
        cols[2].image(as_picture(pred["prob"][i, ..., 0] >= 0.5), caption="(3) U-Net prediction",
                      width="stretch")
        cols[3].markdown(f"**Figure {number}.** Test image {name.replace('_', ' ')}: {kind}, "
                         "true mask and predicted mask.  \n"
                         f"Dice **{s['dice']:.3f}**, IoU **{s['iou']:.3f}**, pixel accuracy "
                         f"{s['pixel_accuracy']:.3f}")
        cols[3].write(comment)


FIGURES = json.loads((ROOT / "results" / "figures.json").read_text(encoding="utf-8"))
COMMENTS = json.loads((ROOT / "results" / "comments.json").read_text(encoding="utf-8"))

with tab_results:
    rows = []
    for t, info in MODELS.items():
        r = load_report(t)
        for label, key in (("all test pixels", "test_all_pixels"),
                           ("mean per image", "test_mean_per_image")):
            rows.append({"Model": info["target"].capitalize(), "Calculated over": label,
                         "Test images": r["n_test"],
                         **{name: round(r[key][k], 3) for k, name in METRICS}})
    st.subheader("Metrics on the test images (threshold 0.5)", anchor=False)
    st.dataframe(pd.DataFrame(rows).style.format({name: "{:.3f}" for _, name in METRICS}),
                 hide_index=True, width="stretch")
    st.caption("The test images of a model were not used for its training or for choosing its best epoch.")

    chosen = st.radio("Show the details of", list(MODELS), horizontal=True, key="detail",
                      format_func=lambda t: MODELS[t]["target"].capitalize())
    rep = load_report(chosen)
    st.subheader("Training", anchor=False)
    fig = curves(rep["history"], rep["best_epoch"])
    st.pyplot(fig, width="content")
    plt.close(fig)
    with st.expander("Numbers of every epoch"):
        h = rep["history"]
        st.dataframe(pd.DataFrame({
            "Epoch": range(1, len(h["loss"]) + 1), "Training loss": np.round(h["loss"], 4),
            "Validation loss": np.round(h["val_loss"], 4), "Validation Dice": np.round(h["val_dice"], 4),
        }), hide_index=True)
    st.subheader("Test images: image, true mask, prediction", anchor=False)
    st.caption("Five test images, sorted from the best to the worst Dice score.")
    gallery(chosen)
    st.subheader("Discussion", anchor=False)
    st.markdown(COMMENTS[chosen])

with tab_data:
    for t, title in (("pedestrian", "Penn-Fudan pedestrians"), ("liver", "Liver ultrasound: liver"),
                     ("mass", "Liver ultrasound: mass")):
        r = load_report(t)
        st.subheader(title, anchor=False)
        st.markdown(COMMENTS["data_" + t])
        st.caption(f"Split at image level: {r['n_train']} training, {r['n_val']} validation and "
                   f"{r['n_test']} test images (70 / 15 / 15 %).")
        ex = load_arrays(f"results/{t}/examples.npz")
        for row, key in (("image", "Image"), ("mask", "Mask")):
            for col, n, a in zip(st.columns(5), ex["names"], ex[row]):
                col.image(a if row == "image" else as_picture(a[..., 0]),
                          caption=f"{key}: {str(n).replace('_', ' ')}", width="stretch")

with tab_model:
    r = load_report("pedestrian")
    st.subheader("Model", anchor=False)
    st.markdown(
        f"This is the compact U-Net from the lab handout: {r['parameters']:,} parameters, input "
        "128 × 128 × 3, output 128 × 128 × 1.\n\n"
        "- **Encoder:** two 3 × 3 convolutions with ReLU and 2 × 2 max pooling on every level "
        "(32, 64, 128, 256 filters).\n"
        "- **Bottleneck:** two convolutions with 512 filters on an 8 × 8 feature map.\n"
        "- **Decoder:** 2 × 2 transposed convolution, then the encoder features of the same size "
        "are concatenated (skip connection), then two convolutions.\n"
        "- **Output:** 1 × 1 convolution with sigmoid, one probability for every pixel."
    )
    st.subheader("Training settings", anchor=False)
    st.dataframe(pd.DataFrame([{
        "Model": MODELS[t]["target"].capitalize(), "Epochs": (q := load_report(t))["epochs"],
        "Best epoch": q["best_epoch"], "Batch size": q["batch_size"],
        "Learning rate": q["learning_rate"],
        "Loss": {"bce": "BCE", "bce_dice": "BCE + Dice loss"}[q["loss"]],
        "Augmentation": "flip, zoom, brightness, contrast" if q["augmentation"] else "no",
        "Training time (min)": q["train_minutes"]} for t in MODELS]),
        hide_index=True, width="stretch")
    st.markdown(COMMENTS["settings"])
    st.subheader("Handout settings and my settings (pedestrians)", anchor=False)
    compare = []
    for label, t in (("Handout: BCE, no augmentation", "pedestrian_handout"),
                     ("Mine: BCE + Dice loss, augmentation", "pedestrian")):
        q = load_report(t)
        compare.append({"Settings": label, "Epochs": q["epochs"], "Best epoch": q["best_epoch"],
                        **{name: q["test_all_pixels"][k] for k, name in METRICS}})
    st.dataframe(pd.DataFrame(compare).style.format({name: "{:.3f}" for _, name in METRICS}),
                 hide_index=True, width="stretch")
    st.markdown(COMMENTS["compare"])
    st.subheader("Metrics", anchor=False)
    st.markdown(
        "TP, FP, FN and TN are counted over pixels.\n\n"
        "- **IoU** = TP / (TP + FP + FN)\n- **Dice** = 2TP / (2TP + FP + FN)\n"
        "- **Pixel accuracy** = (TP + TN) / (TP + TN + FP + FN)\n"
        "- **Precision** = TP / (TP + FP), **recall** = TP / (TP + FN)")
    st.subheader("Limitations and improvement", anchor=False)
    st.markdown(COMMENTS["limits"])
    st.subheader("References", anchor=False)
    st.markdown(
        "- Ronneberger, O., Fischer, P., & Brox, T. (2015). U-Net: Convolutional Networks for "
        "Biomedical Image Segmentation. MICCAI, 234–241. "
        "https://doi.org/10.1007/978-3-319-24574-4_28\n"
        "- Penn-Fudan Pedestrian Dataset: https://www.cis.upenn.edu/~jshi/ped_html/\n"
        "- Annotated Ultrasound Liver Images: "
        "https://www.kaggle.com/datasets/orvile/annotated-ultrasound-liver-images-dataset\n"
        "- Keras guide: https://www.tensorflow.org/guide/keras")

st.caption("Mustafa Can, UID 53622, Deep Learning lab assignment 4, VIZJA University")
