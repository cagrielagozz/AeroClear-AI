"""Offline RGB restoration with the fixed AeroClear checkpoint."""
import hashlib
import os
from io import BytesIO
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import numpy as np
import streamlit as st
from PIL import Image, ImageOps

SIZE = 256
MODEL = Path(__file__).resolve().parent / "models" / "aeroclear_model.keras"
SHA256 = "9e0defda4327add26534475666cc8914a737f1eced8fb393ffa8e13a48aa2b31"


@st.cache_resource(show_spinner="Loading the local model…")
def load_model():
    if not MODEL.is_file() or hashlib.sha256(MODEL.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Restore the original models/aeroclear_model.keras file.")
    import tensorflow as tf
    model = tf.keras.models.load_model(MODEL, compile=False, safe_mode=True)
    model(tf.zeros([1, SIZE, SIZE, 3]), training=False)
    return model


def prepare(data):
    with Image.open(BytesIO(data), formats=["PNG", "JPEG"]) as im:
        if im.width * im.height > 20_000_000:
            raise ValueError("Choose an image with at most 20 million pixels.")
        image = ImageOps.exif_transpose(im).convert("RGB")
    original = image.size
    if original == (512, 512):
        rgb = np.asarray(image, np.float32).reshape(SIZE, 2, SIZE, 2, 3).mean((1, 3))
    else:
        resized = ImageOps.fit(image, (SIZE, SIZE), method=Image.Resampling.LANCZOS)
        rgb = np.asarray(resized, dtype=np.float32)
    return rgb / 255.0, original


def scores(rgb, target):
    import tensorflow as tf
    return (float(tf.image.psnr(rgb, target, 1.0)),
            float(tf.image.ssim(rgb, target, 1.0)),
            float(np.abs(rgb - target).mean()))


def main():
    st.set_page_config(page_title="AeroClear AI", layout="wide")
    st.markdown("""<style>
    .block-container {max-width:1080px;padding-top:3.2rem;padding-bottom:1rem}
    h1 {letter-spacing:-.04em;font-weight:720}
    </style>""", unsafe_allow_html=True)
    st.title("AeroClear AI")
    st.caption("Aerial image enhancement   /   Lightweight U-Net   /   Offline inference")
    try:
        model = load_model()
    except Exception as exc:
        st.error(f"Model unavailable. Check the local package and Python environment. {exc}")
        st.stop()

    a, b = st.columns(2, gap="medium")
    file = a.file_uploader("Cloudy image", type=["png", "jpg", "jpeg"], key="source")
    reference = b.file_uploader("Matching clean reference (optional)",
                                type=["png", "jpg", "jpeg"], key="target")
    if file is None:
        st.info("Upload a cloudy RGB image. Add a clean image of the same scene to compare scores.")
        return
    try:
        rgb, original = prepare(file.getvalue())
    except (OSError, ValueError, Image.DecompressionBombError):
        st.error("Choose a readable PNG or JPEG with at most 20 million pixels.")
        return
    if original[0] != original[1]:
        st.caption("The preview uses the central square of the image.")
    with st.spinner("Enhancing image…"):
        pred = model(rgb[None], training=False).numpy()[0]
    if pred.shape != rgb.shape or not np.isfinite(pred).all():
        st.error("Could not compute a valid RGB image.")
        return
    left, right = st.columns(2, gap="medium")
    left.markdown("**Original input**")
    right.markdown("**Enhanced image**")
    left.image(rgb, width="stretch")
    right.image(np.clip(pred, 0, 1), width="stretch")
    st.caption("Both images use 256 × 256 pixels. The model may shift colors or soften fine details.")
    if reference is None:
        return
    try:
        clean, size = prepare(reference.getvalue())
    except (OSError, ValueError, Image.DecompressionBombError):
        st.warning("Cannot read the reference. Scores are hidden.")
        return
    if original != size or np.array_equal(rgb, clean):
        st.warning("Choose a different, aligned clean image with the same dimensions. Scores are hidden.")
        return
    before, after = scores(rgb, clean), scores(pred, clean)
    st.markdown("**Comparison with the uploaded reference**")
    cols = st.columns(3)
    for col, name, i, prec in zip(cols, ("PSNR (dB)", "SSIM", "MAE"), range(3), (2, 4, 5)):
        col.metric(name, f"{after[i]:.{prec}f}", f"{after[i]-before[i]:+.{prec}f}",
                   delta_color="inverse" if i == 2 else "normal")
    st.caption("Changes are relative to the original input. Scores require a correctly aligned pair.")


if __name__ == "__main__":
    main()
