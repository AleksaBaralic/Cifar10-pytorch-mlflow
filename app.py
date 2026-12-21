"""Streamlit aplikacija: otpremi sliku, model je klasifikuje u jednu od
10 CIFAR-10 klasa.

Pokretanje:
    streamlit run app.py
"""
import csv
import json
import sys
from pathlib import Path

import streamlit as st
from PIL import Image, UnidentifiedImageError

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import inference  # noqa: E402

CLASS_NAMES_SR = {
    "airplane": "Avion", "automobile": "Automobil", "bird": "Ptica",
    "cat": "Mačka", "deer": "Jelen", "dog": "Pas", "frog": "Žaba",
    "horse": "Konj", "ship": "Brod", "truck": "Kamion",
}
MODEL_LABELS = {
    "mlp_tuned": "MLP",
    "cnn_tuned": "CNN",
    "cnn_bn_tuned": "CNN + BatchNorm",
    "cnn_bn_aug_tuned": "CNN + BatchNorm + augmentacija",
    "resnet_tuned": "Mali ResNet",
}
DEFAULT_MODEL = "cnn_bn_tuned"

st.set_page_config(page_title="CIFAR-10 klasifikator", page_icon="🖼️",
                   layout="wide")


@st.cache_data
def model_info(name: str):
    """Test metrike modela (results/final) i CV tacnost iz domaceg."""
    info = {}
    f = ROOT / "results" / "final" / f"{name}.json"
    if f.exists():
        info.update(json.loads(f.read_text()))
    table = ROOT / "results" / "comparison" / "comparison_table.csv"
    if table.exists():
        with table.open(encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                if row["model"] == name:
                    info["cv_acc"] = row["cv_acc"]
    return info


@st.cache_resource
def get_model(name: str):
    return inference.load_model(name)


# ----------------------------------------------------------------- sidebar
models = inference.available_models()
if not models:
    st.error("Nema sačuvanih modela u folderu models/. "
             "Pokreni: python src/export.py")
    st.stop()

with st.sidebar:
    st.header("Model")
    model_name = st.selectbox(
        "Izaberi model", models,
        index=models.index(DEFAULT_MODEL) if DEFAULT_MODEL in models else 0,
        format_func=lambda n: MODEL_LABELS.get(n, n))
    info = model_info(model_name)
    if info:
        st.metric("Tačnost na test skupu", f"{info['accuracy'] * 100:.2f}%")
        if "cv_acc" in info:
            st.caption(f"Cross-validacija (domaći): {info['cv_acc']}")
        st.write(f"**Macro F1:** {info['macro_f1']:.4f}")
        st.write(f"**Parametri:** {info['n_params']:,}")
        st.write(f"**Veličina:** {info['model_size_mb']:.2f} MB")
        st.write(f"**Vreme treniranja:** {info['train_time_s']:.0f} s")
        st.write(f"**Inferencija:** {info['inference_ms_per_image']:.2f} ms/slici")
    st.divider()
    st.caption("Modeli su trenirani na CIFAR-10 slikama 32×32 piksela. "
               "Otpremljena slika se isecanjem centra svodi na kvadrat i "
               "smanjuje na 32×32.")

# -------------------------------------------------------------------- main
st.title("CIFAR-10 klasifikator slika")
st.write("Otpremi sliku, a model će je svrstati u jednu od 10 klasa: "
         + ", ".join(CLASS_NAMES_SR.values()) + ".")

uploaded = st.file_uploader("Slika", type=["png", "jpg", "jpeg", "webp", "bmp"])

if uploaded is None:
    st.info("Čekam sliku…")
    st.stop()

try:
    image = Image.open(uploaded)
    image.load()
except (UnidentifiedImageError, OSError):
    st.error("Fajl nije ispravna slika.")
    st.stop()

left, right = st.columns(2)
with left:
    st.subheader("Otpremljena slika")
    st.image(image, use_container_width=True)
    small = inference.preprocess_preview(image)
    st.caption("Ono što model vidi (32×32, uvećano):")
    st.image(small, width=160)

get_model(model_name)  # kesirano ucitavanje
results = inference.predict(image, model_name)
top_cls, top_p = results[0]

with right:
    st.subheader("Rezultat")
    st.success(f"**{CLASS_NAMES_SR[top_cls]}** ({top_cls}) – "
               f"{top_p * 100:.1f}%")
    if top_p < 0.5:
        st.warning("Model nije siguran u odgovor. Slike van CIFAR-10 klasa "
                   "ili neuobičajeni kadrovi često daju nesigurne rezultate.")
    st.write("Verovatnoće po klasama:")
    for cls, p in results:
        c1, c2 = st.columns([2, 3])
        c1.write(CLASS_NAMES_SR[cls])
        c2.progress(float(p), text=f"{p * 100:.1f}%")
