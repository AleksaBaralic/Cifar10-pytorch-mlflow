"""Provera modula za inferenciju.

Pokretanje (iz korena projekta):
    python tests/test_inference.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import inference  # noqa: E402


def test_preprocess_matches_training():
    """Za sliku 32x32 preprocess mora dati isto sto i pipeline treniranja."""
    X = np.load(ROOT / "data/processed/cifar10.npz")["X"]
    mean, std = inference._normalization()
    img = X[0]                                   # 32x32x3 uint8
    expected = (torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).float()
                / 255.0 - mean) / std
    got = inference.preprocess(Image.fromarray(img))
    assert torch.allclose(got, expected, atol=1e-5), "preprocess se razlikuje"


def test_preprocess_shapes():
    """Slike razlicitih formata i velicina daju tenzor 1x3x32x32."""
    for mode, size in [("RGB", (640, 480)), ("RGBA", (100, 300)),
                       ("L", (50, 50)), ("P", (33, 31))]:
        img = Image.new(mode, size)
        assert inference.preprocess(img).shape == (1, 3, 32, 32), (mode, size)


def test_accuracy_on_test_images(name="cnn_bn_tuned", n=500, min_acc=0.70):
    """Na delu test skupa tacnost mora biti blizu one iz izvestaja."""
    d = np.load(ROOT / "data/processed/cifar10.npz")
    X, y = d["X"], d["y"]          # npz je kompresovan: citati samo jednom
    split = pd.read_csv(ROOT / "configs/split_seed42.csv")
    idx = np.where(split["subset"] == "test")[0][:n]
    classes = inference.load_model(name)[1]
    ok = 0
    for i in idx:
        top = inference.predict(Image.fromarray(X[i]), name)[0][0]
        ok += top == classes[int(y[i])]
    acc = ok / len(idx)
    print(f"{name}: tacnost na {len(idx)} test slika = {acc:.3f}")
    assert acc >= min_acc, f"tacnost {acc:.3f} < {min_acc}"


if __name__ == "__main__":
    test_preprocess_matches_training()
    test_preprocess_shapes()
    test_accuracy_on_test_images()
    print("Svi testovi su prosli.")
