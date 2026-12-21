"""Inferencija: ucitavanje sacuvanog modela i klasifikacija jedne slike.

Koristi se u aplikaciji (app.py), a moze i samostalno:
    python src/inference.py putanja/do/slike.jpg --model cnn_bn_tuned
"""
import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

from models import build_model

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
IMG_SIZE = 32


@lru_cache(maxsize=1)
def _normalization():
    norm = json.loads((ROOT / "configs/normalization.json").read_text())
    mean = torch.tensor(norm["mean"], dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(norm["std"], dtype=torch.float32).view(1, 3, 1, 1)
    return mean, std


def available_models():
    """Imena sacuvanih modela (bez ekstenzije)."""
    return sorted(p.stem for p in MODELS_DIR.glob("*.pt"))


@lru_cache(maxsize=None)
def load_model(name: str):
    """Ucitava model iz models/<name>.pt (kesira se posle prvog poziva)."""
    ckpt = torch.load(MODELS_DIR / f"{name}.pt", map_location="cpu",
                      weights_only=True)
    model = build_model(ckpt["model"], **ckpt["model_params"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt["classes"]


def _to_square_32(image: Image.Image) -> Image.Image:
    """Isti koraci kao u preprocess(), ali vraca PIL sliku 32x32."""
    image = ImageOps.exif_transpose(image)        # ispravi rotaciju sa telefona
    if image.mode in ("RGBA", "LA", "P"):         # providnost -> bela pozadina
        image = image.convert("RGBA")
        bg = Image.new("RGBA", image.size, (255, 255, 255, 255))
        image = Image.alpha_composite(bg, image)
    image = image.convert("RGB")
    w, h = image.size                              # isecanje centralnog kvadrata
    side = min(w, h)
    left, top = (w - side) // 2, (h - side) // 2
    image = image.crop((left, top, left + side, top + side))
    return image.resize((IMG_SIZE, IMG_SIZE), Image.LANCZOS)


def preprocess_preview(image: Image.Image) -> Image.Image:
    """Slika 32x32 koju model zaista vidi (za prikaz u aplikaciji)."""
    return _to_square_32(image)


def preprocess(image: Image.Image) -> torch.Tensor:
    """PIL slika (bilo koje velicine) -> tenzor 1x3x32x32, normalizovan
    na isti nacin kao pri treniranju."""
    image = _to_square_32(image)
    x = torch.from_numpy(np.asarray(image).copy())
    x = x.permute(2, 0, 1).unsqueeze(0).float() / 255.0
    mean, std = _normalization()
    return (x - mean) / std


@torch.no_grad()
def predict(image: Image.Image, model_name: str):
    """Vraca listu (klasa, verovatnoca) sortiranu od najvece verovatnoce."""
    model, classes = load_model(model_name)
    probs = F.softmax(model(preprocess(image)), dim=1)[0].tolist()
    return sorted(zip(classes, probs), key=lambda t: t[1], reverse=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image")
    parser.add_argument("--model", default="cnn_bn_tuned")
    args = parser.parse_args()
    for cls, p in predict(Image.open(args.image), args.model):
        print(f"{cls:12s} {p * 100:6.2f}%")


if __name__ == "__main__":
    main()
