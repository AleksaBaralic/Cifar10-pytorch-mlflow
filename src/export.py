"""Trenira optimizovane modele na celom trainval skupu (45.000 slika),
ocenjuje ih na test skupu i cuva tezine za aplikaciju.

Za razliku od train.py (cross-validacija radi evaluacije), ovde se model
trenira jednom, sa hiperparametrima iz configs/tuned/*.yaml, i cuva se.

Primeri:
    python src/export.py                       # svih 5 modela
    python src/export.py --models resnet_tuned # samo jedan
"""
import os
os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")

import argparse
import json
import logging
import time
from pathlib import Path

import mlflow
import numpy as np
import torch
import torch.nn.functional as F
import yaml

from models import build_model, count_parameters, model_size_mb
from train import (DEFAULTS, NUM_CLASSES, ROOT, augment, compute_metrics,
                   load_data, make_optimizer, predict, prep)
from utils import get_device, get_env_info, set_seed

CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]
MODEL_NAMES = ["mlp_tuned", "cnn_tuned", "cnn_bn_tuned",
               "cnn_bn_aug_tuned", "resnet_tuned"]
log = logging.getLogger("export")


def train_final(cfg, X, y, tv_idx, test_idx, mean, std, device):
    set_seed(cfg["seed"])
    model = build_model(cfg["model"], **cfg["model_params"]).to(device)
    opt = make_optimizer(cfg, model)
    sched = (torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"])
             if cfg["scheduler"] == "cosine" else None)
    train_time = 0.0
    for epoch in range(1, cfg["epochs"] + 1):
        t0 = time.perf_counter()
        model.train()
        perm = tv_idx[torch.randperm(len(tv_idx)).numpy()]
        total, n = 0.0, 0
        for s in range(0, len(perm), cfg["batch_size"]):
            b = torch.from_numpy(perm[s:s + cfg["batch_size"]])
            xb = prep(X[b], mean, std, device)
            yb = y[b].to(device)
            if cfg["augment"]:
                xb = augment(xb)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(xb), yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(b)
            n += len(b)
        if sched:
            sched.step()
        dt = time.perf_counter() - t0
        train_time += dt
        mlflow.log_metrics({"train_loss": total / n, "epoch_time_s": dt},
                           step=epoch)
        log.info("epoha %2d/%d | train_loss %.4f | %.1fs",
                 epoch, cfg["epochs"], total / n, dt)

    # test skup se koristi samo ovde, jednom, na kraju
    t0 = time.perf_counter()
    logits = predict(model, X, test_idx, mean, std, device)
    inf_ms = (time.perf_counter() - t0) / len(test_idx) * 1000
    probs = F.softmax(logits.double(), dim=1).numpy()
    metrics = compute_metrics(y[test_idx].numpy(), probs)
    metrics["test_loss"] = F.cross_entropy(logits, y[test_idx]).item()
    metrics["train_time_s"] = train_time
    metrics["inference_ms_per_image"] = inf_ms
    return model, metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=MODEL_NAMES,
                        help="imena iz configs/tuned (bez .yaml)")
    args = parser.parse_args()

    out_dir = ROOT / "models"
    res_dir = ROOT / "results" / "final"
    log_dir = ROOT / "logs"
    for d in (out_dir, res_dir, log_dir):
        d.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(message)s",
        handlers=[logging.FileHandler(log_dir / "final_training.log",
                                      mode="a", encoding="utf-8"),
                  logging.StreamHandler()])

    device = get_device()
    X, y, tv_idx, mean, std = load_data()
    test_idx = np.setdiff1d(np.arange(len(y)), tv_idx)
    mean, std = mean.to(device), std.to(device)
    (out_dir / "classes.json").write_text(json.dumps(CLASSES, indent=2))
    env = get_env_info()

    mlflow.set_tracking_uri((ROOT / "mlruns").as_uri())
    mlflow.set_experiment("cifar10_final")

    for name in args.models:
        cfg = {**DEFAULTS,
               **yaml.safe_load((ROOT / "configs" / "tuned" / f"{name}.yaml")
                                .read_text())}
        log.info("=== %s | trening na %d slika, test na %d ===",
                 name, len(tv_idx), len(test_idx))
        with mlflow.start_run(run_name=name):
            flat = {k: (json.dumps(v) if isinstance(v, (dict, list)) else v)
                    for k, v in cfg.items()}
            mlflow.log_params(flat)
            mlflow.log_param("train_images", len(tv_idx))
            mlflow.set_tags({"git_commit": env["git_commit"],
                             "torch": env["packages"]["torch"],
                             "purpose": "final model for the app"})
            model, metrics = train_final(cfg, X, y, tv_idx, test_idx,
                                         mean, std, device)
            info = {"n_params": count_parameters(model),
                    "model_size_mb": model_size_mb(model)}
            mlflow.log_metrics({**metrics, **info})

            torch.save({"name": name, "model": cfg["model"],
                        "model_params": cfg["model_params"],
                        "classes": CLASSES,
                        "state_dict": {k: v.cpu() for k, v in
                                       model.state_dict().items()}},
                       out_dir / f"{name}.pt")
            summary = {"name": name, **info, **metrics}
            (res_dir / f"{name}.json").write_text(json.dumps(summary, indent=2))
            mlflow.log_artifact(str(res_dir / f"{name}.json"))
        log.info("GOTOVO %s | test acc %.4f | macro-F1 %.4f | %.1fs",
                 name, metrics["accuracy"], metrics["macro_f1"],
                 metrics["train_time_s"])


if __name__ == "__main__":
    main()
