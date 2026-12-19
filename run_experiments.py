"""
Run the controlled CNN-vs-MLP hyperparameter experiments on ChanEst.

Expected files in --data-dir:
  6G_ChanEst_Dataset_10k_Samples.h5
  splits.npz
  scaling_factor.npy

Example:
  python run_experiments.py --data-dir . --device cuda
  python run_experiments.py --data-dir /content/drive/MyDrive/ChanEst --device auto

The script does not use ID-test or OOD-test metrics for model selection.
Best epoch and best configuration are selected using validation NMSE only.
"""

import argparse
import copy
import csv
import json
import math
import random
import statistics
import time
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, Subset

from experiment_config import (
    build_experiment_matrix, SEEDS_BY_RUN, DEFAULT_SEED,
    MAX_EPOCHS, EARLY_STOPPING_PATIENCE, GRADIENT_CLIP_NORM,
    WEIGHT_DECAY, TIMING_WARMUP, TIMING_REPEATS,
    CONDITION_TERCILES, MIN_GROUP_SIZE
)


# ------------------------------- Reproducibility -------------------------------

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device(requested):
    if requested != "auto":
        if requested == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("--device cuda requested, but CUDA is unavailable.")
        if requested == "mps" and not (
            hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        ):
            raise RuntimeError("--device mps requested, but MPS is unavailable.")
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def sync_device(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()


# --------------------------------- Data -----------------------------------------

def load_metadata(h5_path, n_samples):
    """Read condition metadata. Metadata is never passed to either network."""
    with h5py.File(h5_path, "r") as f:
        logs = f["logs"]
        def read_first(candidates, required=True):
            for key in candidates:
                if key in logs:
                    return np.asarray(logs[key]).reshape(-1)
            if required:
                raise KeyError(f"Missing metadata key; tried {candidates}")
            return None

        snr = read_first(["snrLog_dB", "snrLog"])
        doppler = read_first(["dopplerLog_Hz", "dopplerLog"])
        delay = read_first(["delaySpreadLog_s", "delaySpreadLog"], required=False)
        if delay is not None and "delaySpreadLog_s" in logs:
            delay = delay.astype(np.float64) * 1e9  # seconds -> ns
        profile_raw = read_first(["profileLog"], required=False)

    if len(snr) != n_samples or len(doppler) != n_samples:
        raise ValueError("SNR/Doppler metadata length does not match dataset.")
    profiles = None
    if profile_raw is not None:
        # Handles common MATLAB char-array layout [characters, samples].
        arr = np.asarray(profile_raw)
        if arr.ndim == 2 and arr.shape[1] == n_samples:
            profiles = []
            for i in range(n_samples):
                col = arr[:, i]
                if col.dtype.kind in "iu":
                    s = bytes(np.asarray(col, dtype=np.uint8)).decode(
                        "ascii", errors="ignore"
                    )
                else:
                    s = "".join(
                        x.decode() if isinstance(x, bytes) else str(x)
                        for x in col
                    )
                profiles.append(s.strip().replace("\x00", ""))
        elif arr.ndim == 1 and len(arr) == n_samples:
            profiles = [str(x.decode() if isinstance(x, bytes) else x).strip()
                        for x in arr]
    return {
        "snr": np.asarray(snr, dtype=np.float64),
        "doppler": np.asarray(doppler, dtype=np.float64),
        "delay_ns": None if delay is None else np.asarray(delay, dtype=np.float64),
        "profile": profiles,
    }


def load_data(data_dir, batch_size, seed, num_workers=0):
    data_dir = Path(data_dir)
    h5_path = data_dir / "6G_ChanEst_Dataset_10k_Samples.h5"
    split_path = data_dir / "splits.npz"
    scale_path = data_dir / "scaling_factor.npy"

    for path in (h5_path, split_path, scale_path):
        if not path.exists():
            raise FileNotFoundError(f"Required file not found: {path}")

    with h5py.File(h5_path, "r") as f:
        X_np = np.asarray(f["X_input"], dtype=np.float32)
        Y_np = np.asarray(f["Y_label"], dtype=np.float32)

    if X_np.shape != Y_np.shape:
        raise ValueError(f"X/Y shape mismatch: {X_np.shape} vs {Y_np.shape}")
    if X_np.ndim != 4:
        raise ValueError(f"Expected [N,C,H,W], got {X_np.shape}")
    if X_np.shape[1] != 2:
        raise ValueError(
            f"Expected two real/imag channels at axis 1; got {X_np.shape}. "
            "Check HDF5 axis order before training."
        )

    with np.load(split_path) as f:
        split = {k: f[k].copy() for k in
                 ("train_idx", "val_idx", "id_test_idx", "ood_test_idx")}
        split_threshold = float(f["threshold"]) if "threshold" in f else float("nan")

    all_idx = np.concatenate(list(split.values()))
    if len(np.unique(all_idx)) != len(all_idx) or len(all_idx) != len(X_np):
        raise ValueError("Split indices overlap or do not cover the dataset exactly.")
    if all_idx.min() < 0 or all_idx.max() >= len(X_np):
        raise ValueError("Split index outside dataset range.")

    scale = float(np.load(scale_path))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError(f"Invalid scaling factor: {scale}")

    # Keep the repository's existing global scaling protocol unchanged.
    X = torch.from_numpy(X_np / scale)
    Y = torch.from_numpy(Y_np / scale)
    dataset = TensorDataset(X, Y)

    generator = torch.Generator().manual_seed(seed)
    loaders = {}
    for name, idx in split.items():
        subset = Subset(dataset, idx.tolist())
        loaders[name] = DataLoader(
            subset, batch_size=batch_size,
            shuffle=(name == "train_idx"),
            generator=generator if name == "train_idx" else None,
            num_workers=num_workers, pin_memory=torch.cuda.is_available()
        )

    metadata = load_metadata(h5_path, len(X_np))
    metadata["split_threshold"] = split_threshold
    metadata["scale"] = scale
    metadata["split"] = split
    return loaders, metadata, tuple(X_np.shape)


# --------------------------------- Models ---------------------------------------

class MLP(nn.Module):
    def __init__(self, input_shape, width, layers, dropout):
        super().__init__()
        n = int(np.prod(input_shape))
        blocks = []
        in_features = n
        for _ in range(layers):
            blocks += [nn.Linear(in_features, width), nn.ReLU()]
            if dropout > 0:
                blocks.append(nn.Dropout(dropout))
            in_features = width
        blocks.append(nn.Linear(in_features, n))
        self.net = nn.Sequential(*blocks)
        self.output_shape = input_shape

    def forward(self, x):
        y = self.net(torch.flatten(x, start_dim=1))
        return y.reshape(x.shape[0], *self.output_shape)


class CNN(nn.Module):
    def __init__(self, input_shape, width, layers, dropout):
        super().__init__()
        blocks = []
        in_channels = input_shape[0]
        for _ in range(layers):
            blocks += [
                nn.Conv2d(in_channels, width, kernel_size=3, padding=1),
                nn.ReLU()
            ]
            if dropout > 0:
                # Match the existing repository implementation (channel-wise dropout).
                blocks.append(nn.Dropout2d(dropout))
            in_channels = width
        blocks.append(nn.Conv2d(in_channels, input_shape[0], kernel_size=3, padding=1))
        self.net = nn.Sequential(*blocks)

    def forward(self, x):
        return self.net(x)


def build_model(architecture, input_shape, cfg):
    if architecture == "MLP":
        return MLP(input_shape, cfg["width"], cfg["layers"], cfg["dropout"])
    if architecture == "CNN":
        return CNN(input_shape, cfg["width"], cfg["layers"], cfg["dropout"])
    raise ValueError(architecture)


# ------------------------------- Metrics ----------------------------------------

def nmse_db(pred, target):
    # Proposal definition: global squared-error energy / target energy.
    numerator = np.sum((pred - target) ** 2, dtype=np.float64)
    denominator = np.sum(target ** 2, dtype=np.float64)
    return float(10.0 * np.log10(max(numerator, 1e-30) / max(denominator, 1e-30)))


def six_metrics(pred, target):
    err = pred - target
    mse = float(np.mean(err ** 2, dtype=np.float64))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(err), dtype=np.float64))
    sse = float(np.sum(err ** 2, dtype=np.float64))
    centred = target - np.mean(target, dtype=np.float64)
    sst = float(np.sum(centred ** 2, dtype=np.float64))
    r2 = float(1.0 - sse / max(sst, 1e-30))
    return {
        "nmse_db": nmse_db(pred, target),
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
    }


def worst_condition_nmse(pred, target, snr, doppler):
    """Worst (largest) NMSE among 3 SNR + 3 Doppler tercile groups."""
    groups = {}
    for label, values in (("snr", snr), ("doppler", doppler)):
        edges = np.quantile(values, [1/3, 2/3])
        bins = np.digitize(values, edges, right=False)
        for group in range(CONDITION_TERCILES):
            mask = bins == group
            if int(mask.sum()) >= MIN_GROUP_SIZE:
                groups[f"{label}_tercile_{group + 1}"] = nmse_db(
                    pred[mask], target[mask]
                )
    if not groups:
        return float("nan"), "", groups
    worst_name = max(groups, key=groups.get)
    return float(groups[worst_name]), worst_name, groups


def predict_all(model, loader, device, scale):
    model.eval()
    preds, targets = [], []
    with torch.inference_mode():
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True)
            out = model(xb)
            preds.append(out.cpu().numpy() * scale)
            targets.append(yb.numpy() * scale)
    return np.concatenate(preds), np.concatenate(targets)


def measure_inference(model, input_shape, device, batch_size, scale=1.0):
    model.eval()
    x = torch.zeros((batch_size, *input_shape), device=device)
    with torch.inference_mode():
        for _ in range(TIMING_WARMUP):
            _ = model(x)
        sync_device(device)
        durations = []
        for _ in range(TIMING_REPEATS):
            sync_device(device)
            t0 = time.perf_counter()
            _ = model(x)
            sync_device(device)
            durations.append(time.perf_counter() - t0)
    return {
        "median_batch_ms": float(np.median(durations) * 1000),
        "median_ms_per_sample": float(np.median(durations) * 1000 / batch_size),
    }


# -------------------------------- Training ---------------------------------------

def train_one(model, train_loader, val_loader, device, cfg, out_path):
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=cfg["lr"], weight_decay=WEIGHT_DECAY
    )
    best_val = float("inf")
    best_epoch = 0
    best_state = None
    stale = 0
    history = []
    start = time.perf_counter()

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        train_sum, train_n = 0.0, 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            output = model(xb)
            loss = criterion(output, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), GRADIENT_CLIP_NORM)
            optimizer.step()
            train_sum += float(loss.item()) * xb.shape[0]
            train_n += xb.shape[0]
        train_loss = train_sum / max(train_n, 1)

        model.eval()
        val_num, val_den, val_loss_sum, val_n = 0.0, 0.0, 0.0, 0
        with torch.inference_mode():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                output = model(xb)
                loss = criterion(output, yb)
                val_loss_sum += float(loss.item()) * xb.shape[0]
                val_n += xb.shape[0]
                val_num += float(torch.sum((output - yb) ** 2).item())
                val_den += float(torch.sum(yb ** 2).item())
        val_loss = val_loss_sum / max(val_n, 1)
        val_nmse = 10.0 * math.log10(max(val_num, 1e-30) / max(val_den, 1e-30))
        history.append({
            "epoch": epoch, "train_mse": train_loss,
            "val_mse": val_loss, "val_nmse_db": val_nmse
        })
        print(f"    epoch {epoch:02d}: train MSE={train_loss:.6g}, "
              f"val NMSE={val_nmse:.3f} dB")

        if np.isfinite(val_nmse) and val_nmse < best_val - 1e-8:
            best_val = val_nmse
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            torch.save(best_state, out_path)
            stale = 0
        else:
            stale += 1
            if stale >= EARLY_STOPPING_PATIENCE:
                break

        if not np.isfinite(val_nmse):
            break

    if best_state is None:
        raise RuntimeError("Training produced no finite validation checkpoint.")
    model.load_state_dict(best_state)
    return {
        "best_epoch": best_epoch,
        "best_val_nmse_db": float(best_val),
        "epochs_run": len(history),
        "training_seconds": float(time.perf_counter() - start),
        "history": history,
    }


def evaluate_split(model, loader, indices, metadata, device, scale, input_shape):
    pred, target = predict_all(model, loader, device, scale)
    snr = metadata["snr"][indices]
    doppler = metadata["doppler"][indices]
    result = six_metrics(pred, target)
    worst, worst_group, group_details = worst_condition_nmse(
        pred, target, snr, doppler
    )
    result["worst_condition_nmse_db"] = worst
    result["worst_condition_group"] = worst_group
    result["condition_groups_json"] = json.dumps(group_details, sort_keys=True)
    # SNR-bin curves are retained for the final best-model plot.
    return result, pred, target, snr, doppler


# ---------------------------------- Plots ----------------------------------------

def save_training_plot(best_histories, out_dir):
    fig, ax = plt.subplots(figsize=(8, 5))
    for label, hist in best_histories.items():
        ax.plot([x["epoch"] for x in hist],
                [x["train_mse"] for x in hist], linestyle="--",
                label=f"{label} train")
        ax.plot([x["epoch"] for x in hist],
                [x["val_mse"] for x in hist], label=f"{label} validation")
    ax.set(xlabel="Epoch", ylabel="MSE (normalised)", title="Training curves")
    ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig(out_dir / "training_curves_best.png", dpi=250)
    plt.close(fig)


def save_main_effect_plot(rows, out_dir):
    # Main effects are plotted on validation NMSE to avoid test-set tuning.
    fig, ax = plt.subplots(figsize=(10, 5.5))
    effects = [
        ("R01", "LR high"), ("R02", "LR low"),
        ("R03", "Batch 32"), ("R04", "Batch 128"),
        ("R05", "Layers 2"), ("R06", "Layers 4"),
        ("R07", "Width 16"), ("R08", "Width 64"),
        ("R09", "Dropout 0"), ("R10", "Dropout .5"),
    ]
    for arch in ("MLP", "CNN"):
        centre = [r for r in rows if r["architecture"] == arch
                  and r["run_id"] == "R00"]
        if not centre:
            continue
        centre_mean = float(np.mean([r["val_nmse_db"] for r in centre]))
        xs, ys, labels = [], [], []
        for run_id, label in effects:
            found = [r for r in rows if r["architecture"] == arch
                     and r["run_id"] == run_id]
            if found:
                xs.append(len(xs)); ys.append(found[0]["val_nmse_db"] - centre_mean)
                labels.append(label)
        ax.plot(xs, ys, marker="o", label=arch)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(range(len(effects)), [x[1] for x in effects], rotation=35, ha="right")
    ax.set_ylabel("Change in validation NMSE vs centre (dB)")
    ax.set_title("One-factor-at-a-time sensitivity (negative is better)")
    ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig(out_dir / "main_effects_validation_nmse.png", dpi=250)
    plt.close(fig)


def save_best_comparison(best, baseline, out_dir):
    metrics = ["nmse_db", "rmse", "mae", "r2", "worst_condition_nmse_db"]
    for split_name in ("id", "ood"):
        fig, axes = plt.subplots(1, len(metrics), figsize=(15, 4))
        for ax, metric in zip(axes, metrics):
            names = ["Identity", "MLP", "CNN"]
            vals = [
                baseline[split_name][metric],
                best["MLP"][split_name][metric],
                best["CNN"][split_name][metric],
            ]
            ax.bar(names, vals)
            ax.set_title(metric.replace("_", "\n"))
            ax.tick_params(axis="x", rotation=35)
            ax.grid(axis="y", alpha=0.25)
        fig.suptitle(f"{split_name.upper()} test comparison")
        fig.tight_layout()
        fig.savefig(out_dir / f"{split_name}_metric_comparison.png", dpi=250)
        plt.close(fig)


def save_snr_plot(best_payload, baseline_payload, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for ax, split_name in zip(axes, ("id", "ood")):
        payloads = [("Identity", baseline_payload[split_name])]
        payloads += [(a, best_payload[a][split_name]) for a in ("MLP", "CNN")]
        for label, p in payloads:
            snr, pred, target = p["snr"], p["pred"], p["target"]
            edges = np.quantile(snr, [0, 1/3, 2/3, 1])
            centres, vals = [], []
            for i in range(3):
                mask = (snr >= edges[i]) & (
                    snr <= edges[i+1] if i == 2 else snr < edges[i+1]
                )
                if mask.any():
                    centres.append(float(np.mean(snr[mask])))
                    vals.append(nmse_db(pred[mask], target[mask]))
            ax.plot(centres, vals, marker="o", label=label)
        ax.set_title(f"{split_name.upper()} test")
        ax.set_xlabel("Mean SNR in tercile (dB)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("NMSE (dB)")
    axes[1].legend()
    fig.suptitle("NMSE versus SNR: best validation-selected models")
    fig.tight_layout(); fig.savefig(out_dir / "nmse_vs_snr.png", dpi=250)
    plt.close(fig)


def save_tradeoff_plot(rows, out_dir):
    # Plot best run per architecture; x is per-sample batch-1 latency.
    chosen = {}
    for arch in ("MLP", "CNN"):
        candidates = [r for r in rows if r["architecture"] == arch]
        chosen[arch] = min(candidates, key=lambda r: r["val_nmse_db"])
    fig, ax = plt.subplots(figsize=(7, 5))
    for arch, r in chosen.items():
        ax.scatter(r["inference_batch1_ms_per_sample"], r["ood_nmse_db"],
                   s=max(30, r["parameters"] / 1500), label=arch)
        ax.annotate(f"{arch} ({r['parameters']:,} params)",
                    (r["inference_batch1_ms_per_sample"], r["ood_nmse_db"]),
                    xytext=(6, 6), textcoords="offset points")
    ax.set(xlabel="Median inference latency (ms/sample, batch=1)",
           ylabel="OOD NMSE (dB)", title="Accuracy–latency–model-size trade-off")
    ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig(out_dir / "accuracy_latency_tradeoff.png", dpi=250)
    plt.close(fig)


# ---------------------------------- Main -----------------------------------------

def main():
    global MAX_EPOCHS, EARLY_STOPPING_PATIENCE, TIMING_WARMUP, TIMING_REPEATS
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("."))
    parser.add_argument("--output-dir", type=Path, default=Path("experiment_results"))
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-epochs", type=int, default=MAX_EPOCHS)
    parser.add_argument("--patience", type=int, default=EARLY_STOPPING_PATIENCE)
    parser.add_argument("--quick", action="store_true",
                        help="Smoke test: only centre config, one seed, 2 epochs.")
    args = parser.parse_args()

    if args.max_epochs:
        MAX_EPOCHS = args.max_epochs
    if args.patience:
        EARLY_STOPPING_PATIENCE = args.patience
    if args.quick:
        MAX_EPOCHS = 2
        EARLY_STOPPING_PATIENCE = 2
        TIMING_WARMUP = 2
        TIMING_REPEATS = 5

    device = choose_device(args.device)
    out_dir = args.output_dir
    (out_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    (out_dir / "histories").mkdir(parents=True, exist_ok=True)
    (out_dir / "plots").mkdir(parents=True, exist_ok=True)
    print(f"Device: {device}")

    matrix = build_experiment_matrix()
    if args.quick:
        matrix = matrix[:1]

    # Load once per run using the configured batch size. Batch size is part of each run.
    all_rows = []
    histories = {}
    best_payload = {}
    baseline_payload = {}
    baseline_metrics = {}
    for arch in ("MLP", "CNN"):
        for cfg in matrix:
            seeds = ([DEFAULT_SEED] if args.quick else
                     SEEDS_BY_RUN.get(cfg["run_id"], [DEFAULT_SEED]))
            for seed in seeds:
                set_seed(seed)
                loaders, metadata, full_shape = load_data(
                    args.data_dir, cfg["batch_size"], seed, args.num_workers
                )
                input_shape = tuple(full_shape[1:])
                model = build_model(arch, input_shape, cfg).to(device)
                params = sum(p.numel() for p in model.parameters() if p.requires_grad)
                run_key = f"{arch}_{cfg['run_id']}_seed{seed}"
                ckpt = out_dir / "checkpoints" / f"{run_key}.pt"

                print(f"\n[{run_key}] cfg={cfg} | params={params:,}")
                train_result = train_one(
                    model, loaders["train_idx"], loaders["val_idx"],
                    device, cfg, ckpt
                )
                history_path = out_dir / "histories" / f"{run_key}.json"
                history_path.write_text(json.dumps(train_result["history"], indent=2))
                histories[run_key] = train_result["history"]

                # Validation metrics for model selection.
                val_idx = metadata["split"]["val_idx"]
                val_result, _, _, _, _ = evaluate_split(
                    model, loaders["val_idx"], val_idx, metadata,
                    device, metadata["scale"], input_shape
                )
                # Final evaluation on ID and OOD only after training/model selection.
                id_result, id_pred, id_target, id_snr, id_fd = evaluate_split(
                    model, loaders["id_test_idx"], metadata["split"]["id_test_idx"],
                    metadata, device, metadata["scale"], input_shape
                )
                ood_result, ood_pred, ood_target, ood_snr, ood_fd = evaluate_split(
                    model, loaders["ood_test_idx"], metadata["split"]["ood_test_idx"],
                    metadata, device, metadata["scale"], input_shape
                )
                t1 = measure_inference(model, input_shape, device, 1)
                t128 = measure_inference(model, input_shape, device, 128)

                row = {
                    "architecture": arch, "run_id": cfg["run_id"],
                    "label": cfg["label"], "seed": seed,
                    **{k: cfg[k] for k in ("lr", "batch_size", "layers", "width", "dropout")},
                    "parameters": params,
                    "best_epoch": train_result["best_epoch"],
                    "epochs_run": train_result["epochs_run"],
                    "training_seconds": train_result["training_seconds"],
                    "val_nmse_db": val_result["nmse_db"],
                    "val_rmse": val_result["rmse"], "val_mae": val_result["mae"],
                    "val_r2": val_result["r2"],
                    **{f"id_{k}": v for k, v in id_result.items()},
                    **{f"ood_{k}": v for k, v in ood_result.items()},
                    "id_nmse_db": id_result["nmse_db"],
                    "ood_nmse_db": ood_result["nmse_db"],
                    "id_to_ood_gap_db": ood_result["nmse_db"] - id_result["nmse_db"],
                    "inference_batch1_ms_per_sample": t1["median_ms_per_sample"],
                    "inference_batch128_ms_per_sample": t128["median_ms_per_sample"],
                    "inference_batch128_ms_per_batch": t128["median_batch_ms"],
                    "checkpoint": str(ckpt),
                    "history_file": str(history_path),
                }
                all_rows.append(row)

                if arch not in best_payload or val_result["nmse_db"] < best_payload[arch]["val_nmse_db"]:
                    best_payload[arch] = {
                        "val_nmse_db": val_result["nmse_db"],
                        "run_key": run_key, "history": train_result["history"],
                        "id": {"pred": id_pred, "target": id_target,
                               "snr": id_snr, "doppler": id_fd, **id_result},
                        "ood": {"pred": ood_pred, "target": ood_target,
                                "snr": ood_snr, "doppler": ood_fd, **ood_result},
                    }

                # Identity baseline is independent of architecture; compute once.
                if arch == "MLP" and cfg["run_id"] == matrix[0]["run_id"] and seed == seeds[0]:
                    for split_name, loader_name in (("id", "id_test_idx"), ("ood", "ood_test_idx")):
                        idx = metadata["split"][loader_name]
                        # Input and target from the same split, preserving loader order.
                        x_arr, y_arr = [], []
                        for xb, yb in loaders[loader_name]:
                            x_arr.append(xb.numpy() * metadata["scale"])
                            y_arr.append(yb.numpy() * metadata["scale"])
                        x_arr, y_arr = np.concatenate(x_arr), np.concatenate(y_arr)
                        snr = metadata["snr"][idx]
                        baseline_payload[split_name] = {
                            "pred": x_arr, "target": y_arr, "snr": snr
                        }
                        baseline_metrics[split_name] = six_metrics(x_arr, y_arr)
                        w, g, d = worst_condition_nmse(
                            x_arr, y_arr, snr, metadata["doppler"][idx]
                        )
                        baseline_metrics[split_name]["worst_condition_nmse_db"] = w
                        baseline_metrics[split_name]["worst_condition_group"] = g

    # Save flat CSV.
    csv_path = out_dir / "metrics.csv"
    fieldnames = sorted({k for row in all_rows for k in row})
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)

    # Save seed-aggregated centre-point summary.
    centre_summary = {}
    for arch in ("MLP", "CNN"):
        centre_rows = [r for r in all_rows if r["architecture"] == arch and r["run_id"] == "R00"]
        centre_summary[arch] = {
            "n_seeds": len(centre_rows),
            "val_nmse_mean_db": float(np.mean([r["val_nmse_db"] for r in centre_rows])),
            "val_nmse_std_db": float(np.std([r["val_nmse_db"] for r in centre_rows], ddof=1))
                if len(centre_rows) > 1 else None,
            "id_nmse_mean_db": float(np.mean([r["id_nmse_db"] for r in centre_rows])),
            "ood_nmse_mean_db": float(np.mean([r["ood_nmse_db"] for r in centre_rows])),
        }
    (out_dir / "centre_seed_summary.json").write_text(json.dumps(centre_summary, indent=2))
    (out_dir / "identity_baseline.json").write_text(json.dumps(baseline_metrics, indent=2))

    # Plot best validation-selected configurations.
    best_plot_payload = {}
    best_histories = {}
    for arch in ("MLP", "CNN"):
        best_plot_payload[arch] = best_payload[arch]
        best_histories[arch] = best_payload[arch]["history"]
    save_training_plot(best_histories, out_dir / "plots")
    save_main_effect_plot(all_rows, out_dir / "plots")
    save_best_comparison(
        {a: {"id": best_payload[a]["id"], "ood": best_payload[a]["ood"]} for a in ("MLP", "CNN")},
        baseline_metrics, out_dir / "plots"
    )
    save_snr_plot(
        {a: {"id": best_payload[a]["id"], "ood": best_payload[a]["ood"]} for a in ("MLP", "CNN")},
        baseline_payload, out_dir / "plots"
    )
    save_tradeoff_plot(all_rows, out_dir / "plots")

    print("\nExperiment suite completed.")
    print(f"Metrics: {csv_path}")
    print(f"Plots: {out_dir / 'plots'}")
    for arch in ("MLP", "CNN"):
        print(f"Best {arch}: {best_payload[arch]['run_key']} "
              f"(validation NMSE {best_payload[arch]['val_nmse_db']:.3f} dB)")


if __name__ == "__main__":
    main()
