import os
import math
import argparse
import random
import csv
import json
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

import matplotlib.pyplot as plt

from config_mm import get_config
from dataset_mm import MultiModalImputationDataset, collate_mm, load_samples_cached
from csdi_mm_moe import CSDI_MultiModal_MoE

RAW_WAM_CHANNELS = {
    "heart_rate": 1,
    "oxygen_saturation": 2,
    "stress": 3,
    "respiratory_rate": 4,
    "activity_calorie": 5,
}


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def eval_one_epoch_rmse(model, loader, device, n_samples=2, desc="val", cgm_scale=1.0):
    """Compute RMSE on *target_mask* region (the held-out missing in val/test)."""
    model.eval()
    total_mse = 0.0
    total_cnt = 0.0

    pbar = tqdm(loader, desc=f"[{desc}] sampling (n_samples={n_samples})", leave=False)
    for batch in pbar:
        samples, observed_data, target_mask, observed_mask, tp, moe_w = model.evaluate(
            batch, n_samples=n_samples
        )
        pred = samples.median(dim=1).values  # (B,K,L)

        err = (pred - observed_data) ** 2
        mse = (err * target_mask).sum().item()
        cnt = target_mask.sum().item()

        total_mse += mse
        total_cnt += cnt

        rmse_running = math.sqrt(total_mse / max(total_cnt, 1.0)) * float(cgm_scale)
        pbar.set_postfix(rmse=f"{rmse_running:.4f}")

    rmse = math.sqrt(total_mse / max(total_cnt, 1.0)) * float(cgm_scale)
    return float(rmse)


def switch_load_balance_loss(moe_w: torch.Tensor) -> torch.Tensor:
    """
    Switch-style auxiliary load-balancing loss over experts.
    For balanced routing, this term approaches 0.
    """
    if moe_w is None:
        return torch.tensor(0.0)
    if moe_w.ndim != 2:
        raise ValueError(f"Expected moe_w with shape (B,E), got {tuple(moe_w.shape)}")

    probs = torch.clamp(moe_w, min=1e-9)
    importance = probs.mean(dim=0)  # (E,)

    top1 = torch.argmax(probs, dim=-1)  # (B,)
    load = torch.nn.functional.one_hot(top1, num_classes=probs.shape[1]).float().mean(dim=0)  # (E,)

    raw = probs.shape[1] * torch.sum(importance * load)  # balanced ~= 1
    return raw - 1.0


def save_rmse_plot(out_png: str, eval_epochs, val_rmse_epoch):
    os.makedirs(os.path.dirname(out_png) or ".", exist_ok=True)
    plt.figure()
    plt.plot(eval_epochs, val_rmse_epoch, marker="o")
    plt.xlabel("Epoch")
    plt.ylabel("Val RMSE")
    plt.title("Validation RMSE vs Epoch")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out_png)
    plt.close()


def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)
    return p


def _to_np(x):
    if torch.is_tensor(x):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _parse_drop_wam_channels(spec: str):
    if spec is None:
        return set(), []
    s = str(spec).strip()
    if s == "":
        return set(), []

    drop_raw = set()
    drop_names = []
    for tok in [t.strip() for t in s.split(",") if t.strip()]:
        key = tok.lower()
        if key.isdigit():
            idx = int(key)
            if idx not in RAW_WAM_CHANNELS.values():
                raise ValueError(
                    f"Unsupported WAM channel index to drop: {idx}. "
                    f"Supported indices: {sorted(RAW_WAM_CHANNELS.values())}"
                )
            name = [k for k, v in RAW_WAM_CHANNELS.items() if v == idx][0]
        else:
            if key not in RAW_WAM_CHANNELS:
                raise ValueError(
                    f"Unsupported WAM channel name to drop: {tok}. "
                    f"Supported names: {sorted(RAW_WAM_CHANNELS.keys())}"
                )
            name = key
            idx = RAW_WAM_CHANNELS[key]
        if idx not in drop_raw:
            drop_raw.add(idx)
            drop_names.append(name)
    return drop_raw, drop_names


def _obs_count_per_channel(samples):
    if len(samples) <= 0:
        raise ValueError("samples is empty")
    k = int(_to_np(samples[0]["irg_ts_mask"]).shape[1])
    obs = np.zeros(k, dtype=np.float64)
    for s in samples:
        m = (_to_np(s["irg_ts_mask"]) > 0.5).astype(np.float32)
        obs += m.sum(axis=0)
    return obs


def _slice_feature_channels(samples, active_idx):
    active_idx = np.asarray(active_idx, dtype=np.int64)
    out = []
    for s in samples:
        t = dict(s)
        t["irg_ts"] = _to_np(s["irg_ts"])[:, active_idx].astype(np.float32)
        t["irg_ts_mask"] = (_to_np(s["irg_ts_mask"])[:, active_idx] > 0.5).astype(np.float32)
        if "cond_mask" in s:
            t["cond_mask"] = (_to_np(s["cond_mask"])[:, active_idx] > 0.5).astype(np.float32)
        out.append(t)
    return out


def _fit_zscore_from_train_observed(train_samples, eps=1e-6):
    k = int(_to_np(train_samples[0]["irg_ts"]).shape[1])
    cnt = np.zeros(k, dtype=np.float64)
    s1 = np.zeros(k, dtype=np.float64)
    s2 = np.zeros(k, dtype=np.float64)
    for s in train_samples:
        v = _to_np(s["irg_ts"]).astype(np.float64)
        m = (_to_np(s["irg_ts_mask"]) > 0.5).astype(np.float64)
        cnt += m.sum(axis=0)
        s1 += (v * m).sum(axis=0)
        s2 += ((v ** 2) * m).sum(axis=0)
    denom = np.maximum(cnt, 1.0)
    mean = s1 / denom
    var = (s2 / denom) - (mean ** 2)
    var = np.maximum(var, 0.0)
    std = np.sqrt(var)
    std = np.where(std > float(eps), std, 1.0)
    return mean.astype(np.float32), std.astype(np.float32), cnt.astype(np.int64)


def _apply_zscore(samples, mean, std):
    mean = np.asarray(mean, dtype=np.float32).reshape(1, -1)
    std = np.asarray(std, dtype=np.float32).reshape(1, -1)
    out = []
    for s in samples:
        t = dict(s)
        v = _to_np(s["irg_ts"]).astype(np.float32)
        m = (_to_np(s["irg_ts_mask"]) > 0.5).astype(np.float32)
        v = ((v - mean) / std) * m
        t["irg_ts"] = v.astype(np.float32)
        t["irg_ts_mask"] = m
        out.append(t)
    return out


def summarize_samples(samples, split_name: str, active_feature_indices=None):
    n = len(samples)
    if n <= 0:
        return {
            "split": split_name,
            "n_samples": 0,
            "n_unique_persons_in_samples": 0,
            "sequence_length": {"min": 0, "max": 0, "mean": 0.0, "median": 0.0, "total_steps": 0},
            "cgm_observed_steps": 0,
            "cgm_target_steps": 0,
            "wam_observed_steps": {k: 0 for k in RAW_WAM_CHANNELS},
        }

    if active_feature_indices is None:
        k0 = int(_to_np(samples[0]["irg_ts_mask"]).shape[1])
        active_feature_indices = list(range(k0))
    active_feature_indices = [int(x) for x in active_feature_indices]
    pos_of_raw = {raw_idx: pos for pos, raw_idx in enumerate(active_feature_indices)}
    cgm_pos = pos_of_raw.get(0, None)

    seq_lens = []
    cgm_observed = 0.0
    cgm_target = 0.0
    wam_observed = {k: 0.0 for k in RAW_WAM_CHANNELS}
    person_ids = set()

    for s in samples:
        ts = _to_np(s["irg_ts"])
        mask = (_to_np(s["irg_ts_mask"]) > 0.5).astype(np.float32)
        cond = (_to_np(s.get("cond_mask", np.zeros_like(mask))) > 0.5).astype(np.float32)

        if ts.ndim != 2 or mask.ndim != 2:
            continue

        L = int(ts.shape[0])
        seq_lens.append(L)

        if cgm_pos is not None and cgm_pos < mask.shape[1]:
            cgm_observed += float(mask[:, cgm_pos].sum())
            cgm_target += float(np.clip(mask[:, cgm_pos] - cond[:, cgm_pos], 0.0, 1.0).sum())

        for name, raw_idx in RAW_WAM_CHANNELS.items():
            pos = pos_of_raw.get(raw_idx, None)
            if pos is not None and pos < mask.shape[1]:
                wam_observed[name] += float(mask[:, pos].sum())

        pid = s.get("name", None)
        if pid is not None:
            person_ids.add(str(pid))

    if seq_lens:
        seq_arr = np.asarray(seq_lens, dtype=np.float64)
        seq_stats = {
            "min": int(seq_arr.min()),
            "max": int(seq_arr.max()),
            "mean": float(seq_arr.mean()),
            "median": float(np.median(seq_arr)),
            "total_steps": int(seq_arr.sum()),
        }
    else:
        seq_stats = {"min": 0, "max": 0, "mean": 0.0, "median": 0.0, "total_steps": 0}

    return {
        "split": split_name,
        "n_samples": int(n),
        "n_unique_persons_in_samples": int(len(person_ids)),
        "sequence_length": seq_stats,
        "cgm_observed_steps": int(round(cgm_observed)),
        "cgm_target_steps": int(round(cgm_target)),
        "wam_observed_steps": {k: int(round(v)) for k, v in wam_observed.items()},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default=None, help="single sample file (.pt/.pkl/.npy), list[dict]")
    parser.add_argument("--train_data", type=str, default=None, help="train split sample file")
    parser.add_argument("--val_data", type=str, default=None, help="val split sample file")
    parser.add_argument("--test_data", type=str, default=None, help="test split sample file")

    # training
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=None)

    # device / loader
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--num_workers", type=int, default=None)
    parser.add_argument("--tiny", type=int, default=None)
    parser.add_argument("--prefetch_factor", type=int, default=2)

    # evaluation
    parser.add_argument("--val_every", type=int, default=10, help="evaluate every N epochs (default: 10)")
    parser.add_argument("--val_n_samples", type=int, default=1, help="num diffusion samples for val RMSE")
    parser.add_argument("--test_n_samples", type=int, default=1, help="num diffusion samples for final test RMSE")
    parser.add_argument(
        "--feature_prune_mode",
        type=str,
        default="observed",
        choices=["none", "observed"],
        help="observed: keep only channels with >= min_channel_obs in training split.",
    )
    parser.add_argument("--min_channel_obs", type=int, default=1)
    parser.add_argument(
        "--normalize_features",
        type=str,
        default="zscore",
        choices=["none", "zscore"],
        help="Per-channel normalization using train observed values.",
    )
    parser.add_argument("--zscore_eps", type=float, default=1e-6)

    # MoE ablation
    parser.add_argument("--num_experts", type=int, default=None, help="concat->experts MoE expert count")
    parser.add_argument("--num_moe_layers", type=int, default=None, help="number of stacked MoE fusion layers")
    parser.add_argument(
        "--lb_loss_weight",
        type=float,
        default=0.0,
        help="weight of Switch-style load-balancing auxiliary loss",
    )
    parser.add_argument(
        "--ts_summary_dim",
        type=int,
        default=None,
        help="if >0, append time-series summary vector to MoE routing input",
    )
    parser.add_argument(
        "--scalar_dim",
        type=int,
        default=None,
        help="dimension of scalar modality vector (mapped to data.text_dim)",
    )
    parser.add_argument(
        "--oct_dim",
        type=int,
        default=None,
        help="dimension of OCT modality vector (mapped to data.cxr_dim)",
    )
    parser.add_argument("--ecg_dim", type=int, default=None, help="dimension of ECG modality vector")
    parser.add_argument(
        "--trainable_ecg_encoder",
        action="store_true",
        help="Use trainable ECG encoder/adaptor on top of precomputed ECG vectors.",
    )
    parser.add_argument(
        "--ecg_encoder_hidden",
        type=int,
        default=256,
        help="Hidden dim of trainable ECG encoder MLP.",
    )
    parser.add_argument(
        "--ecg_encoder_dropout",
        type=float,
        default=0.1,
        help="Dropout in trainable ECG encoder MLP.",
    )
    parser.add_argument(
        "--drop_wam_channels",
        type=str,
        default="",
        help=(
            "Comma-separated WAM channels to drop from time-series input. "
            "Supported names: heart_rate,oxygen_saturation,stress,respiratory_rate,activity_calorie "
            "or raw indices 1..5."
        ),
    )

    # outputs
    parser.add_argument("--metrics_root", type=str, default="metrics", help="root folder to store CSV/plots")
    parser.add_argument("--folder_name", type=str, default=None, help="subfolder name for this run")
    parser.add_argument("--ckpt_path", type=str, default=None, help="where to save best ckpt (.pt)")

    # cache
    parser.add_argument("--cache_dir", type=str, default=None, help="cache directory for parsed samples")
    parser.add_argument("--no_cache", action="store_true", help="disable cache even if cache_dir is set")

    args = parser.parse_args()

    use_explicit_splits = all(
        x is not None for x in [args.train_data, args.val_data, args.test_data]
    )
    if (not use_explicit_splits) and (args.data is None):
        raise ValueError("Either --data or all of --train_data/--val_data/--test_data must be provided.")

    config = get_config()

    # override config from CLI
    if args.epochs is not None:
        config["train"]["max_epochs"] = args.epochs
    if args.batch_size is not None:
        config["train"]["batch_size"] = args.batch_size
    if args.lr is not None:
        config["train"]["lr"] = args.lr

    if args.num_workers is not None:
        config["train"]["num_workers"] = args.num_workers
    else:
        if int(config["train"].get("num_workers", 0)) == 0:
            config["train"]["num_workers"] = 4

    if args.num_experts is not None:
        config.setdefault("multimodal", {})
        config["multimodal"]["num_experts"] = int(args.num_experts)
    if args.num_moe_layers is not None:
        config.setdefault("multimodal", {})
        config["multimodal"]["num_moe_layers"] = int(args.num_moe_layers)
    if args.ts_summary_dim is not None:
        config.setdefault("multimodal", {})
        config["multimodal"]["ts_summary_dim"] = int(args.ts_summary_dim)
    if args.scalar_dim is not None:
        config.setdefault("data", {})
        config["data"]["text_dim"] = int(args.scalar_dim)
    if args.oct_dim is not None:
        config.setdefault("data", {})
        config["data"]["cxr_dim"] = int(args.oct_dim)
    if args.ecg_dim is not None:
        config.setdefault("data", {})
        config["data"]["ecg_dim"] = int(args.ecg_dim)
    config.setdefault("multimodal", {})
    config["multimodal"]["trainable_ecg_encoder"] = bool(args.trainable_ecg_encoder)
    config["multimodal"]["ecg_encoder_hidden"] = int(args.ecg_encoder_hidden)
    config["multimodal"]["ecg_encoder_dropout"] = float(args.ecg_encoder_dropout)

    num_experts = int(config["multimodal"].get("num_experts", 3))
    num_moe_layers = int(config["multimodal"].get("num_moe_layers", 1))
    ts_summary_dim = int(config["multimodal"].get("ts_summary_dim", 0))
    lb_loss_weight = float(args.lb_loss_weight)

    # device
    if torch.cuda.is_available():
        torch.cuda.set_device(args.gpu)
        device = torch.device(f"cuda:{args.gpu}")
    else:
        device = torch.device("cpu")
    print(f"device: {device}")

    set_seed(config["train"]["seed"])

    # output dir named by expert count
    if args.folder_name is None:
        exp_dir = ensure_dir(
            os.path.join(args.metrics_root, f"moeL{num_moe_layers}_experts_{num_experts}")
        )
    else:
        exp_dir = ensure_dir(os.path.join(args.metrics_root, args.folder_name))
    plots_dir = ensure_dir(os.path.join(exp_dir, "plots"))
    csv_path = os.path.join(exp_dir, "metrics.csv")
    rmse_png = os.path.join(plots_dir, "val_rmse.png")

    # ckpt path
    if args.ckpt_path is None:
        ensure_dir(os.path.join(exp_dir, "ckpt"))
        args.ckpt_path = os.path.join(exp_dir, "ckpt", "best.pt")
    ensure_dir(os.path.dirname(args.ckpt_path) or ".")
    print("Checkpoint will be saved to:", args.ckpt_path)
    print("Metrics will be saved to:", csv_path)
    print("Plots will be saved to:", plots_dir)

    if use_explicit_splits:
        train_samples = load_samples_cached(
            args.train_data,
            cache_dir=args.cache_dir,
            use_cache=(not args.no_cache),
            verbose=True,
        )
        val_samples = load_samples_cached(
            args.val_data,
            cache_dir=args.cache_dir,
            use_cache=(not args.no_cache),
            verbose=True,
        )
        test_samples = load_samples_cached(
            args.test_data,
            cache_dir=args.cache_dir,
            use_cache=(not args.no_cache),
            verbose=True,
        )
        if args.tiny is not None:
            train_samples = train_samples[: args.tiny]
            val_samples = val_samples[: max(1, args.tiny // 5)]
            test_samples = test_samples[: max(1, args.tiny // 5)]
            print(
                f"[tiny] using train={len(train_samples)} val={len(val_samples)} test={len(test_samples)}"
            )
    else:
        # legacy single-file mode with in-file 80/10/10 split
        samples = load_samples_cached(
            args.data,
            cache_dir=args.cache_dir,
            use_cache=(not args.no_cache),
            verbose=True,
        )
        if args.tiny is not None:
            samples = samples[: args.tiny]
            print(f"[tiny] using first {len(samples)} samples")

        n = len(samples)
        assert n >= 10, f"dataset too small: {n}"

        n_train = int(n * 0.8)
        n_val = max(1, int(n * 0.1))
        n_train = max(1, n_train)
        if n_train + n_val >= n:
            n_train = max(1, n - n_val - 1)

        train_samples = samples[:n_train]
        val_samples = samples[n_train:n_train + n_val]
        test_samples = samples[n_train + n_val:]

    assert len(train_samples) > 0, "empty train split"
    assert len(val_samples) > 0, "empty val split"
    assert len(test_samples) > 0, "empty test split"
    print(f"split: train={len(train_samples)} val={len(val_samples)} test={len(test_samples)}")
    print(f"num_experts={num_experts}")
    print(f"num_moe_layers={num_moe_layers}")
    print(f"lb_loss_weight={lb_loss_weight}")
    print(f"ts_summary_dim={ts_summary_dim}")
    print(
        "modality_dims(scalar/oct/ecg)="
        f"{config['data']['text_dim']}/{config['data']['cxr_dim']}/{config['data']['ecg_dim']}"
    )
    print(f"trainable_ecg_encoder={bool(config['multimodal'].get('trainable_ecg_encoder', False))}")

    raw_obs = _obs_count_per_channel(train_samples)
    raw_dim = int(raw_obs.shape[0])
    drop_wam_raw_idx, drop_wam_names = _parse_drop_wam_channels(args.drop_wam_channels)
    if len(drop_wam_names) > 0:
        print(f"[preprocess] drop_wam_channels={drop_wam_names} raw_idx={sorted(drop_wam_raw_idx)}")

    if args.feature_prune_mode == "observed":
        active_idx = np.where(raw_obs >= float(args.min_channel_obs))[0].astype(np.int64)
        if active_idx.size <= 0:
            raise ValueError("No active channels left after feature pruning.")
    else:
        active_idx = np.arange(raw_dim, dtype=np.int64)

    if len(drop_wam_raw_idx) > 0:
        active_idx = np.asarray([i for i in active_idx.tolist() if int(i) not in drop_wam_raw_idx], dtype=np.int64)
        if active_idx.size <= 0:
            raise ValueError("No channels left after dropping specified WAM channels.")
        if 0 not in active_idx.tolist():
            raise ValueError("CGM channel (raw index 0) must remain active.")

    if active_idx.size < raw_dim:
        train_samples = _slice_feature_channels(train_samples, active_idx)
        val_samples = _slice_feature_channels(val_samples, active_idx)
        test_samples = _slice_feature_channels(test_samples, active_idx)
        print(
            f"[preprocess] active channels: kept {active_idx.size}/{raw_dim}, indices={active_idx.tolist()}"
        )
    else:
        print(f"[preprocess] active channels: kept all {raw_dim}, indices={active_idx.tolist()}")

    cgm_channel_idx = int(np.where(active_idx == 0)[0][0]) if np.any(active_idx == 0) else None
    cgm_scale = 1.0
    scaler_info = None
    if args.normalize_features == "zscore":
        mean, std, cnt = _fit_zscore_from_train_observed(train_samples, eps=args.zscore_eps)
        train_samples = _apply_zscore(train_samples, mean, std)
        val_samples = _apply_zscore(val_samples, mean, std)
        test_samples = _apply_zscore(test_samples, mean, std)
        if cgm_channel_idx is not None:
            cgm_scale = float(std[cgm_channel_idx])
        scaler_info = {
            "mode": "zscore",
            "mean": mean.tolist(),
            "std": std.tolist(),
            "count": cnt.tolist(),
            "cgm_channel_idx": cgm_channel_idx,
            "cgm_scale": float(cgm_scale),
        }
        print(f"[preprocess] zscore applied. cgm_scale={cgm_scale:.6f}")
    else:
        scaler_info = {
            "mode": "none",
            "cgm_channel_idx": cgm_channel_idx,
            "cgm_scale": float(cgm_scale),
        }

    target_dim = int(_to_np(train_samples[0]["irg_ts"]).shape[1])
    print(f"[preprocess] target_dim={target_dim}")

    split_stats = {
        "mode": "explicit_splits" if use_explicit_splits else "single_file_80_10_10",
        "feature_preprocess": {
            "raw_feature_dim": int(raw_dim),
            "active_feature_dim": int(target_dim),
            "active_feature_indices": active_idx.tolist(),
            "feature_prune_mode": args.feature_prune_mode,
            "normalize_features": args.normalize_features,
            "drop_wam_channels": drop_wam_names,
        },
        "train": summarize_samples(train_samples, split_name="train", active_feature_indices=active_idx.tolist()),
        "val": summarize_samples(val_samples, split_name="val", active_feature_indices=active_idx.tolist()),
        "test": summarize_samples(test_samples, split_name="test", active_feature_indices=active_idx.tolist()),
    }
    split_stats_path = os.path.join(exp_dir, "split_statistics.json")
    with open(split_stats_path, "w") as f:
        json.dump(split_stats, f, indent=2)
    print("Split statistics saved to:", split_stats_path)

    ds_train = MultiModalImputationDataset(
        train_samples,
        text_dim=config["data"]["text_dim"],
        ecg_dim=config["data"]["ecg_dim"],
        cxr_dim=config["data"]["cxr_dim"],
        eval_mask_ratio=config["data"]["eval_mask_ratio"],
        seed=config["train"]["seed"],
        mode="train",
        feature_dim=target_dim,
    )
    ds_val = MultiModalImputationDataset(
        val_samples,
        text_dim=config["data"]["text_dim"],
        ecg_dim=config["data"]["ecg_dim"],
        cxr_dim=config["data"]["cxr_dim"],
        eval_mask_ratio=config["data"]["eval_mask_ratio"],
        seed=config["train"]["seed"] + 1,
        mode="val",
        feature_dim=target_dim,
    )
    ds_test = MultiModalImputationDataset(
        test_samples,
        text_dim=config["data"]["text_dim"],
        ecg_dim=config["data"]["ecg_dim"],
        cxr_dim=config["data"]["cxr_dim"],
        eval_mask_ratio=config["data"]["eval_mask_ratio"],
        seed=config["train"]["seed"] + 2,
        mode="test",
        feature_dim=target_dim,
    )

    use_cuda = (device.type == "cuda")
    num_workers = int(config["train"]["num_workers"])

    dl_train = DataLoader(
        ds_train,
        batch_size=config["train"]["batch_size"],
        shuffle=True,
        num_workers=num_workers,
        collate_fn=collate_mm,
        drop_last=True,
        pin_memory=use_cuda,
        persistent_workers=(num_workers > 0),
        prefetch_factor=(args.prefetch_factor if num_workers > 0 else None),
    )
    dl_val = DataLoader(
        ds_val,
        batch_size=config["train"]["batch_size"],
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_mm,
        drop_last=False,
        pin_memory=use_cuda,
        persistent_workers=(num_workers > 0),
        prefetch_factor=(args.prefetch_factor if num_workers > 0 else None),
    )
    dl_test = DataLoader(
        ds_test,
        batch_size=config["train"]["batch_size"],
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_mm,
        drop_last=False,
        pin_memory=use_cuda,
        persistent_workers=(num_workers > 0),
        prefetch_factor=(args.prefetch_factor if num_workers > 0 else None),
    )

    model = CSDI_MultiModal_MoE(config=config, device=device, target_dim=target_dim).to(device)

    optim = torch.optim.AdamW(
        model.parameters(),
        lr=config["train"]["lr"],
        weight_decay=config["train"]["weight_decay"],
    )

    # prepare CSV
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "epoch",
                "train_recon_loss",
                "train_lb_loss",
                "train_total_loss",
                "val_rmse_raw",
                "num_experts",
                "num_moe_layers",
                "lb_loss_weight",
            ]
        )

    best_val = float("inf")
    val_rmse_epoch = []
    eval_epochs = []

    for epoch in range(1, config["train"]["max_epochs"] + 1):
        model.train()
        epoch_recon_losses = []
        epoch_lb_losses = []
        epoch_total_losses = []

        pbar = tqdm(dl_train, desc=f"[train] epoch {epoch}/{config['train']['max_epochs']}", leave=True)
        for batch in pbar:
            optim.zero_grad(set_to_none=True)

            recon_loss, moe_w = model(batch, is_train=1)
            lb_loss = switch_load_balance_loss(moe_w)
            total_loss = recon_loss + lb_loss_weight * lb_loss
            total_loss.backward()

            if config["train"]["grad_clip"] is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), config["train"]["grad_clip"])

            optim.step()

            recon_item = float(recon_loss.item())
            lb_item = float(lb_loss.item())
            total_item = float(total_loss.item())
            epoch_recon_losses.append(recon_item)
            epoch_lb_losses.append(lb_item)
            epoch_total_losses.append(total_item)
            pbar.set_postfix(total=f"{total_item:.4f}", recon=f"{recon_item:.4f}", lb=f"{lb_item:.4f}")

        avg_epoch_recon = float(np.mean(epoch_recon_losses)) if len(epoch_recon_losses) > 0 else float("nan")
        avg_epoch_lb = float(np.mean(epoch_lb_losses)) if len(epoch_lb_losses) > 0 else float("nan")
        avg_epoch_total = float(np.mean(epoch_total_losses)) if len(epoch_total_losses) > 0 else float("nan")

        do_val = ((epoch % args.val_every) == 0) or (epoch == 1)
        if do_val:
            val_rmse = eval_one_epoch_rmse(
                model,
                dl_val,
                device,
                n_samples=args.val_n_samples,
                desc="val",
                cgm_scale=cgm_scale,
            )
            val_rmse_epoch.append(float(val_rmse))
            eval_epochs.append(int(epoch))

            print(
                f"[epoch {epoch}] train_recon={avg_epoch_recon:.6f} "
                f"train_lb={avg_epoch_lb:.6f} train_total={avg_epoch_total:.6f} "
                f"val_RMSE_raw={val_rmse:.6f} (val_n_samples={args.val_n_samples})"
            )

            # append CSV row
            with open(csv_path, "a", newline="") as f:
                w = csv.writer(f)
                w.writerow(
                    [
                        epoch,
                        avg_epoch_recon,
                        avg_epoch_lb,
                        avg_epoch_total,
                        val_rmse,
                        num_experts,
                        num_moe_layers,
                        lb_loss_weight,
                    ]
                )

            # save plot every val
            save_rmse_plot(rmse_png, eval_epochs, val_rmse_epoch)

            if val_rmse < best_val:
                best_val = val_rmse
                ckpt = {
                    "model": model.state_dict(),
                    "config": config,
                    "epoch": epoch,
                    "val_rmse": val_rmse,
                    "num_experts": num_experts,
                    "num_moe_layers": num_moe_layers,
                }
                torch.save(ckpt, args.ckpt_path)
                print(f"  saved best -> {args.ckpt_path}")
        else:
            print(
                f"[epoch {epoch}] train_recon={avg_epoch_recon:.6f} "
                f"train_lb={avg_epoch_lb:.6f} train_total={avg_epoch_total:.6f} "
                f"(skip val, val_every={args.val_every})"
            )

    print("training done. best_val_RMSE=", best_val)
    print("metrics dir:", exp_dir)

    if os.path.exists(args.ckpt_path):
        ckpt = torch.load(args.ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model"], strict=True)
        print("Loaded best checkpoint for final test:", args.ckpt_path)
    else:
        print("Warning: checkpoint not found, using current model for test.")

    test_rmse = eval_one_epoch_rmse(
        model,
        dl_test,
        device,
        n_samples=args.test_n_samples,
        desc="test",
        cgm_scale=cgm_scale,
    )
    final_metrics = {
        "best_val_rmse": float(best_val),
        "test_rmse": float(test_rmse),
        "num_experts": int(num_experts),
        "num_moe_layers": int(num_moe_layers),
        "lb_loss_weight": float(lb_loss_weight),
        "ts_summary_dim": int(ts_summary_dim),
        "trainable_ecg_encoder": bool(config["multimodal"].get("trainable_ecg_encoder", False)),
        "ecg_encoder_hidden": int(config["multimodal"].get("ecg_encoder_hidden", 256)),
        "ecg_encoder_dropout": float(config["multimodal"].get("ecg_encoder_dropout", 0.1)),
        "modality_dims": {
            "scalar_dim": int(config["data"]["text_dim"]),
            "oct_dim": int(config["data"]["cxr_dim"]),
            "ecg_dim": int(config["data"]["ecg_dim"]),
        },
        "ckpt_path": args.ckpt_path,
        "feature_preprocess": split_stats["feature_preprocess"],
        "scaler": scaler_info,
    }
    final_path = os.path.join(exp_dir, "final_metrics.json")
    with open(final_path, "w") as f:
        json.dump(final_metrics, f, indent=2)
    print("Final test RMSE:", test_rmse)
    print("Final metrics saved to:", final_path)


if __name__ == "__main__":
    main()
