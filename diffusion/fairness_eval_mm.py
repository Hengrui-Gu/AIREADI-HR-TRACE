import argparse
import json
import math
import os
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from csdi_mm_moe import CSDI_MultiModal_MoE
from dataset_mm import MultiModalImputationDataset, collate_mm, load_samples_cached


def _to_np(x):
    if torch.is_tensor(x):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _slice_feature_channels(samples: List[dict], active_idx: List[int]) -> List[dict]:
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


def _apply_zscore(samples: List[dict], mean: np.ndarray, std: np.ndarray) -> List[dict]:
    mean = np.asarray(mean, dtype=np.float32).reshape(1, -1)
    std = np.asarray(std, dtype=np.float32).reshape(1, -1)
    std = np.where(std > 1e-8, std, 1.0)
    out = []
    for s in samples:
        t = dict(s)
        v = _to_np(s["irg_ts"]).astype(np.float32)
        m = (_to_np(s["irg_ts_mask"]) > 0.5).astype(np.float32)
        t["irg_ts"] = (((v - mean) / std) * m).astype(np.float32)
        t["irg_ts_mask"] = m
        out.append(t)
    return out


def _normalize_sex(v) -> str:
    if v is None:
        return "unknown"
    s = str(v).strip().lower()
    if s in {"f", "female", "woman", "0", "2"}:
        return "female"
    if s in {"m", "male", "man", "1"}:
        return "male"
    return "unknown"


def load_sex_map(sex_csv: str) -> Dict[str, str]:
    df = pd.read_csv(sex_csv)
    cols = {c.lower(): c for c in df.columns}

    pid_col = None
    for c in ["person_id", "exam_id", "name"]:
        if c in cols:
            pid_col = cols[c]
            break
    if pid_col is None:
        raise ValueError(f"No person identifier column found in {sex_csv}")

    sex_col = None
    for c in ["sex", "pred_sex_label", "gender", "gender_source_value", "pred_sex_code"]:
        if c in cols:
            sex_col = cols[c]
            break
    if sex_col is None:
        raise ValueError(f"No sex/gender column found in {sex_csv}")

    out: Dict[str, str] = {}
    for _, r in df.iterrows():
        pid = str(r[pid_col]).strip()
        if not pid or pid.lower() == "nan":
            continue
        out[pid] = _normalize_sex(r[sex_col])
    return out


def _safe_group_metrics(stats: dict) -> dict:
    cnt = float(stats["count"])
    if cnt <= 0:
        return {"rmse": float("nan"), "mae": float("nan"), "me": float("nan"), "count": 0.0, "n_samples": int(stats["n_samples"]) }
    rmse = math.sqrt(float(stats["sq"]) / cnt)
    mae = float(stats["abs"]) / cnt
    me = float(stats["err"]) / cnt
    return {
        "rmse": float(rmse),
        "mae": float(mae),
        "me": float(me),
        "count": float(cnt),
        "n_samples": int(stats["n_samples"]),
    }


def _pvalue_from_shuffle(obs_abs_gap: np.ndarray, null_abs_gaps: np.ndarray) -> np.ndarray:
    # one-sided p-value: null >= observed
    ge = (null_abs_gaps >= obs_abs_gap[None, :]).sum(axis=0)
    return (ge + 1.0) / (null_abs_gaps.shape[0] + 1.0)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser("Fairness eval for multimodal MoE diffusion (sex groups)")
    p.add_argument("--test_data", type=str, required=True)
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--final_metrics_json", type=str, required=True)
    p.add_argument("--sex_csv", type=str, default="/home/data/hr-aireadi/person_level_wam_scalar_features.csv")
    p.add_argument("--out_dir", type=str, required=True)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--n_samples", type=int, default=1, help="diffusion samples per input during eval")
    p.add_argument("--n_shuffles", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--cache_dir", type=str, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # load metadata for preprocessing (same as training)
    with open(args.final_metrics_json, "r") as f:
        final_metrics = json.load(f)
    feat_cfg = final_metrics.get("feature_preprocess", {})
    scaler = final_metrics.get("scaler", {})

    active_idx = feat_cfg.get("active_feature_indices", None)
    mean = scaler.get("mean", None)
    std = scaler.get("std", None)
    cgm_scale = float(scaler.get("cgm_scale", 1.0))

    # load samples
    samples = load_samples_cached(args.test_data, cache_dir=args.cache_dir, use_cache=True, verbose=True)
    if active_idx is not None and len(active_idx) > 0:
        samples = _slice_feature_channels(samples, active_idx)
    if mean is not None and std is not None:
        samples = _apply_zscore(samples, mean=np.asarray(mean), std=np.asarray(std))

    # map dataloader "name" field to person_id
    name_to_pid: Dict[str, str] = {}
    for s in samples:
        nm = str(int(s.get("name", 0)))
        pid = str(s.get("person_id", nm)).strip()
        name_to_pid[nm] = pid

    sex_map = load_sex_map(args.sex_csv)

    target_dim = int(_to_np(samples[0]["irg_ts"]).shape[1])

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    ckpt = torch.load(args.ckpt, map_location=device)
    config = ckpt["config"]
    scalar_dim = int(config.get("data", {}).get("text_dim", 768))
    ecg_dim = int(config.get("data", {}).get("ecg_dim", 256))
    oct_dim = int(config.get("data", {}).get("cxr_dim", 1024))

    ds = MultiModalImputationDataset(
        samples,
        text_dim=scalar_dim,
        ecg_dim=ecg_dim,
        cxr_dim=oct_dim,
        eval_mask_ratio=0.0,
        seed=args.seed,
        mode="test",
        feature_dim=target_dim,
    )
    dl = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_mm,
        drop_last=False,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=(args.num_workers > 0),
    )

    model = CSDI_MultiModal_MoE(config=config, device=device, target_dim=target_dim).to(device)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()

    num_experts = int(config.get("multimodal", {}).get("num_experts", ckpt.get("num_experts", 0)))
    print("num_experts:", num_experts)

    # accumulators
    by_group = {
        "female": {"sq": 0.0, "abs": 0.0, "err": 0.0, "count": 0.0, "n_samples": 0},
        "male": {"sq": 0.0, "abs": 0.0, "err": 0.0, "count": 0.0, "n_samples": 0},
    }

    sample_rows = []

    top1_rows = []
    w_rows = []
    group_rows = []
    pid_rows = []

    with torch.no_grad():
        for batch in dl:
            samples_pred, observed_data, target_mask, observed_mask, tp, moe_w = model.evaluate(
                batch, n_samples=args.n_samples
            )
            pred = samples_pred.median(dim=1).values  # (B,K,L)

            # back to raw scale only for CGM channel
            err = (pred[:, 0, :] - observed_data[:, 0, :]) * cgm_scale
            m = target_mask[:, 0, :]

            names = batch["name"].detach().cpu().numpy().astype(np.int64)
            moe_w_np = moe_w.detach().cpu().numpy()  # (B,E)
            top1 = np.argmax(moe_w_np, axis=1)

            for i in range(err.shape[0]):
                cnt = float(m[i].sum().item())
                if cnt <= 0:
                    continue
                sq = float(((err[i] ** 2) * m[i]).sum().item())
                ab = float((err[i].abs() * m[i]).sum().item())
                se = float((err[i] * m[i]).sum().item())

                nm = str(int(names[i]))
                pid = name_to_pid.get(nm, nm)
                sex = sex_map.get(pid, "unknown")

                rmse_i = math.sqrt(sq / cnt)
                mae_i = ab / cnt
                me_i = se / cnt

                sample_rows.append(
                    {
                        "person_id": pid,
                        "sex": sex,
                        "target_steps": int(cnt),
                        "rmse": rmse_i,
                        "mae": mae_i,
                        "me": me_i,
                        "top1_expert": int(top1[i]),
                    }
                )

                if sex in by_group:
                    by_group[sex]["sq"] += sq
                    by_group[sex]["abs"] += ab
                    by_group[sex]["err"] += se
                    by_group[sex]["count"] += cnt
                    by_group[sex]["n_samples"] += 1

                    top1_rows.append(int(top1[i]))
                    w_rows.append(moe_w_np[i].astype(np.float64))
                    group_rows.append(1 if sex == "female" else 0)
                    pid_rows.append(pid)

    # outcome-level fairness
    female_metrics = _safe_group_metrics(by_group["female"])
    male_metrics = _safe_group_metrics(by_group["male"])

    outcome = {
        "female": female_metrics,
        "male": male_metrics,
        "gaps_abs": {
            "rmse_gap": abs(female_metrics["rmse"] - male_metrics["rmse"]),
            "mae_gap": abs(female_metrics["mae"] - male_metrics["mae"]),
            "me_gap": abs(female_metrics["me"] - male_metrics["me"]),
        },
        "gaps_signed_female_minus_male": {
            "rmse_gap": female_metrics["rmse"] - male_metrics["rmse"],
            "mae_gap": female_metrics["mae"] - male_metrics["mae"],
            "me_gap": female_metrics["me"] - male_metrics["me"],
        },
    }

    # process-level fairness
    if len(group_rows) == 0:
        raise RuntimeError("No samples with known sex found in test set for fairness analysis.")

    group_arr = np.asarray(group_rows, dtype=np.int64)  # 1=female, 0=male
    top1_arr = np.asarray(top1_rows, dtype=np.int64)
    w_mat = np.stack(w_rows, axis=0)  # (N,E)

    E = int(w_mat.shape[1])
    onehot = np.zeros((len(top1_arr), E), dtype=np.float64)
    onehot[np.arange(len(top1_arr)), top1_arr] = 1.0

    f_idx = group_arr == 1
    m_idx = group_arr == 0

    p_top1_f = onehot[f_idx].mean(axis=0)
    p_top1_m = onehot[m_idx].mean(axis=0)
    p_soft_f = w_mat[f_idx].mean(axis=0)
    p_soft_m = w_mat[m_idx].mean(axis=0)

    gap_top1 = p_top1_f - p_top1_m
    gap_soft = p_soft_f - p_soft_m
    abs_gap_top1 = np.abs(gap_top1)
    abs_gap_soft = np.abs(gap_soft)

    rng = np.random.default_rng(args.seed)
    null_top1 = np.zeros((args.n_shuffles, E), dtype=np.float64)
    null_soft = np.zeros((args.n_shuffles, E), dtype=np.float64)

    for s in range(args.n_shuffles):
        perm = rng.permutation(group_arr)
        ff = perm == 1
        mm = perm == 0
        null_top1[s] = np.abs(onehot[ff].mean(axis=0) - onehot[mm].mean(axis=0))
        null_soft[s] = np.abs(w_mat[ff].mean(axis=0) - w_mat[mm].mean(axis=0))

    null_top1_mean = null_top1.mean(axis=0)
    null_top1_std = null_top1.std(axis=0) + 1e-8
    null_soft_mean = null_soft.mean(axis=0)
    null_soft_std = null_soft.std(axis=0) + 1e-8

    bsi_top1 = (abs_gap_top1 - null_top1_mean) / null_top1_std
    bsi_soft = (abs_gap_soft - null_soft_mean) / null_soft_std

    pval_top1 = _pvalue_from_shuffle(abs_gap_top1, null_top1)
    pval_soft = _pvalue_from_shuffle(abs_gap_soft, null_soft)

    bias_score = 0.5 * abs_gap_top1 + 0.5 * abs_gap_soft

    process_df = pd.DataFrame(
        {
            "expert": np.arange(E, dtype=np.int64),
            "top1_female": p_top1_f,
            "top1_male": p_top1_m,
            "gap_top1": gap_top1,
            "abs_gap_top1": abs_gap_top1,
            "null_abs_gap_top1_mean": null_top1_mean,
            "null_abs_gap_top1_std": null_top1_std,
            "bsi_top1": bsi_top1,
            "pval_top1": pval_top1,
            "soft_female": p_soft_f,
            "soft_male": p_soft_m,
            "gap_soft": gap_soft,
            "abs_gap_soft": abs_gap_soft,
            "null_abs_gap_soft_mean": null_soft_mean,
            "null_abs_gap_soft_std": null_soft_std,
            "bsi_soft": bsi_soft,
            "pval_soft": pval_soft,
            "bias_score": bias_score,
        }
    )

    process_summary = {
        "n_known_sex_samples": int(len(group_arr)),
        "n_female_samples": int(f_idx.sum()),
        "n_male_samples": int(m_idx.sum()),
        "mean_abs_gap_top1": float(abs_gap_top1.mean()),
        "mean_abs_gap_soft": float(abs_gap_soft.mean()),
        "max_abs_gap_top1": float(abs_gap_top1.max()),
        "max_abs_gap_soft": float(abs_gap_soft.max()),
        "max_bsi_top1": float(bsi_top1.max()),
        "max_bsi_soft": float(bsi_soft.max()),
        "mean_bias_score": float(bias_score.mean()),
        "max_bias_score": float(bias_score.max()),
    }

    # save tables
    outcome_path = os.path.join(args.out_dir, "outcome_fairness_sex.json")
    process_path = os.path.join(args.out_dir, "process_fairness_by_expert.csv")
    summary_path = os.path.join(args.out_dir, "process_fairness_summary.json")
    sample_path = os.path.join(args.out_dir, "sample_level_fairness_eval.csv")

    with open(outcome_path, "w") as f:
        json.dump(outcome, f, indent=2)
    process_df.to_csv(process_path, index=False)
    with open(summary_path, "w") as f:
        json.dump(process_summary, f, indent=2)
    pd.DataFrame(sample_rows).to_csv(sample_path, index=False)

    # expert heatmap for bias-specialization
    heat_rows = [
        "abs_gap_top1",
        "abs_gap_soft",
        "bsi_top1",
        "bsi_soft",
        "bias_score",
        "top1_female",
        "top1_male",
        "soft_female",
        "soft_male",
    ]
    heat_mat = np.vstack(
        [
            abs_gap_top1,
            abs_gap_soft,
            bsi_top1,
            bsi_soft,
            bias_score,
            p_top1_f,
            p_top1_m,
            p_soft_f,
            p_soft_m,
        ]
    )

    fig, ax = plt.subplots(figsize=(1.25 * E + 3.5, 0.7 * len(heat_rows) + 2.0))
    im = ax.imshow(heat_mat, aspect="auto", cmap="coolwarm")
    ax.set_xticks(np.arange(E))
    ax.set_xticklabels([f"E{e}" for e in range(E)])
    ax.set_yticks(np.arange(len(heat_rows)))
    ax.set_yticklabels(heat_rows)
    ax.set_xlabel("Expert")
    ax.set_title("Sex-Conditioned Expert Bias-Specialization Heatmap")

    for r in range(heat_mat.shape[0]):
        for c in range(heat_mat.shape[1]):
            ax.text(c, r, f"{heat_mat[r, c]:.3f}", ha="center", va="center", fontsize=8, color="black")

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Metric value")
    fig.tight_layout()

    heat_png = os.path.join(args.out_dir, "expert_bias_specialization_heatmap.png")
    heat_pdf = os.path.join(args.out_dir, "expert_bias_specialization_heatmap.pdf")
    fig.savefig(heat_png, dpi=220)
    fig.savefig(heat_pdf)
    plt.close(fig)

    # Also save matrix for downstream plotting
    heat_csv = os.path.join(args.out_dir, "expert_bias_specialization_heatmap_values.csv")
    pd.DataFrame(heat_mat, index=heat_rows, columns=[f"E{e}" for e in range(E)]).to_csv(heat_csv)

    print("Saved:")
    print(" -", outcome_path)
    print(" -", process_path)
    print(" -", summary_path)
    print(" -", sample_path)
    print(" -", heat_png)
    print(" -", heat_pdf)
    print(" -", heat_csv)


if __name__ == "__main__":
    main()
