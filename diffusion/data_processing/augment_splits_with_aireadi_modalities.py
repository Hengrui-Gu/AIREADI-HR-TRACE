from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser("Augment CGM reconstruction splits with AI-READI non-temporal modalities")
    p.add_argument("--in_dir", type=Path, required=True, help="Directory with train/val/test_samples.pkl")
    p.add_argument("--out_dir", type=Path, required=True, help="Output directory for augmented split files")

    p.add_argument(
        "--ecg_csv",
        type=Path,
        default=Path("/home/data/hr-aireadi/ai-readi_preprocessing/outputs_emb/ecg_attia256_person_mean.csv"),
    )
    p.add_argument(
        "--oct_csv",
        type=Path,
        default=Path("/home/data/hr-aireadi/ai-readi_preprocessing/outputs_img/macular_oct_clip_embeddings.csv"),
    )
    p.add_argument(
        "--scalar_csv",
        type=Path,
        default=Path("/home/data/hr-aireadi/person_id_diabetes_stage_label_intersection.csv"),
        help="Must contain person_id, sex, age",
    )

    p.add_argument(
        "--clinical_data_dir",
        type=Path,
        default=Path(
            "/home/data/aireadi/aireadi-container/b6bfc5be-4ad2-4f80-9970-4f73f0fc4ed2/dataset/clinical_data"
        ),
    )
    p.add_argument("--include_clinical_counts", action="store_true")
    p.add_argument("--include_wam_averages", action="store_true")
    p.add_argument(
        "--wam_scalar_csv",
        type=Path,
        default=Path("/home/data/hr-aireadi/person_level_wam_scalar_features_nonempty.csv"),
    )

    p.add_argument(
        "--allow_missing_modalities",
        action="store_true",
        help="If set, keep samples even when some non-temporal modalities are missing",
    )
    p.add_argument(
        "--scalar_feature_mode",
        type=str,
        default="sex_age_condition",
        choices=["sex_age_condition", "all_counts"],
        help="Select scalar feature subset: first keeps [sex, age, condition_count].",
    )
    return p.parse_args()


def _load_pickle(path: Path):
    with open(path, "rb") as f:
        return pickle.load(f)


def _save_pickle(obj, path: Path):
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def _normalize_pid(x) -> str:
    s = str(x).strip()
    if s.endswith(".0"):
        s = s[:-2]
    return s


def _load_embedding_table(csv_path: Path, prefix: str) -> Tuple[Dict[str, np.ndarray], int]:
    df = pd.read_csv(csv_path)
    if "person_id" not in df.columns:
        raise ValueError(f"{csv_path} missing person_id column")
    df["person_id"] = df["person_id"].apply(_normalize_pid)
    feat_cols = [c for c in df.columns if c.startswith(prefix)]
    if len(feat_cols) == 0:
        # fallback: all numeric except person_id
        feat_cols = [c for c in df.columns if c != "person_id" and pd.api.types.is_numeric_dtype(df[c])]
    if len(feat_cols) == 0:
        raise ValueError(f"No embedding columns found in {csv_path}")

    out: Dict[str, np.ndarray] = {}
    for row in df.itertuples(index=False):
        pid = _normalize_pid(getattr(row, "person_id"))
        v = np.asarray([getattr(row, c) for c in feat_cols], dtype=np.float32)
        if np.any(~np.isfinite(v)):
            continue
        out[pid] = v
    return out, len(feat_cols)


def _sex_to_num(x) -> float:
    s = str(x).strip().lower()
    if s in {"female", "f", "1"}:
        return 1.0
    if s in {"male", "m", "0"}:
        return 0.0
    return np.nan


def _count_by_person(csv_path: Path) -> pd.Series:
    if not csv_path.exists():
        return pd.Series(dtype=np.float64)
    df = pd.read_csv(csv_path, usecols=["person_id"])
    df["person_id"] = df["person_id"].astype(str).str.strip()
    vc = df["person_id"].value_counts().astype(np.float64)
    vc.name = csv_path.stem + "_count"
    return vc


def _load_scalar_table(
    scalar_csv: Path,
    include_clinical_counts: bool,
    clinical_data_dir: Path,
    include_wam_averages: bool,
    wam_scalar_csv: Path,
    scalar_feature_mode: str,
) -> pd.DataFrame:
    sdf = pd.read_csv(scalar_csv)
    if "person_id" not in sdf.columns:
        raise ValueError(f"{scalar_csv} must contain person_id")

    sdf["person_id"] = sdf["person_id"].astype(str).str.strip()

    if "sex" not in sdf.columns or "age" not in sdf.columns:
        raise ValueError(f"{scalar_csv} must contain sex and age columns")

    out = pd.DataFrame({"person_id": sdf["person_id"]})
    out["sex_code"] = sdf["sex"].map(_sex_to_num)
    out["age"] = pd.to_numeric(sdf["age"], errors="coerce")

    if include_wam_averages and wam_scalar_csv.exists():
        wdf = pd.read_csv(wam_scalar_csv)
        wdf["person_id"] = wdf["person_id"].astype(str).str.strip()
        wam_cols = [
            "avg_heart_rate_clean",
            "avg_oxygen_saturation_clean",
            "avg_stress_clean",
            "avg_respiratory_rate_clean",
            "avg_active_calories_clean",
        ]
        keep = [c for c in wam_cols if c in wdf.columns]
        if keep:
            tmp = wdf[["person_id"] + keep].copy()
            out = out.merge(tmp, on="person_id", how="left")

    if include_clinical_counts:
        cond = _count_by_person(clinical_data_dir / "condition_occurrence.csv")
        proc = _count_by_person(clinical_data_dir / "procedure_occurrence.csv")
        visit = _count_by_person(clinical_data_dir / "visit_occurrence.csv")

        cdf = pd.concat([cond, proc, visit], axis=1).fillna(0.0).reset_index().rename(columns={"index": "person_id"})
        cdf = cdf.rename(
            columns={
                "condition_occurrence_count": "condition_count",
                "procedure_occurrence_count": "procedure_count",
                "visit_occurrence_count": "visit_count",
            }
        )
        out = out.merge(cdf, on="person_id", how="left")

    if scalar_feature_mode == "sex_age_condition":
        keep = ["person_id", "sex_code", "age"]
        if "condition_count" in out.columns:
            keep.append("condition_count")
        out = out[keep].copy()
    elif scalar_feature_mode == "all_counts":
        keep = ["person_id", "sex_code", "age"]
        for c in ["condition_count", "procedure_count", "visit_count"]:
            if c in out.columns:
                keep.append(c)
        out = out[keep].copy()
    else:
        raise ValueError(f"Unsupported scalar_feature_mode: {scalar_feature_mode}")

    # keep deterministic feature order
    feature_cols = [c for c in out.columns if c != "person_id"]
    for c in feature_cols:
        out[c] = pd.to_numeric(out[c], errors="coerce")

    return out


def _build_scalar_lookup(
    scalar_df: pd.DataFrame,
    train_pids: List[str],
) -> Tuple[Dict[str, np.ndarray], int, Dict[str, float], Dict[str, float]]:
    df = scalar_df.copy()
    feature_cols = [c for c in df.columns if c != "person_id"]
    train_mask = df["person_id"].isin(set(train_pids))
    train_df = df.loc[train_mask].copy()

    # impute missing with train medians
    med = train_df[feature_cols].median(numeric_only=True)
    for c in feature_cols:
        fillv = float(med[c]) if pd.notna(med[c]) else 0.0
        df[c] = df[c].fillna(fillv)

    # z-score non-binary columns using train split only
    means = {}
    stds = {}
    z_cols = [c for c in feature_cols if c != "sex_code"]
    train_after = df.loc[train_mask]
    for c in z_cols:
        m = float(train_after[c].mean()) if len(train_after) else 0.0
        s = float(train_after[c].std(ddof=0)) if len(train_after) else 1.0
        if (not np.isfinite(s)) or s < 1e-8:
            s = 1.0
        means[c] = m
        stds[c] = s
        df[c] = (df[c] - m) / s

    for c in feature_cols:
        if c == "sex_code":
            means[c] = float(train_after[c].mean()) if len(train_after) else 0.0
            stds[c] = float(train_after[c].std(ddof=0)) if len(train_after) else 1.0

    lookup = {}
    for _, r in df.iterrows():
        pid = _normalize_pid(r["person_id"])
        v = r[feature_cols].to_numpy(dtype=np.float32)
        if np.any(~np.isfinite(v)):
            continue
        lookup[pid] = v

    return lookup, len(feature_cols), means, stds


def _augment_split(
    samples: List[dict],
    scalar_lookup: Dict[str, np.ndarray],
    ecg_lookup: Dict[str, np.ndarray],
    oct_lookup: Dict[str, np.ndarray],
    allow_missing_modalities: bool,
) -> Tuple[List[dict], Dict[str, int]]:
    out = []
    stat = {
        "input_samples": len(samples),
        "kept_samples": 0,
        "dropped_missing_any": 0,
        "scalar_present": 0,
        "ecg_present": 0,
        "oct_present": 0,
        "all3_present": 0,
    }

    for s in samples:
        t = dict(s)
        pid = _normalize_pid(t.get("person_id", t.get("name", "")))

        scalar_vec = scalar_lookup.get(pid, None)
        ecg_vec = ecg_lookup.get(pid, None)
        oct_vec = oct_lookup.get(pid, None)

        has_scalar = scalar_vec is not None
        has_ecg = ecg_vec is not None
        has_oct = oct_vec is not None

        stat["scalar_present"] += int(has_scalar)
        stat["ecg_present"] += int(has_ecg)
        stat["oct_present"] += int(has_oct)
        stat["all3_present"] += int(has_scalar and has_ecg and has_oct)

        if (not allow_missing_modalities) and (not (has_scalar and has_ecg and has_oct)):
            stat["dropped_missing_any"] += 1
            continue

        # Map to existing model keys: text->scalar, cxr->oct, ecg->ecg
        t["text_embeddings"] = [scalar_vec.astype(np.float32)] if has_scalar else []
        t["text_missing"] = 0 if has_scalar else 1

        t["ecg_feats"] = [ecg_vec.astype(np.float32)] if has_ecg else []
        t["ecg_missing"] = 0 if has_ecg else 1

        t["cxr_feats"] = [oct_vec.astype(np.float32)] if has_oct else []
        t["cxr_missing"] = 0 if has_oct else 1

        out.append(t)

    stat["kept_samples"] = len(out)
    return out, stat


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    train_path = args.in_dir / "train_samples.pkl"
    val_path = args.in_dir / "val_samples.pkl"
    test_path = args.in_dir / "test_samples.pkl"
    for p in [train_path, val_path, test_path]:
        if not p.exists():
            raise FileNotFoundError(f"Missing split file: {p}")

    train_samples = _load_pickle(train_path)
    val_samples = _load_pickle(val_path)
    test_samples = _load_pickle(test_path)

    train_pids = [_normalize_pid(s.get("person_id", s.get("name", ""))) for s in train_samples]

    ecg_lookup, ecg_dim = _load_embedding_table(args.ecg_csv, prefix="ecg_")
    oct_lookup, oct_dim = _load_embedding_table(args.oct_csv, prefix="oct_")

    scalar_df = _load_scalar_table(
        scalar_csv=args.scalar_csv,
        include_clinical_counts=bool(args.include_clinical_counts),
        clinical_data_dir=args.clinical_data_dir,
        include_wam_averages=bool(args.include_wam_averages),
        wam_scalar_csv=args.wam_scalar_csv,
        scalar_feature_mode=str(args.scalar_feature_mode),
    )
    scalar_lookup, scalar_dim, scalar_mean, scalar_std = _build_scalar_lookup(scalar_df, train_pids)

    train_out, st_train = _augment_split(
        train_samples,
        scalar_lookup,
        ecg_lookup,
        oct_lookup,
        allow_missing_modalities=bool(args.allow_missing_modalities),
    )
    val_out, st_val = _augment_split(
        val_samples,
        scalar_lookup,
        ecg_lookup,
        oct_lookup,
        allow_missing_modalities=bool(args.allow_missing_modalities),
    )
    test_out, st_test = _augment_split(
        test_samples,
        scalar_lookup,
        ecg_lookup,
        oct_lookup,
        allow_missing_modalities=bool(args.allow_missing_modalities),
    )

    _save_pickle(train_out, args.out_dir / "train_samples.pkl")
    _save_pickle(val_out, args.out_dir / "val_samples.pkl")
    _save_pickle(test_out, args.out_dir / "test_samples.pkl")

    meta = {
        "config": {
            "in_dir": str(args.in_dir),
            "out_dir": str(args.out_dir),
            "ecg_csv": str(args.ecg_csv),
            "oct_csv": str(args.oct_csv),
            "scalar_csv": str(args.scalar_csv),
            "include_clinical_counts": bool(args.include_clinical_counts),
            "include_wam_averages": bool(args.include_wam_averages),
            "allow_missing_modalities": bool(args.allow_missing_modalities),
            "scalar_feature_mode": str(args.scalar_feature_mode),
        },
        "dims": {
            "scalar_dim": int(scalar_dim),
            "ecg_dim": int(ecg_dim),
            "oct_dim": int(oct_dim),
        },
        "scalar_feature_mean_train": scalar_mean,
        "scalar_feature_std_train": scalar_std,
        "split_stats": {
            "train": st_train,
            "val": st_val,
            "test": st_test,
        },
    }

    with open(args.out_dir / "augmentation_stats.json", "w") as f:
        json.dump(meta, f, indent=2)

    print("Saved augmented splits to:", args.out_dir)
    print("dims:", meta["dims"])
    print("train/val/test kept:", len(train_out), len(val_out), len(test_out))


if __name__ == "__main__":
    main()
