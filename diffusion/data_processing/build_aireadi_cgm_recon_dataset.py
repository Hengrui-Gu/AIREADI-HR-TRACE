from __future__ import annotations

import argparse
import json
import math
import pickle
import random
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd


FEATURE_DIM = 30
CHANNELS = {
    "cgm": 0,
    "heart_rate": 1,
    "oxygen_saturation": 2,
    "stress": 3,
    "respiratory_rate": 4,
    "activity_calorie": 5,
}


@dataclass
class PersonBuiltSample:
    person_id: str
    sample: dict
    seq_len: int
    start_utc: str
    end_utc: str
    cgm_steps: int
    hr_steps: int
    spo2_steps: int
    stress_steps: int
    resp_steps: int
    cal_steps: int
    label_id: int
    label_name: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        "Build AI-READI patient-level dataset for CGM reconstruction (WAM -> CGM)"
    )
    parser.add_argument(
        "--person_list_csv",
        type=Path,
        default=Path("/home/data/hr-aireadi/sample_list_scalar_complete_with_ecg_cgm_oct_all3.csv"),
        help="CSV containing person_id column (default: 1894 complete cohort).",
    )
    parser.add_argument(
        "--dataset_root",
        type=Path,
        default=Path(
            "/home/data/aireadi/aireadi-container/"
            "b6bfc5be-4ad2-4f80-9970-4f73f0fc4ed2/dataset"
        ),
        help="AI-READI dataset root containing wearable_* folders.",
    )
    parser.add_argument(
        "--labels_csv",
        type=Path,
        default=Path("/home/data/hr-aireadi/person_id_diabetes_stage_label_intersection.csv"),
        help="Optional person-level label CSV with columns [person_id, diabetes_stage_label].",
    )
    parser.add_argument(
        "--out_dir",
        type=Path,
        default=Path("/home/data/hr-aireadi/trace_cgm_reconstruction"),
    )

    parser.add_argument("--train_ratio", type=float, default=0.70)
    parser.add_argument("--val_ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--grid_minutes", type=int, default=5, help="Uniform time grid step in minutes.")
    parser.add_argument("--min_cgm_steps", type=int, default=96, help="Minimum observed CGM steps per person.")
    parser.add_argument("--min_total_steps", type=int, default=96, help="Minimum grid length per person.")
    parser.add_argument(
        "--max_total_steps",
        type=int,
        default=0,
        help="If >0, truncate each sequence to this many earliest steps after alignment.",
    )
    parser.add_argument(
        "--allow_missing_wam",
        action="store_true",
        help="Allow missing WAM modalities; otherwise all five WAM channels must have at least one observed point.",
    )
    parser.add_argument(
        "--save_full_samples",
        action="store_true",
        help="Also save a full unsplit samples.pkl.",
    )
    return parser.parse_args()


def normalize_pid(x) -> str:
    return str(x).strip()


def read_person_ids(person_list_csv: Path) -> List[str]:
    df = pd.read_csv(person_list_csv)
    if "person_id" not in df.columns:
        raise ValueError(f"{person_list_csv} must contain 'person_id' column")
    ids = df["person_id"].astype(str).str.strip().drop_duplicates().tolist()
    if not ids:
        raise ValueError(f"No person_id found in {person_list_csv}")
    return ids


def parse_iso_utc_to_seconds(ts: Optional[str]) -> Optional[int]:
    if ts is None:
        return None
    s = str(ts).strip()
    if not s:
        return None
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        return int(datetime.fromisoformat(s).timestamp())
    except Exception:
        return None


def to_utc_iso(sec: int) -> str:
    return datetime.fromtimestamp(int(sec), timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def bucket_time(sec: int, grid_seconds: int) -> int:
    return (int(sec) // int(grid_seconds)) * int(grid_seconds)


def mean_bucketize(records: Iterable[Tuple[int, float]], grid_seconds: int) -> Dict[int, float]:
    sum_map: Dict[int, float] = defaultdict(float)
    cnt_map: Dict[int, int] = defaultdict(int)
    for sec, val in records:
        b = bucket_time(sec, grid_seconds)
        sum_map[b] += float(val)
        cnt_map[b] += 1
    out = {}
    for b, s in sum_map.items():
        out[b] = float(s / max(cnt_map[b], 1))
    return out


def parse_glucose_value(v) -> Optional[float]:
    if isinstance(v, str):
        lv = v.strip().lower()
        if lv == "low":
            return 40.0
        if lv == "high":
            return 400.0
    try:
        fv = float(v)
    except Exception:
        return None
    if (not math.isfinite(fv)) or fv < 20.0 or fv > 600.0:
        return None
    return float(fv)


def parse_cgm_file(path: Path, grid_seconds: int) -> Dict[int, float]:
    payload = json.loads(path.read_text())
    rows = payload.get("body", {}).get("cgm", [])
    recs = []
    for r in rows:
        etf = r.get("effective_time_frame", {})
        ti = etf.get("time_interval", {})
        ts = ti.get("start_date_time") or ti.get("end_date_time")
        sec = parse_iso_utc_to_seconds(ts)
        if sec is None:
            continue

        bg = r.get("blood_glucose", {})
        val = parse_glucose_value(bg.get("value"))
        if val is None:
            continue
        recs.append((sec, val))

    return mean_bucketize(recs, grid_seconds=grid_seconds)


def parse_wam_file(path: Path, modality: str, grid_seconds: int) -> Dict[int, float]:
    payload = json.loads(path.read_text())
    body = payload.get("body", {})

    if modality == "heart_rate":
        rows = body.get("heart_rate", [])

        def _extract(r):
            sec = parse_iso_utc_to_seconds(r.get("effective_time_frame", {}).get("date_time"))
            val = r.get("heart_rate", {}).get("value")
            return sec, val

        lower, upper = 1.0, 260.0
    elif modality == "oxygen_saturation":
        rows = body.get("breathing", [])

        def _extract(r):
            sec = parse_iso_utc_to_seconds(r.get("effective_time_frame", {}).get("date_time"))
            val = r.get("oxygen_saturation", {}).get("value")
            return sec, val

        lower, upper = 1.0, 100.0
    elif modality == "stress":
        rows = body.get("stress", [])

        def _extract(r):
            sec = parse_iso_utc_to_seconds(r.get("effective_time_frame", {}).get("date_time"))
            val = r.get("stress", {}).get("value")
            return sec, val

        lower, upper = 0.0, 300.0
    elif modality == "respiratory_rate":
        rows = body.get("breathing", [])

        def _extract(r):
            sec = parse_iso_utc_to_seconds(r.get("effective_time_frame", {}).get("date_time"))
            val = r.get("respiratory_rate", {}).get("value")
            return sec, val

        lower, upper = 1.0, 100.0
    elif modality == "activity_calorie":
        rows = body.get("activity", [])

        def _extract(r):
            sec = parse_iso_utc_to_seconds(r.get("effective_time_frame", {}).get("date_time"))
            val = r.get("calories_value", {}).get("value")
            return sec, val

        lower, upper = 0.0, 10000.0
    else:
        raise ValueError(f"Unsupported modality: {modality}")

    recs: List[Tuple[int, float]] = []
    for r in rows:
        sec, val = _extract(r)
        if sec is None:
            continue
        try:
            fv = float(val)
        except Exception:
            continue
        if (not math.isfinite(fv)) or fv < lower or fv > upper:
            continue
        recs.append((sec, fv))

    return mean_bucketize(recs, grid_seconds=grid_seconds)


def load_labels(labels_csv: Optional[Path]) -> Tuple[Dict[str, int], Dict[int, str], Dict[str, str]]:
    if labels_csv is None or (not labels_csv.exists()):
        return {}, {}, {}

    df = pd.read_csv(labels_csv)
    if "person_id" not in df.columns or "diabetes_stage_label" not in df.columns:
        return {}, {}, {}

    tmp = df[["person_id", "diabetes_stage_label"]].copy()
    tmp["person_id"] = tmp["person_id"].astype(str).str.strip()
    tmp["diabetes_stage_label"] = tmp["diabetes_stage_label"].astype(str).str.strip()
    tmp = tmp.drop_duplicates(subset=["person_id"], keep="first")

    uniq = sorted(tmp["diabetes_stage_label"].dropna().unique().tolist())
    label_to_id = {lab: i for i, lab in enumerate(uniq)}
    id_to_label = {i: lab for lab, i in label_to_id.items()}

    pid_to_label_name = {pid: lab for pid, lab in zip(tmp["person_id"], tmp["diabetes_stage_label"])}
    pid_to_label_id = {pid: label_to_id.get(lab, -1) for pid, lab in pid_to_label_name.items()}
    return pid_to_label_id, id_to_label, pid_to_label_name


def stratified_split(
    items: List[PersonBuiltSample],
    train_ratio: float,
    val_ratio: float,
    seed: int,
) -> Tuple[List[PersonBuiltSample], List[PersonBuiltSample], List[PersonBuiltSample]]:
    rng = random.Random(seed)

    if not items:
        return [], [], []

    by_label: Dict[int, List[PersonBuiltSample]] = defaultdict(list)
    for it in items:
        by_label[int(it.label_id)].append(it)

    train, val, test = [], [], []

    for _, group in by_label.items():
        rng.shuffle(group)
        n = len(group)

        if n == 1:
            train.extend(group)
            continue

        n_train = int(round(n * train_ratio))
        n_val = int(round(n * val_ratio))

        n_train = max(1, min(n_train, n - 1))
        n_val = max(0, min(n_val, n - n_train - 1))
        n_test = n - n_train - n_val
        if n_test <= 0:
            n_test = 1
            if n_val > 0:
                n_val -= 1
            else:
                n_train -= 1

        train.extend(group[:n_train])
        val.extend(group[n_train:n_train + n_val])
        test.extend(group[n_train + n_val:])

    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(test)
    return train, val, test


def build_one_person_sample(
    person_id: str,
    cgm_path: Path,
    hr_path: Path,
    spo2_path: Path,
    stress_path: Path,
    resp_path: Path,
    cal_path: Path,
    grid_seconds: int,
    min_cgm_steps: int,
    min_total_steps: int,
    max_total_steps: int,
    allow_missing_wam: bool,
    label_id: int,
    label_name: str,
) -> Optional[PersonBuiltSample]:
    try:
        cgm_map = parse_cgm_file(cgm_path, grid_seconds=grid_seconds)
    except Exception:
        return None

    if len(cgm_map) < int(min_cgm_steps):
        return None

    wam_maps = {}
    modality_to_path = {
        "heart_rate": hr_path,
        "oxygen_saturation": spo2_path,
        "stress": stress_path,
        "respiratory_rate": resp_path,
        "activity_calorie": cal_path,
    }
    for mod, path in modality_to_path.items():
        if (path is None) or (not path.exists()):
            wam_maps[mod] = {}
            continue
        try:
            wam_maps[mod] = parse_wam_file(path, modality=mod, grid_seconds=grid_seconds)
        except Exception:
            wam_maps[mod] = {}

    if (not allow_missing_wam) and any(len(v) == 0 for v in wam_maps.values()):
        return None

    cgm_times = sorted(cgm_map.keys())
    t0 = int(cgm_times[0])
    t1 = int(cgm_times[-1])
    if t1 < t0:
        return None

    L = int((t1 - t0) // grid_seconds + 1)
    if L < int(min_total_steps):
        return None

    if max_total_steps and max_total_steps > 0:
        L = min(L, int(max_total_steps))
        t1 = t0 + (L - 1) * grid_seconds

    values = np.zeros((L, FEATURE_DIM), dtype=np.float32)
    obs_mask = np.zeros((L, FEATURE_DIM), dtype=np.float32)
    cond_mask = np.zeros((L, FEATURE_DIM), dtype=np.float32)

    def _place(series_map: Dict[int, float], ch_idx: int):
        for sec, val in series_map.items():
            if sec < t0 or sec > t1:
                continue
            pos = int((sec - t0) // grid_seconds)
            if pos < 0 or pos >= L:
                continue
            values[pos, ch_idx] = float(val)
            obs_mask[pos, ch_idx] = 1.0

    _place(cgm_map, CHANNELS["cgm"])
    _place(wam_maps["heart_rate"], CHANNELS["heart_rate"])
    _place(wam_maps["oxygen_saturation"], CHANNELS["oxygen_saturation"])
    _place(wam_maps["stress"], CHANNELS["stress"])
    _place(wam_maps["respiratory_rate"], CHANNELS["respiratory_rate"])
    _place(wam_maps["activity_calorie"], CHANNELS["activity_calorie"])

    # WAM channels are visible condition; CGM channel is reconstruction target.
    cond_mask[:, 1:6] = obs_mask[:, 1:6]

    ts_tt = (np.arange(L, dtype=np.float32) * (grid_seconds / 60.0)).astype(np.float32)

    # Fill missing positions with zeroed value by construction.
    values = values * obs_mask

    try:
        name_int = int(person_id)
    except Exception:
        name_int = abs(hash(person_id)) % (2**31)

    sample = {
        "irg_ts": values,
        "irg_ts_mask": obs_mask,
        "ts_tt": ts_tt,
        "cond_mask": cond_mask,
        "text_embeddings": [],
        "cxr_feats": [],
        "ecg_feats": [],
        "text_missing": 1,
        "cxr_missing": 1,
        "ecg_missing": 1,
        "label": int(label_id),
        "name": int(name_int),
        "hadm_id": 0,
        "stay_id": 0,
        "person_id": person_id,
    }

    return PersonBuiltSample(
        person_id=person_id,
        sample=sample,
        seq_len=L,
        start_utc=to_utc_iso(t0),
        end_utc=to_utc_iso(t1),
        cgm_steps=int(obs_mask[:, CHANNELS["cgm"]].sum()),
        hr_steps=int(obs_mask[:, CHANNELS["heart_rate"]].sum()),
        spo2_steps=int(obs_mask[:, CHANNELS["oxygen_saturation"]].sum()),
        stress_steps=int(obs_mask[:, CHANNELS["stress"]].sum()),
        resp_steps=int(obs_mask[:, CHANNELS["respiratory_rate"]].sum()),
        cal_steps=int(obs_mask[:, CHANNELS["activity_calorie"]].sum()),
        label_id=int(label_id),
        label_name=label_name,
    )


def summarize_split(items: List[PersonBuiltSample], grid_minutes: int) -> dict:
    if not items:
        return {
            "n_persons": 0,
            "seq_len": {"min": 0, "max": 0, "mean": 0.0, "median": 0.0, "sum": 0},
            "cgm_steps": 0,
            "cgm_hours": 0.0,
            "wam_steps": {
                "heart_rate": 0,
                "oxygen_saturation": 0,
                "stress": 0,
                "respiratory_rate": 0,
                "activity_calorie": 0,
            },
        }

    lens = np.array([it.seq_len for it in items], dtype=np.float64)
    cgm_steps = int(sum(it.cgm_steps for it in items))
    wam_steps = {
        "heart_rate": int(sum(it.hr_steps for it in items)),
        "oxygen_saturation": int(sum(it.spo2_steps for it in items)),
        "stress": int(sum(it.stress_steps for it in items)),
        "respiratory_rate": int(sum(it.resp_steps for it in items)),
        "activity_calorie": int(sum(it.cal_steps for it in items)),
    }

    return {
        "n_persons": int(len(items)),
        "seq_len": {
            "min": int(lens.min()),
            "max": int(lens.max()),
            "mean": float(lens.mean()),
            "median": float(np.median(lens)),
            "sum": int(lens.sum()),
        },
        "cgm_steps": cgm_steps,
        "cgm_hours": float(cgm_steps * grid_minutes / 60.0),
        "wam_steps": wam_steps,
    }


def flatten_stats(stats: dict) -> pd.DataFrame:
    rows = []
    for split in ["train", "val", "test"]:
        s = stats[split]
        rows.extend(
            [
                {"split": split, "metric": "n_persons", "value": s["n_persons"]},
                {"split": split, "metric": "seq_len_min", "value": s["seq_len"]["min"]},
                {"split": split, "metric": "seq_len_max", "value": s["seq_len"]["max"]},
                {"split": split, "metric": "seq_len_mean", "value": s["seq_len"]["mean"]},
                {"split": split, "metric": "seq_len_median", "value": s["seq_len"]["median"]},
                {"split": split, "metric": "seq_len_sum", "value": s["seq_len"]["sum"]},
                {"split": split, "metric": "cgm_steps", "value": s["cgm_steps"]},
                {"split": split, "metric": "cgm_hours", "value": s["cgm_hours"]},
                {"split": split, "metric": "wam_steps_heart_rate", "value": s["wam_steps"]["heart_rate"]},
                {
                    "split": split,
                    "metric": "wam_steps_oxygen_saturation",
                    "value": s["wam_steps"]["oxygen_saturation"],
                },
                {"split": split, "metric": "wam_steps_stress", "value": s["wam_steps"]["stress"]},
                {
                    "split": split,
                    "metric": "wam_steps_respiratory_rate",
                    "value": s["wam_steps"]["respiratory_rate"],
                },
                {
                    "split": split,
                    "metric": "wam_steps_activity_calorie",
                    "value": s["wam_steps"]["activity_calorie"],
                },
            ]
        )
    return pd.DataFrame(rows)


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    cgm_manifest_path = args.dataset_root / "wearable_blood_glucose" / "manifest.tsv"
    wam_manifest_path = args.dataset_root / "wearable_activity_monitor" / "manifest.tsv"

    if not cgm_manifest_path.exists():
        raise FileNotFoundError(f"Missing {cgm_manifest_path}")
    if not wam_manifest_path.exists():
        raise FileNotFoundError(f"Missing {wam_manifest_path}")

    person_ids = read_person_ids(args.person_list_csv)

    cgm_manifest = pd.read_csv(cgm_manifest_path, sep="\t")
    wam_manifest = pd.read_csv(wam_manifest_path, sep="\t")

    cgm_manifest["person_id"] = cgm_manifest["person_id"].apply(normalize_pid)
    wam_manifest["person_id"] = wam_manifest["person_id"].apply(normalize_pid)

    cgm_manifest = cgm_manifest.drop_duplicates(subset=["person_id"], keep="first").set_index("person_id")
    wam_manifest = wam_manifest.drop_duplicates(subset=["person_id"], keep="first").set_index("person_id")

    pid_to_label_id, id_to_label, pid_to_label_name = load_labels(args.labels_csv)

    grid_seconds = int(args.grid_minutes * 60)

    built: List[PersonBuiltSample] = []
    skip_reasons = defaultdict(int)

    for i, pid in enumerate(person_ids):
        if pid not in cgm_manifest.index:
            skip_reasons["missing_cgm_manifest"] += 1
            continue
        if pid not in wam_manifest.index:
            skip_reasons["missing_wam_manifest"] += 1
            continue

        row_cgm = cgm_manifest.loc[pid]
        row_wam = wam_manifest.loc[pid]

        cgm_rel = row_cgm.get("glucose_filepath", None)
        hr_rel = row_wam.get("heartrate_filepath", None)
        spo2_rel = row_wam.get("oxygen_saturation_filepath", None)
        stress_rel = row_wam.get("stress_level_filepath", None)
        resp_rel = row_wam.get("respiratory_rate_filepath", None)
        cal_rel = row_wam.get("active_calories_filepath", None)

        if pd.isna(cgm_rel):
            skip_reasons["missing_cgm_path"] += 1
            continue

        rel_paths = [hr_rel, spo2_rel, stress_rel, resp_rel, cal_rel]
        if (not args.allow_missing_wam) and any(pd.isna(x) for x in rel_paths):
            skip_reasons["missing_some_wam_path"] += 1
            continue

        def _join_rel(x) -> Optional[Path]:
            if x is None or pd.isna(x):
                return None
            s = str(x).strip()
            if not s:
                return None
            if s.startswith("/"):
                s = s[1:]
            return args.dataset_root / s

        cgm_path = _join_rel(cgm_rel)
        hr_path = _join_rel(hr_rel)
        spo2_path = _join_rel(spo2_rel)
        stress_path = _join_rel(stress_rel)
        resp_path = _join_rel(resp_rel)
        cal_path = _join_rel(cal_rel)

        if cgm_path is None or (not cgm_path.exists()):
            skip_reasons["cgm_file_not_found"] += 1
            continue

        if (not args.allow_missing_wam) and any(
            (p is None or (not p.exists())) for p in [hr_path, spo2_path, stress_path, resp_path, cal_path]
        ):
            skip_reasons["wam_file_not_found"] += 1
            continue

        label_name = pid_to_label_name.get(pid, "unknown")
        label_id = int(pid_to_label_id.get(pid, -1))

        sample_obj = build_one_person_sample(
            person_id=pid,
            cgm_path=cgm_path,
            hr_path=hr_path,
            spo2_path=spo2_path,
            stress_path=stress_path,
            resp_path=resp_path,
            cal_path=cal_path,
            grid_seconds=grid_seconds,
            min_cgm_steps=args.min_cgm_steps,
            min_total_steps=args.min_total_steps,
            max_total_steps=args.max_total_steps,
            allow_missing_wam=args.allow_missing_wam,
            label_id=label_id,
            label_name=label_name,
        )
        if sample_obj is None:
            skip_reasons["failed_build_or_too_short"] += 1
            continue

        built.append(sample_obj)

        if (i + 1) % 200 == 0:
            print(f"processed {i + 1}/{len(person_ids)} candidates, built={len(built)}")

    if len(built) < 10:
        raise RuntimeError(f"Built too few samples: {len(built)}")

    train_items, val_items, test_items = stratified_split(
        built,
        train_ratio=float(args.train_ratio),
        val_ratio=float(args.val_ratio),
        seed=int(args.seed),
    )

    train_samples = [it.sample for it in train_items]
    val_samples = [it.sample for it in val_items]
    test_samples = [it.sample for it in test_items]

    with open(out_dir / "train_samples.pkl", "wb") as f:
        pickle.dump(train_samples, f)
    with open(out_dir / "val_samples.pkl", "wb") as f:
        pickle.dump(val_samples, f)
    with open(out_dir / "test_samples.pkl", "wb") as f:
        pickle.dump(test_samples, f)

    if args.save_full_samples:
        with open(out_dir / "all_samples.pkl", "wb") as f:
            pickle.dump([it.sample for it in built], f)

    split_rows = []
    for split_name, items in [("train", train_items), ("val", val_items), ("test", test_items)]:
        for it in items:
            split_rows.append(
                {
                    "person_id": it.person_id,
                    "split": split_name,
                    "label_id": it.label_id,
                    "label_name": it.label_name,
                    "seq_len": it.seq_len,
                    "cgm_steps": it.cgm_steps,
                    "heart_rate_steps": it.hr_steps,
                    "oxygen_saturation_steps": it.spo2_steps,
                    "stress_steps": it.stress_steps,
                    "respiratory_rate_steps": it.resp_steps,
                    "activity_calorie_steps": it.cal_steps,
                    "start_utc": it.start_utc,
                    "end_utc": it.end_utc,
                }
            )
    split_df = pd.DataFrame(split_rows)
    split_df.to_csv(out_dir / "split_person_list.csv", index=False)

    stats = {
        "config": {
            "person_list_csv": str(args.person_list_csv),
            "dataset_root": str(args.dataset_root),
            "labels_csv": str(args.labels_csv) if args.labels_csv is not None else None,
            "train_ratio": float(args.train_ratio),
            "val_ratio": float(args.val_ratio),
            "test_ratio": float(1.0 - args.train_ratio - args.val_ratio),
            "seed": int(args.seed),
            "grid_minutes": int(args.grid_minutes),
            "min_cgm_steps": int(args.min_cgm_steps),
            "min_total_steps": int(args.min_total_steps),
            "max_total_steps": int(args.max_total_steps),
            "allow_missing_wam": bool(args.allow_missing_wam),
        },
        "cohort": {
            "requested_persons": int(len(person_ids)),
            "built_persons": int(len(built)),
            "skip_reasons": {k: int(v) for k, v in sorted(skip_reasons.items())},
            "label_map": {str(k): v for k, v in id_to_label.items()},
            "label_distribution_built": {
                str(k): int(v)
                for k, v in split_df["label_name"].value_counts(dropna=False).to_dict().items()
            },
        },
        "train": summarize_split(train_items, grid_minutes=int(args.grid_minutes)),
        "val": summarize_split(val_items, grid_minutes=int(args.grid_minutes)),
        "test": summarize_split(test_items, grid_minutes=int(args.grid_minutes)),
    }

    with open(out_dir / "dataset_statistics.json", "w") as f:
        json.dump(stats, f, indent=2)

    flat = flatten_stats(stats)
    flat.to_csv(out_dir / "dataset_statistics.csv", index=False)

    print("Saved:")
    print("  -", out_dir / "train_samples.pkl")
    print("  -", out_dir / "val_samples.pkl")
    print("  -", out_dir / "test_samples.pkl")
    print("  -", out_dir / "split_person_list.csv")
    print("  -", out_dir / "dataset_statistics.json")
    print("  -", out_dir / "dataset_statistics.csv")
    print(
        f"Built samples: train={len(train_samples)} val={len(val_samples)} test={len(test_samples)}"
    )


if __name__ == "__main__":
    main()
