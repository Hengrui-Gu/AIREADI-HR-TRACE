# TRACE-on-AI-READI

This repository contains a TRACE-style multimodal diffusion framework adapted for AI-READI, with MoE-based multimodal conditioning and fairness diagnostics.

The original TRACE codebase was maintained by Yishuo Chen:
https://github.com/chips96/Trace

## What This Repo Does

- Reconstructs CGM (continuous glucose monitoring) time series with conditional diffusion.
- Uses multimodal side information with Mixture-of-Experts (MoE) fusion.
- Supports fairness diagnostics on expert routing behavior and outcome gaps.

## Input Modalities (Current AI-READI Setting)

### Temporal channels (aligned to 5-minute UTC grid)

- `cgm` (channel 0): reconstruction target.
- `heart_rate` (channel 1): WAM conditioning signal.
- `oxygen_saturation` (channel 2): WAM conditioning signal.
- `stress` (channel 3): WAM conditioning signal.
- `respiratory_rate` (channel 4): WAM conditioning signal.
- `activity_calorie` (channel 5): WAM conditioning signal.

### Non-temporal side modalities (person-level)

- Scalar vector (`text_vec` in code): typically `[sex_code, age, condition_count]`.
- ECG embedding (`ecg_vec`): default 256-D.
- OCT embedding (`cxr_vec` in code): default 512-D.

Notes:
- In this codebase, scalar is mapped to `text_vec` and OCT is mapped to `cxr_vec` for compatibility with the original TRACE naming.
- You can enable a trainable ECG adaptor (`--trainable_ecg_encoder`).

## Repository Structure

- `diffusion/`
- `diffusion/data_processing/build_aireadi_cgm_recon_dataset.py`
- `diffusion/data_processing/augment_splits_with_aireadi_modalities.py`
- `diffusion/train_mm_diffusion.py`
- `diffusion/fairness_eval_mm.py`
- `moe_fusion/` (original downstream fusion components)

## Environment

```bash
conda create -n flex-moe python=3.10 -y
conda activate flex-moe
pip install -r requirements.txt
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

If your CUDA stack is different, install the matching PyTorch wheel.

## End-to-End AI-READI Pipeline

### 1) Build person-level CGM reconstruction dataset

```bash
python diffusion/data_processing/build_aireadi_cgm_recon_dataset.py \
  --person_list_csv /home/data/hr-aireadi/sample_list_scalar_complete_with_ecg_cgm_oct_all3.csv \
  --dataset_root /home/data/aireadi/aireadi-container/b6bfc5be-4ad2-4f80-9970-4f73f0fc4ed2/dataset \
  --labels_csv /home/data/hr-aireadi/person_id_diabetes_stage_label_intersection.csv \
  --out_dir /home/data/hr-aireadi/trace_cgm_reconstruction_len512 \
  --grid_minutes 5 \
  --min_cgm_steps 96 \
  --min_total_steps 96 \
  --max_total_steps 512
```

Output:
- `train_samples.pkl`
- `val_samples.pkl`
- `test_samples.pkl`

### 2) Attach non-temporal modalities (scalar + ECG + OCT)

```bash
python diffusion/data_processing/augment_splits_with_aireadi_modalities.py \
  --in_dir /home/data/hr-aireadi/trace_cgm_reconstruction_len512 \
  --out_dir /home/data/hr-aireadi/trace_cgm_reconstruction_len512_non_ts3_scalar3 \
  --ecg_csv /home/data/hr-aireadi/ai-readi_preprocessing/outputs_emb/ecg_attia256_person_mean.csv \
  --oct_csv /home/data/hr-aireadi/ai-readi_preprocessing/outputs_img/macular_oct_clip_embeddings.csv \
  --scalar_csv /home/data/hr-aireadi/person_id_diabetes_stage_label_intersection.csv \
  --include_clinical_counts \
  --scalar_feature_mode sex_age_condition
```

### 3) Train multimodal diffusion + MoE

```bash
python diffusion/train_mm_diffusion.py \
  --train_data /home/data/hr-aireadi/trace_cgm_reconstruction_len512_non_ts3_scalar3/train_samples.pkl \
  --val_data /home/data/hr-aireadi/trace_cgm_reconstruction_len512_non_ts3_scalar3/val_samples.pkl \
  --test_data /home/data/hr-aireadi/trace_cgm_reconstruction_len512_non_ts3_scalar3/test_samples.pkl \
  --gpu 0 \
  --epochs 5 \
  --batch_size 32 \
  --lr 1e-4 \
  --num_experts 8 \
  --num_moe_layers 1 \
  --lb_loss_weight 0.005 \
  --ts_summary_dim 10 \
  --scalar_dim 3 \
  --ecg_dim 256 \
  --oct_dim 512 \
  --trainable_ecg_encoder \
  --ecg_encoder_hidden 256 \
  --ecg_encoder_dropout 0.1 \
  --val_every 1 \
  --val_n_samples 1 \
  --test_n_samples 1 \
  --metrics_root /home/data/hr-aireadi/trace_cgm_reconstruction_len512_non_ts3_scalar3 \
  --folder_name exp_full_moe8
```

Key outputs:
- `final_metrics.json`
- `metrics.csv`
- `split_statistics.json`
- `ckpt/best.pt`

### 4) WAM channel ablation examples

Drop SpO2:
```bash
python diffusion/train_mm_diffusion.py ... --drop_wam_channels oxygen_saturation
```

Drop activity calories:
```bash
python diffusion/train_mm_diffusion.py ... --drop_wam_channels activity_calorie
```

### 5) Fairness evaluation on test split

```bash
python diffusion/fairness_eval_mm.py \
  --test_data /home/data/hr-aireadi/trace_cgm_reconstruction_len512_non_ts3_scalar3/test_samples.pkl \
  --ckpt /home/data/hr-aireadi/trace_cgm_reconstruction_len512_non_ts3_scalar3/exp_full_moe8/ckpt/best.pt \
  --final_metrics_json /home/data/hr-aireadi/trace_cgm_reconstruction_len512_non_ts3_scalar3/exp_full_moe8/final_metrics.json \
  --sex_csv /home/data/hr-aireadi/person_level_wam_scalar_features.csv \
  --gpu 0 \
  --n_samples 1 \
  --n_shuffles 1000 \
  --out_dir /home/data/hr-aireadi/trace_cgm_reconstruction_len512_non_ts3_scalar3/exp_full_moe8/fairness_sex
```

Outputs include:
- `outcome_fairness_sex.json`
- `process_fairness_summary.json`
- `process_fairness_by_expert.csv`
- `expert_bias_specialization_heatmap.png`

## Core Training Loss

- Diffusion reconstruction loss on target region.
- Optional Switch-style MoE load balancing loss:
  - set by `--lb_loss_weight`.

## Acknowledgement

This project builds on TRACE and FuseMoE ideas. Thanks to all original authors and maintainers.
