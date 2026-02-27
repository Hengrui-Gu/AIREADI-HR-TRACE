# TRACE Project Overview

This repository integrates two main components:

- **TRACE** — Temporal Conditional Multimodal Diffusion
- **FuseMoE** — Mixture-of-Experts Multimodal Fusion Backbone

The original TRACE implementation was maintained by Yishuo Chen (ICML version).  
The original codebase and README were configured for the **MIMIC-IV dataset**.

The ICML paper is included in this repository for methodological reference.

---

# Problem Setting

TRACE addresses the problem of **partial modality missingness** in multimodal time-series learning.

Partial missingness means:

- A modality is present
- But contains missing segments or partially observed values

The objective is to:

1. Recover missing modality content
2. Perform multimodal fusion for downstream prediction

---

# Two-Stage Architecture

TRACE operates in two sequential stages.

## Stage 1 — Multimodal Conditional Diffusion

Directory: diffusion/


This module:

- Learns joint multimodal distributions
- Uses modality masks as conditioning signals
- Generates missing values for partially observed modalities
- Produces imputed multimodal representations

Important:

The diffusion model is **multimodal**, modeling cross-modality correlations during generation.

Output:

> Completed (imputed) multimodal data

---

## Stage 2 — MoE-Based Multimodal Fusion (FuseMoE)

Directory:

This module:

- Uses the FuseMoE Transformer backbone
- Performs multimodal feature fusion
- Applies mixture-of-experts gating
- Produces final task predictions

# Modifications for AI-READI Preliminary Benchmarking

The core architecture (Multimodal Diffusion + FuseMoE) remains unchanged.  
Most changes are dataset-specific and occur in preprocessing, modality formatting, and task definition.

---

## 1. Preprocessing Modifications

### 1.1 Modality Input Format

The diffusion model requires imputable modalities to be:

- Time-series (TS), or
- Time-series embeddings (TS embeddings)

For the original MIMIC-IV setting:

- Only time-series modalities were imputed via diffusion.
- Other missing modalities were not reconstructed using the diffusion model.

For the MOSEI dataset (ICML paper):

- All inputs were already encoded into embeddings.
- Therefore, they were directly compatible with diffusion-based imputation.

---

🌱 **Next Step Extension**  

This repository does **not** include encoder implementations for raw modalities  
(e.g., imaging, audio, text).

If AI-READI includes raw modalities, an encoder stage can be added before diffusion  
to transform raw inputs into embeddings.

This is a possible extension after the initial benchmarking.

---

### 1.2 Diffusion Data Preprocessing

Folder: diffusion/data_preprocessing/

This folder is specifically for MIMIC-IV
### 1.3 FuseMoE Preprocessing

Folder: moe_fusion/preprocessing/



This module prepares inputs for the FuseMoE fusion stage.

Key operation:

- Temporal resampling to a unified time resolution

Default setting:

In `moe_fusion/utils/util.py` (around line 118):

```python
parser.add_argument("--tt_max", default=48, type=int, help="max time for irregular time series.") 
```

The default value 48 corresponds to the 48-hour ICU window in MIMIC-IV.

For AI-READI:

This value might be redefined according to the dataset’s temporal structure.

---
🌱 **Next Step (Optional Extension)**  

The original sampling strategy is close to a right-nearest sampling scheme.  
When used in FuseMoE, it effectively acts as a naive imputation mechanism in addition to temporal resampling.

This framework can be redesigned in a more principled way, for example:

- Replacing nearest sampling with weighted averaging or interpolation
- Decoupling naive imputation from the resampling procedure

More ambitiously, since all modalities are eventually aligned to a fixed sampling rate,  
the diffusion stage itself could be redesigned to directly generate outputs at the target sampling rate,  
instead of generating first and resampling afterward.

Such redesigns may introduce additional methodological improvements  
and can be explored after the first round of benchmarking.

---


## Task-Specific Loss Modification

When adapting to AI-READI, task definitions may change (e.g., classification, regression, survival prediction).

### Task Loss Computation

Location:

moe_fusion/core/model.py

Loss definition (in MULTCrossModel, around lines 513 and  520):

``` task_loss = self.loss_fct1(output, labels) ```

To adapt:

Modify loss_fct1 based on task type

Ensure output dimensionality matches label structure

### Total Loss and Backpropagation

Location:

moe_fusion/core/train.py

line 164:

```total_loss = loss + balance_loss_coef * balance_loss
accelerator.backward(total_loss)
```


