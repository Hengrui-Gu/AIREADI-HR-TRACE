import copy
import torch
import torch.nn as nn
import torch.nn.functional as F

from main_model import CSDI_base


class ConcatMoEFuser(nn.Module):
    """
    Concat -> Experts MoE fuser

    Inputs:
      - text_vec: (B, text_dim)
      - cxr_vec : (B, cxr_dim)
      - ecg_vec : (B, ecg_dim)
      - text_missing/cxr_missing/ecg_missing: (B,) 1 means missing, 0 means present

    Output:
      - fused_ctx: (B, ctx_dim)
      - moe_w    : (B, num_experts)
    """
    def __init__(
        self,
        text_dim: int,
        cxr_dim: int,
        ecg_dim: int,
        ts_dim: int,
        ctx_dim: int,
        num_experts: int,
        num_layers: int = 1,
        hidden: int = 256,
        use_trainable_ecg_encoder: bool = False,
        ecg_encoder_hidden: int = 256,
        ecg_encoder_dropout: float = 0.1,
    ):
        super().__init__()
        assert num_experts >= 1, f"num_experts must be >=1, got {num_experts}"
        assert num_layers >= 1, f"num_layers must be >=1, got {num_layers}"
        self.ctx_dim = int(ctx_dim)
        self.num_experts = int(num_experts)
        self.num_layers = int(num_layers)
        self.ts_dim = int(ts_dim)
        self.ecg_dim = int(ecg_dim)
        self.use_trainable_ecg_encoder = bool(use_trainable_ecg_encoder)
        self.ecg_encoder_hidden = int(ecg_encoder_hidden)
        self.ecg_encoder_dropout = float(ecg_encoder_dropout)

        if self.use_trainable_ecg_encoder:
            h = max(16, self.ecg_encoder_hidden)
            self.ecg_encoder = nn.Sequential(
                nn.LayerNorm(self.ecg_dim),
                nn.Linear(self.ecg_dim, h),
                nn.SiLU(),
                nn.Dropout(self.ecg_encoder_dropout),
                nn.Linear(h, self.ecg_dim),
                nn.LayerNorm(self.ecg_dim),
            )
        else:
            self.ecg_encoder = nn.Identity()

        in_dim = int(text_dim) + int(cxr_dim) + int(ecg_dim) + 3 + self.ts_dim  # + missing flags + ts summary

        self.base_proj = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, self.ctx_dim),
            nn.LayerNorm(self.ctx_dim),
        )

        self.gates = nn.ModuleList()
        self.experts = nn.ModuleList()
        block_in_dim = in_dim + self.ctx_dim
        for _ in range(self.num_layers):
            self.gates.append(
                nn.Sequential(
                    nn.Linear(block_in_dim, hidden),
                    nn.SiLU(),
                    nn.Linear(hidden, self.num_experts),
                )
            )
            self.experts.append(
                nn.ModuleList(
                    [
                        nn.Sequential(
                            nn.Linear(block_in_dim, hidden),
                            nn.SiLU(),
                            nn.Linear(hidden, self.ctx_dim),
                        )
                        for _ in range(self.num_experts)
                    ]
                )
            )

    def forward(self, text_vec, cxr_vec, ecg_vec, text_missing, cxr_missing, ecg_missing, ts_vec=None):
        # vec: (B,D)  missing: (B,)
        miss = torch.stack([text_missing, cxr_missing, ecg_missing], dim=-1).float().clamp(0, 1)  # (B,3)

        # Trainable adaptor on top of frozen/precomputed ECG representation.
        if self.use_trainable_ecg_encoder:
            ecg_vec = ecg_vec + self.ecg_encoder(ecg_vec)
        else:
            ecg_vec = self.ecg_encoder(ecg_vec)

        # Zero-out missing modality embeddings to avoid leaking content
        text_vec = text_vec * (1.0 - miss[:, 0:1])
        cxr_vec  = cxr_vec  * (1.0 - miss[:, 1:2])
        ecg_vec  = ecg_vec  * (1.0 - miss[:, 2:3])

        if self.ts_dim > 0:
            if ts_vec is None:
                ts_vec = torch.zeros(text_vec.size(0), self.ts_dim, device=text_vec.device, dtype=text_vec.dtype)
            elif ts_vec.shape[1] != self.ts_dim:
                raise ValueError(f"ts_vec dim mismatch: expected {self.ts_dim}, got {ts_vec.shape[1]}")
            raw = torch.cat([text_vec, cxr_vec, ecg_vec, miss, ts_vec], dim=-1)  # (B, in_dim)
        else:
            raw = torch.cat([text_vec, cxr_vec, ecg_vec, miss], dim=-1)  # (B, in_dim)
        fused = self.base_proj(raw)  # (B, ctx)

        w_all = []
        for gate, experts in zip(self.gates, self.experts):
            x = torch.cat([raw, fused], dim=-1)
            logits = gate(x)  # (B, E)
            w = F.softmax(logits, dim=-1)
            outs = torch.stack([exp(x) for exp in experts], dim=1)  # (B, E, ctx)
            delta = (w.unsqueeze(-1) * outs).sum(dim=1)  # (B, ctx)
            fused = fused + delta  # residual update
            w_all.append(w)

        # return mean routing over MoE layers, shape (B, E)
        moe_w = torch.stack(w_all, dim=0).mean(dim=0)
        return fused, moe_w


class CSDI_MultiModal_MoE(CSDI_base):
    """
    Multimodal CSDI with concat -> experts MoE conditioning.
    """
    def __init__(self, config, device, target_dim: int = 30):
        self.device = device
        self.target_dim = target_dim

        self.ctx_dim = int(config["multimodal"]["ctx_dim"])
        self.ctx_hidden = int(config["multimodal"]["ctx_hidden"])
        self.num_experts = int(config["multimodal"].get("num_experts", 3))
        self.num_moe_layers = int(config["multimodal"].get("num_moe_layers", 1))
        self.ts_summary_dim = int(config["multimodal"].get("ts_summary_dim", 0))
        self.trainable_ecg_encoder = bool(config["multimodal"].get("trainable_ecg_encoder", False))
        self.ecg_encoder_hidden = int(config["multimodal"].get("ecg_encoder_hidden", 256))
        self.ecg_encoder_dropout = float(config["multimodal"].get("ecg_encoder_dropout", 0.1))

        self.text_dim = int(config["data"]["text_dim"])
        self.ecg_dim = int(config["data"]["ecg_dim"])
        self.cxr_dim = int(config["data"]["cxr_dim"])

        cfg = copy.deepcopy(config)
        super().__init__(target_dim=target_dim, config=cfg, device=device)

        base_side_dim = self.emb_total_dim
        new_side_dim = base_side_dim + self.ctx_dim

        from diff_models import diff_CSDI
        cfg_diff = copy.deepcopy(cfg["diffusion"])
        cfg_diff["side_dim"] = new_side_dim

        input_dim = 1 if self.is_unconditional else 2
        self.diffmodel = diff_CSDI(cfg_diff, input_dim).to(self.device)

        # NEW: concat -> E experts fuser
        self.moe = ConcatMoEFuser(
            text_dim=self.text_dim,
            cxr_dim=self.cxr_dim,
            ecg_dim=self.ecg_dim,
            ts_dim=self.ts_summary_dim,
            ctx_dim=self.ctx_dim,
            num_experts=self.num_experts,
            num_layers=self.num_moe_layers,
            hidden=self.ctx_hidden,
            use_trainable_ecg_encoder=self.trainable_ecg_encoder,
            ecg_encoder_hidden=self.ecg_encoder_hidden,
            ecg_encoder_dropout=self.ecg_encoder_dropout,
        ).to(self.device)

    def process_data(self, batch):
        # (B, L, 30) -> (B, 30, L)
        observed_data = batch["irg_ts"].to(self.device).float().permute(0, 2, 1)
        observed_mask = batch["irg_ts_mask"].to(self.device).float().permute(0, 2, 1)

        observed_tp = batch["ts_tt"].to(self.device).float()  # (B, L)

        gt_mask = batch["gt_mask"].to(self.device).float().permute(0, 2, 1)
        hist_mask = batch["hist_mask"].to(self.device).float().permute(0, 2, 1)
        cond_mask = None
        if "cond_mask" in batch:
            cond_mask = batch["cond_mask"].to(self.device).float().permute(0, 2, 1)

        seq_len = batch["seq_len"].to(self.device).long()

        text_vec = batch["text_vec"].to(self.device).float()
        cxr_vec  = batch["cxr_vec"].to(self.device).float()
        ecg_vec  = batch["ecg_vec"].to(self.device).float()

        text_missing = batch["text_missing"].to(self.device).float().view(-1)
        cxr_missing  = batch["cxr_missing"].to(self.device).float().view(-1)
        ecg_missing  = batch["ecg_missing"].to(self.device).float().view(-1)

        return (observed_data, observed_mask, observed_tp,
                gt_mask, hist_mask, cond_mask, seq_len,
                text_vec, cxr_vec, ecg_vec,
                text_missing, cxr_missing, ecg_missing)

    def get_side_info_mm(self, observed_tp, cond_mask, fused_ctx):
        """
        base side_info: (B, base_side_dim, K, L)
        fused_ctx: (B, ctx_dim) -> broadcast (B, ctx_dim, K, L) -> concat
        """
        base_side = super().get_side_info(observed_tp, cond_mask)  # (B, base, K, L)
        B, _, K, L = base_side.shape
        ctx = fused_ctx[:, :, None, None].expand(B, self.ctx_dim, K, L)
        return torch.cat([base_side, ctx], dim=1)

    def _build_ts_summary(self, observed_data, observed_mask):
        """
        Build a compact per-sample summary from time-series channels for routing.
        observed_*: (B, K, L)
        Returns: (B, ts_summary_dim), or None if ts_summary_dim == 0
        """
        if self.ts_summary_dim <= 0:
            return None

        b, k, _ = observed_data.shape
        # Exclude CGM (channel 0) from routing summary to avoid target leakage.
        # Use only WAM channels [1..5] when available.
        lo = 1
        hi = min(6, k)
        if hi <= lo:
            return torch.zeros((b, int(self.ts_summary_dim)), device=observed_data.device, dtype=observed_data.dtype)

        x = observed_data[:, lo:hi, :]
        m = observed_mask[:, lo:hi, :]

        cnt = m.sum(dim=-1).clamp(min=1.0)  # (B, use_k)
        mean = (x * m).sum(dim=-1) / cnt
        centered = x - mean.unsqueeze(-1)
        var = ((centered * centered) * m).sum(dim=-1) / cnt
        std = torch.sqrt(var.clamp(min=1e-6))
        base = torch.cat([mean, std], dim=1)  # (B, 2*use_k)

        need = int(self.ts_summary_dim)
        cur = int(base.shape[1])
        if cur == need:
            return base
        if cur > need:
            return base[:, :need]

        out = torch.zeros((b, need), device=base.device, dtype=base.dtype)
        out[:, :cur] = base
        return out

    def fuse_ctx(self, text_vec, cxr_vec, ecg_vec, text_missing, cxr_missing, ecg_missing, ts_vec=None):
        fused_ctx, moe_w = self.moe(
            text_vec, cxr_vec, ecg_vec,
            text_missing, cxr_missing, ecg_missing,
            ts_vec=ts_vec,
        )
        return fused_ctx, moe_w

    def forward(self, batch, is_train=1):
        (observed_data, observed_mask, observed_tp,
         gt_mask, hist_mask, cond_mask_input, seq_len,
         text_vec, cxr_vec, ecg_vec,
         text_missing, cxr_missing, ecg_missing) = self.process_data(batch)

        if cond_mask_input is not None:
            # explicit conditioning mask from data pipeline
            cond_mask = cond_mask_input.clamp(0.0, 1.0) * observed_mask
        elif is_train == 0:
            cond_mask = gt_mask
        elif self.target_strategy != "random":
            # cond_mask: random/historical masking used by generic pretraining pipelines
            cond_mask = self.get_hist_mask(observed_mask, for_pattern_mask=hist_mask)
        else:
            cond_mask = self.get_randmask(observed_mask)

        ts_vec = self._build_ts_summary(observed_data, observed_mask)
        fused_ctx, moe_w = self.fuse_ctx(
            text_vec, cxr_vec, ecg_vec,
            text_missing, cxr_missing, ecg_missing,
            ts_vec=ts_vec,
        )
        side_info = self.get_side_info_mm(observed_tp, cond_mask, fused_ctx)

        loss_func = self.calc_loss if is_train == 1 else self.calc_loss_valid
        loss = loss_func(observed_data, cond_mask, observed_mask, side_info, is_train)

        return loss, moe_w

    @torch.no_grad()
    def evaluate(self, batch, n_samples: int):
        (observed_data, observed_mask, observed_tp,
         gt_mask, _, cond_mask_input, seq_len,
         text_vec, cxr_vec, ecg_vec,
         text_missing, cxr_missing, ecg_missing) = self.process_data(batch)

        if cond_mask_input is not None:
            cond_mask = cond_mask_input.clamp(0.0, 1.0) * observed_mask
        else:
            cond_mask = gt_mask
        target_mask = (observed_mask - cond_mask).clamp(min=0.0)

        ts_vec = self._build_ts_summary(observed_data, observed_mask)
        fused_ctx, moe_w = self.fuse_ctx(
            text_vec, cxr_vec, ecg_vec,
            text_missing, cxr_missing, ecg_missing,
            ts_vec=ts_vec,
        )
        side_info = self.get_side_info_mm(observed_tp, cond_mask, fused_ctx)

        samples = self.impute(observed_data, cond_mask, side_info, n_samples)  # (B, n_samples, K, L)

        # mask out padded region
        for i in range(len(seq_len)):
            L = int(seq_len[i].item())
            target_mask[i, :, L:] = 0
            observed_mask[i, :, L:] = 0

        return samples, observed_data, target_mask, observed_mask, observed_tp, moe_w
