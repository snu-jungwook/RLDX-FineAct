"""QFormer + DiscreteActionHead modules for FineAct.

Ported from /data/jungwook/FineAct/reference/flow_matching_action_head_flare_qformer_action_dit_discrete_ctf.py.

Stage 1 of FineAct: a Q-Former (cross-attending learnable queries to the VLM hidden state)
plus per-action-dimension Coarse-to-Fine discrete classification heads.
"""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class QFormerLayer(nn.Module):
    """Single Q-Former layer with self-attention, cross-attention, and FFN (Pre-LN)."""

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        dropout: float = 0.0,
        mlp_ratio: float = 4.0,
        use_self_attn: bool = True,
        use_cross_attn: bool = True,
        use_mlp: bool = True,
        use_norm: bool = True,
        use_residual: bool = True,
    ):
        super().__init__()
        self.use_self_attn = use_self_attn
        self.use_cross_attn = use_cross_attn
        self.use_mlp = use_mlp
        self.use_norm = use_norm
        self.use_residual = use_residual

        if use_self_attn:
            self.self_attn = nn.MultiheadAttention(
                hidden_dim, num_heads, dropout=dropout, batch_first=True
            )
        if use_cross_attn:
            self.cross_attn = nn.MultiheadAttention(
                hidden_dim, num_heads, dropout=dropout, batch_first=True
            )
        if use_mlp:
            self.mlp = nn.Sequential(
                nn.Linear(hidden_dim, int(hidden_dim * mlp_ratio)),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(int(hidden_dim * mlp_ratio), hidden_dim),
                nn.Dropout(dropout),
            )
        if use_norm:
            self.norm1 = nn.LayerNorm(hidden_dim)
            self.norm2 = nn.LayerNorm(hidden_dim)
            self.norm3 = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        queries: torch.Tensor,
        context: torch.Tensor,
        context_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            queries: (B, K, D) learnable query tokens
            context: (B, L, D) context features (e.g., VLM hidden state)
            context_mask: (B, L) attention mask where 1=valid, 0=pad
        Returns:
            queries: (B, K, D) updated query tokens
        """
        if self.use_self_attn:
            q_norm = self.norm1(queries) if self.use_norm else queries
            attn_out, _ = self.self_attn(q_norm, q_norm, q_norm)
            queries = queries + attn_out if self.use_residual else attn_out

        if self.use_cross_attn:
            q_norm = self.norm2(queries) if self.use_norm else queries
            key_padding_mask = (context_mask == 0) if context_mask is not None else None
            attn_out, _ = self.cross_attn(
                q_norm, context, context, key_padding_mask=key_padding_mask
            )
            queries = queries + attn_out if self.use_residual else attn_out

        if self.use_mlp:
            q_norm = self.norm3(queries) if self.use_norm else queries
            mlp_out = self.mlp(q_norm)
            queries = queries + mlp_out if self.use_residual else mlp_out

        return queries


class QFormer(nn.Module):
    """Q-Former with learnable query tokens and stacked cross-attn layers."""

    def __init__(
        self,
        num_queries: int,
        hidden_dim: int,
        num_layers: int,
        num_heads: int,
        dropout: float = 0.0,
        mlp_ratio: float = 4.0,
        use_self_attn: bool = True,
        use_cross_attn: bool = True,
        use_mlp: bool = True,
        use_norm: bool = True,
        use_residual: bool = True,
    ):
        super().__init__()
        self.num_queries = num_queries
        self.hidden_dim = hidden_dim
        self.query_tokens = nn.Parameter(torch.randn(num_queries, hidden_dim) * 0.02)
        self.layers = nn.ModuleList(
            [
                QFormerLayer(
                    hidden_dim=hidden_dim,
                    num_heads=num_heads,
                    dropout=dropout,
                    mlp_ratio=mlp_ratio,
                    use_self_attn=use_self_attn,
                    use_cross_attn=use_cross_attn,
                    use_mlp=use_mlp,
                    use_norm=use_norm,
                    use_residual=use_residual,
                )
                for _ in range(num_layers)
            ]
        )

    def forward(
        self, context: torch.Tensor, context_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Args:
            context: (B, L, D) VLM hidden state
            context_mask: (B, L) attention mask where 1=valid, 0=pad
        Returns:
            queries: (B, K, D) extracted action-discriminative queries
        """
        B = context.shape[0]
        queries = self.query_tokens.unsqueeze(0).expand(B, -1, -1)
        for layer in self.layers:
            queries = layer(queries, context, context_mask)
        return queries


class DiscreteActionHead(nn.Module):
    """Conditional Attention Pooling Head for Coarse-to-Fine action prediction.

    For each (level, prev_action_center) condition, generates a query vector that
    pools the QFormer queries via dot-product attention, then concatenates the
    pooled feature with the condition vector and passes through an MLP to predict
    bin logits.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_classes: int,
        num_levels: int = 3,
        dropout: float = 0.1,
        level_embed_dim: int = 32,
        prev_action_dim: int = 32,
    ):
        super().__init__()
        self.level_embed_dim = level_embed_dim
        self.prev_action_dim = prev_action_dim
        self.level_embedding = nn.Embedding(num_levels, level_embed_dim)
        self.prev_action_proj = nn.Linear(1, prev_action_dim)

        condition_dim = level_embed_dim + prev_action_dim
        self.condition_to_query = nn.Sequential(
            nn.Linear(condition_dim, input_dim),
            nn.LayerNorm(input_dim),
            nn.Tanh(),
        )

        final_input_dim = input_dim + condition_dim
        self.mlp = nn.Sequential(
            nn.Linear(final_input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_classes),
        )

    def forward(
        self,
        qformer_output: torch.Tensor,
        level_idx: Optional[torch.Tensor] = None,
        prev_action_center: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            qformer_output: (B, K, D)
            level_idx: (B,) long tensor or int. None => Level 0 (native discrete default).
            prev_action_center: (B, 1) tensor. None => 0 (native discrete default).
        Returns:
            logits: (B, output_classes)
        """
        B, K, D = qformer_output.shape
        device = qformer_output.device

        if level_idx is None:
            level_idx = torch.zeros((B,), dtype=torch.long, device=device)
        elif isinstance(level_idx, int):
            level_idx = torch.full((B,), level_idx, dtype=torch.long, device=device)

        if prev_action_center is None:
            prev_action_center = torch.zeros((B, 1), dtype=qformer_output.dtype, device=device)

        lvl_emb = self.level_embedding(level_idx)
        prev_act_emb = self.prev_action_proj(prev_action_center)
        condition_feat = torch.cat([lvl_emb, prev_act_emb], dim=-1)

        # Cast to QFormer feature dtype for mixed precision compatibility.
        query_vector = self.condition_to_query(condition_feat).unsqueeze(1).to(qformer_output.dtype)
        condition_feat = condition_feat.to(qformer_output.dtype)

        attn_scores = (qformer_output * query_vector).sum(dim=-1, keepdim=True)
        attn_weights = F.softmax(attn_scores, dim=1)
        pooled_feat = (qformer_output * attn_weights).sum(dim=1)

        combined_features = torch.cat([pooled_feat, condition_feat], dim=-1)
        logits = self.mlp(combined_features)
        return logits


def compute_ctf_discrete_loss(
    qformer_y_pred: torch.Tensor,
    actions: torch.Tensor,
    discrete_heads: nn.ModuleList,
    is_dim_discrete: list,
    per_step_action_min: list,
    per_step_action_max: list,
    action_horizon: int,
    ctf_num_levels: int,
    ctf_num_bins: int,
) -> torch.Tensor:
    """Compute the CTF discrete action loss.

    Args:
        qformer_y_pred: (B, K, D) QFormer output
        actions: (B, T, action_dim) ground-truth normalized actions in [-1, 1]
        discrete_heads: ModuleList of DiscreteActionHead, one per (used) action dim
        is_dim_discrete: list[bool] of length len(discrete_heads); True = native discrete
        per_step_action_min: list[float] per-step min (typically -1 per dim)
        per_step_action_max: list[float] per-step max (typically  1 per dim)
        action_horizon: aggregation horizon (e.g., 16)
        ctf_num_levels: number of zoom levels for continuous CTF
        ctf_num_bins: number of bins per level
    Returns:
        ctf_loss: scalar loss (mean over all heads × levels)
    """
    B = actions.shape[0]
    device = actions.device
    horizon = action_horizon

    losses = []
    for dim_idx, head in enumerate(discrete_heads):
        if is_dim_discrete[dim_idx]:
            # Native discrete (e.g. gripper). Majority vote over horizon.
            logits = head(qformer_y_pred)
            raw_vals = actions[:, :, dim_idx].long()
            target = torch.mode(raw_vals, dim=1).values
            num_classes = logits.shape[-1]
            target = torch.clamp(target, 0, num_classes - 1)
            d_loss = F.cross_entropy(logits, target)
            losses.append(d_loss)
            continue

        # Continuous: Coarse-to-Fine zoom-in.
        target_val = actions[:, :, dim_idx].sum(dim=1)  # (B,) aggregated over horizon

        # Aggregated range = per_step_min/max * horizon.
        cmin = per_step_action_min[dim_idx] * horizon if dim_idx < len(per_step_action_min) else -1.0 * horizon
        cmax = per_step_action_max[dim_idx] * horizon if dim_idx < len(per_step_action_max) else 1.0 * horizon
        curr_min = torch.full((B,), cmin, device=device, dtype=actions.dtype)
        curr_max = torch.full((B,), cmax, device=device, dtype=actions.dtype)

        prev_action_center = torch.zeros((B, 1), device=device, dtype=actions.dtype)

        for lvl in range(ctf_num_levels):
            curr_range = curr_max - curr_min
            norm_val = (target_val - curr_min) / (curr_range + 1e-6)
            norm_val = torch.clamp(norm_val, 0.0, 1.0)
            target_bin = (norm_val * ctf_num_bins).long()
            target_bin = torch.clamp(target_bin, 0, ctf_num_bins - 1)

            logits = head(qformer_y_pred, level_idx=lvl, prev_action_center=prev_action_center)
            lvl_loss = F.cross_entropy(logits, target_bin)
            losses.append(lvl_loss)

            if lvl < ctf_num_levels - 1:
                bin_width = curr_range / ctf_num_bins
                bin_start = curr_min + (target_bin.to(curr_min.dtype) * bin_width)
                bin_center_phys = bin_start + (bin_width / 2.0)
                prev_action_center = bin_center_phys.unsqueeze(1)
                curr_min = bin_start
                curr_max = bin_start + bin_width

    if not losses:
        return torch.zeros((), device=device, dtype=qformer_y_pred.dtype)
    return torch.stack(losses).mean()


def compute_ctf_discrete_loss_per_embodiment(
    qformer_y_pred: torch.Tensor,
    actions: torch.Tensor,
    embodiment_id: torch.Tensor,
    per_emb_discrete_heads: nn.ModuleDict,
    per_emb_head_key: dict,
    per_emb_is_dim_discrete: dict,
    per_emb_action_dim: dict,
    per_emb_per_step_min: dict,
    per_emb_per_step_max: dict,
    action_horizon: int,
    ctf_num_levels: int,
    ctf_num_bins: int,
    zero_touch_unused: bool = False,
) -> torch.Tensor:
    """Per-embodiment variant of compute_ctf_discrete_loss.

    Groups samples by embodiment_id and dispatches each group to its
    matching head set (looked up via per_emb_head_key → ModuleDict). The
    per-dim Coarse-to-Fine loop is identical to the legacy function above;
    it is duplicated rather than refactored so the legacy function stays
    byte-for-byte unchanged (and any behaviour change between the two
    paths is intentional, not an artifact of a shared helper).

    Args:
        qformer_y_pred: (B, K, D) QFormer output
        actions: (B, T, max_action_dim) ground-truth normalized actions.
            Each embodiment's first ``per_emb_action_dim[emb_id]`` slots
            are the valid action; trailing dims are padding (ignored).
        embodiment_id: (B,) long tensor; per-sample embodiment id.
        per_emb_discrete_heads: ``nn.ModuleDict`` keyed by either the
            canonical "eef_shared" or ``str(emb_id)``.
        per_emb_head_key: ``{emb_id (int) -> ModuleDict key (str)}``.
        per_emb_is_dim_discrete: ``{emb_id -> list[bool]}``.
        per_emb_action_dim: ``{emb_id -> int}``.
        per_emb_per_step_min/max: ``{emb_id -> list[float]}``.
        action_horizon, ctf_num_levels, ctf_num_bins: same as legacy.

    Returns:
        ctf_loss: scalar, sample-weighted mean across embodiment groups.
    """
    device = actions.device
    horizon = action_horizon

    if embodiment_id is None:
        raise ValueError(
            "compute_ctf_discrete_loss_per_embodiment requires embodiment_id "
            "tensor; got None. Check that processing_rldx.py is wiring "
            "embodiment_id into the batch."
        )

    if embodiment_id.dim() > 1:
        emb_flat = embodiment_id.view(-1)
    else:
        emb_flat = embodiment_id

    unique_emb_ids = torch.unique(emb_flat).tolist()

    per_group_losses = []
    per_group_weights = []
    touched_keys: set = set()

    for emb_id in unique_emb_ids:
        emb_id = int(emb_id)
        if emb_id not in per_emb_action_dim:
            # Unknown embodiment in this batch: skip (e.g. when
            # general_embodiment_train_ratio stochastically overrides into
            # an embodiment whose head wasn't built).
            continue

        mask = emb_flat == emb_id
        idx = mask.nonzero(as_tuple=True)[0]
        n = int(idx.numel())
        if n == 0:
            continue

        a_dim = int(per_emb_action_dim[emb_id])
        sub_q = qformer_y_pred[idx]
        sub_a = actions[idx, :, :a_dim]

        head_key = per_emb_head_key[emb_id]
        touched_keys.add(head_key)
        heads = per_emb_discrete_heads[head_key]
        is_dim_discrete = per_emb_is_dim_discrete[emb_id]
        p_min = per_emb_per_step_min[emb_id]
        p_max = per_emb_per_step_max[emb_id]

        # ── inner loop: identical math to compute_ctf_discrete_loss ──
        sub_losses = []
        for dim_idx, head in enumerate(heads):
            if is_dim_discrete[dim_idx]:
                logits = head(sub_q)
                raw_vals = sub_a[:, :, dim_idx].long()
                target = torch.mode(raw_vals, dim=1).values
                num_classes = logits.shape[-1]
                target = torch.clamp(target, 0, num_classes - 1)
                d_loss = F.cross_entropy(logits, target)
                sub_losses.append(d_loss)
                continue

            target_val = sub_a[:, :, dim_idx].sum(dim=1)
            cmin = (
                p_min[dim_idx] * horizon if dim_idx < len(p_min) else -1.0 * horizon
            )
            cmax = (
                p_max[dim_idx] * horizon if dim_idx < len(p_max) else 1.0 * horizon
            )
            curr_min = torch.full((n,), cmin, device=device, dtype=sub_a.dtype)
            curr_max = torch.full((n,), cmax, device=device, dtype=sub_a.dtype)
            prev_action_center = torch.zeros((n, 1), device=device, dtype=sub_a.dtype)

            for lvl in range(ctf_num_levels):
                curr_range = curr_max - curr_min
                norm_val = (target_val - curr_min) / (curr_range + 1e-6)
                norm_val = torch.clamp(norm_val, 0.0, 1.0)
                target_bin = (norm_val * ctf_num_bins).long()
                target_bin = torch.clamp(target_bin, 0, ctf_num_bins - 1)

                logits = head(sub_q, level_idx=lvl, prev_action_center=prev_action_center)
                lvl_loss = F.cross_entropy(logits, target_bin)
                sub_losses.append(lvl_loss)

                if lvl < ctf_num_levels - 1:
                    bin_width = curr_range / ctf_num_bins
                    bin_start = curr_min + (target_bin.to(curr_min.dtype) * bin_width)
                    bin_center_phys = bin_start + (bin_width / 2.0)
                    prev_action_center = bin_center_phys.unsqueeze(1)
                    curr_min = bin_start
                    curr_max = bin_start + bin_width

        if sub_losses:
            per_group_losses.append(torch.stack(sub_losses).mean())
            per_group_weights.append(float(n))

    # ── Zero-touch unused head sets so DDP find_unused_parameters=False ──
    # is happy. Runs a *zero-weighted* forward through every head in every
    # ModuleDict key that this batch did not visit. Each call is on a 1-
    # sample slice of qformer_y_pred so cost is negligible; multiplying by
    # 0.0 preserves the autograd graph (and thus a 0-tensor .grad on every
    # param) without changing the optimization signal.
    zero_touch_term = None
    if zero_touch_unused and qformer_y_pred.shape[0] > 0:
        dummy_q = qformer_y_pred[:1]  # (1, K, D)
        for key, head_list in per_emb_discrete_heads.items():
            if key in touched_keys:
                continue
            for head in head_list:
                logits = head(dummy_q)
                contrib = logits.sum() * 0.0
                zero_touch_term = (
                    contrib if zero_touch_term is None else zero_touch_term + contrib
                )

    if not per_group_losses:
        if zero_touch_term is not None:
            return zero_touch_term
        return torch.zeros((), device=device, dtype=qformer_y_pred.dtype)

    weights = torch.tensor(per_group_weights, device=device, dtype=qformer_y_pred.dtype)
    weights = weights / weights.sum()
    stacked = torch.stack(per_group_losses)
    total = (stacked * weights).sum()
    if zero_touch_term is not None:
        total = total + zero_touch_term
    return total
