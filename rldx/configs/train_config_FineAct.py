"""TrainConfigFineAct: extension of TrainConfig with FineAct two-stage training flags."""

from dataclasses import dataclass, field
from typing import List, Optional

from rldx.configs.train_config import TrainConfig


@dataclass
class TrainConfigFineAct(TrainConfig):
    """TrainConfig + FineAct-specific CLI knobs.

    The training stage selects the model topology / loss recipe:
      stage1: train QFormer + Discrete CTF heads + action model.
              VLM is truncated to the boundary layer and fully frozen
              (replaces the originally-trainable top layers).
      stage2: load fresh PT VLA, append learnable extra tokens to the SA
              stream, align them with the FROZEN Stage-1 QFormer at 3/4
              MSAT depth.
    """

    # ── Stage / loading ─────────────────────────────────────────────────
    training_stage: str = "stage1"
    """FineAct training stage: 'stage1' or 'stage2'."""

    qformer_ckpt_path: Optional[str] = None
    """Path to a Stage 1 RLDX-FineAct checkpoint. Required for stage2 — only the
    qformer.* keys are loaded; everything else is taken from --base-model-path."""

    # ── QFormer architecture (matches reference recipe) ─────────────────
    num_qformer_queries: int = 64
    qformer_num_layers: int = 4
    qformer_num_heads: int = 8
    qformer_dropout: float = 0.0
    qformer_mlp_ratio: float = 4.0

    qformer_align_block_idx: int = 9
    """1-indexed MSAT all_hidden index at which to extract learnable-token
    hidden states for alignment (default 9 = 3/4 of 12 blocks: 4 double + 8 single)."""

    qformer_exclude_cog_tokens: bool = False
    """If True, strip the trailing ``n_cog_tokens`` positions from the LLM hidden
    state before feeding it to the QFormer (both Stage 1 full-context input and
    Stage 2 intermediate-context target)."""

    qformer_loss_lambda: float = 0.2
    """Weight on the cosine-similarity alignment loss in Stage 2."""

    stage2_train_qformer_with_ctf: bool = False
    """Stage 2 only. If True, unfreeze the QFormer and train it with the Stage-1
    discrete (CTF) heads loaded from --qformer-ckpt-path. The QFormer output is
    still used as the alignment target for the MSAT reasoning tokens but with
    the gradient detached, so QFormer params receive gradient ONLY from the CTF
    loss. Discrete heads are trainable and co-adapt with the QFormer."""

    stage2_ctf_loss_weight: float = 1.0
    """Stage 2 CTF loss weight (only used when stage2_train_qformer_with_ctf=True)."""

    # ── Coarse-to-Fine discrete heads (Stage 1 only) ───────────────────
    ctf_num_levels: int = 3
    ctf_num_bins: int = 8
    ctf_action_dim: int = 29
    """Number of valid action dims to apply CTF supervision over (gr1 = 29)."""
    ctf_head_hidden_ratio: float = 4.0
    ctf_discrete_action_indices: List[int] = field(default_factory=list)
    ctf_per_step_action_min: Optional[List[float]] = None
    ctf_per_step_action_max: Optional[List[float]] = None

    # ── Per-embodiment discrete heads (opt-in; off by default) ─────────
    # Both flags default False → existing single-embodiment CTF head path
    # stays byte-for-byte identical. Enable together when training on a
    # heterogeneous --pt-dataset-mix (e.g. g0_pretrain_v1) where different
    # embodiments have different per-step action_dim.
    per_embodiment_discrete_specs: bool = False
    """If True, build one DiscreteActionHead set per embodiment_id (sized to
    that embodiment's action_dim, with its own discrete_indices + per-step
    min/max read from each dataset's meta/modality.json). Forward groups
    samples by embodiment_id and dispatches to the matching head set."""

    merge_eef_discrete_heads: bool = False
    """Only meaningful with per_embodiment_discrete_specs=True. If True, all
    EEF-shaped embodiments (action_dim == 7, i.e. eef_pos[3] + eef_rot[3] +
    gripper_close[1]) share a single canonical head set named "eef_shared";
    non-EEF embodiments each get their own set keyed by str(emb_id)."""

    ctf_force_all_continuous: bool = False
    """Only meaningful with per_embodiment_discrete_specs=True. If True, the
    spec builder ignores each dataset's modality.json native-discrete flags
    and forces every action dim through the continuous Coarse-to-Fine head
    path, with per_step_min/max overridden to [-1, 1]. Use this when the
    data pipeline already normalises ALL action dims (including gripper) to
    [-1, 1], so binary cross-entropy on the "native discrete" gripper dim
    is no longer meaningful and would otherwise waste half the CTF bins
    (modality.json typically records gripper range as [0, 1])."""

    zero_touch_unused_discrete_heads: bool = False
    """Only meaningful with per_embodiment_discrete_specs=True. DDP with
    ``ddp_find_unused_parameters=False`` (the default in experiment.py)
    errors when any param's grad is unset after backward. With per-
    embodiment heads, only the head sets matching the batch's
    embodiment_ids receive gradient — the rest stay untouched and trigger
    the error. When this flag is True, the loss function performs a zero-
    weight forward (logits * 0.0) through every untouched head's ModuleList
    so that all per-embodiment head params receive a zero gradient on every
    step, satisfying DDP. Adds a small overhead (forward through unused
    heads with batch=1) but avoids switching DDP to
    find_unused_parameters=True (which is global and slows the whole step)."""

    # ── Stage 1 loss weights ───────────────────────────────────────────
    fineact_action_loss_weight: float = 1.0
    fineact_ctf_loss_weight: float = 1.0
