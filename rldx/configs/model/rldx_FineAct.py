"""RLDXFineActConfig: extension of RLDXConfig for the two-stage FineAct training.

Stage 1 (action_aware_pretraining):
    Truncate the LLM to layer (select_layer - tune_top_llm_layers) so the
    QFormer replaces the originally-trainable top-N layers. The QFormer takes
    the full hidden state at that layer as cross-attention context and outputs
    n_cog_tokens reasoning queries. These queries (a) feed the action model
    in place of the cog-only tokens, and (b) drive per-dim Coarse-to-Fine
    discrete classification heads.

Stage 2 (policy_finetuning):
    Load a fresh PT VLA model (full LLM with top-N trainable as usual). Append
    n_cog_tokens learnable tokens between the state and noised-action tokens
    in the SA stream, run the full MSAT, extract those token positions at the
    3/4-depth block, project them, and align to the (frozen) Stage-1 QFormer
    output via cosine-similarity loss.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from rldx.configs.model.rldx import RLDXConfig

from . import register_model_config


@dataclass
class RLDXFineActConfig(RLDXConfig):
    """RLDXConfig with FineAct two-stage training fields."""

    model_type: str = "RLDX-1-FineAct"

    # FineAct training stage: "stage1" or "stage2".
    training_stage: str = "stage1"

    # ── QFormer (action encoder) ─────────────────────────────────────────
    # num_qformer_queries == n_cog_tokens by convention; default to 64.
    num_qformer_queries: int = 64
    qformer_num_layers: int = 4
    qformer_num_heads: int = 8
    qformer_dropout: float = 0.0
    qformer_mlp_ratio: float = 4.0
    qformer_use_self_attn: bool = True
    qformer_use_cross_attn: bool = True
    qformer_use_mlp: bool = True
    qformer_use_norm: bool = True
    qformer_use_residual: bool = True

    # If True, drop the trailing ``n_cog_tokens`` positions from the hidden
    # state before feeding it to the QFormer as cross-attention context.
    # The cog tokens are always appended at the end of the LLM sequence
    # (see adapter_FineAct.py line ~203), so this is a simple suffix slice.
    # Affects both Stage 1 (full hidden state at boundary) and Stage 2
    # (intermediate_features at boundary) QFormer inputs.
    qformer_exclude_cog_tokens: bool = False

    # MSAT block index (1-indexed in all_hidden tracking) at which to align
    # learnable-token hidden states with the QFormer output. Default 9 = 3/4
    # of the standard 12-block MSAT (4 double + 8 single).
    qformer_align_block_idx: int = 9

    # Weight on the cosine-similarity alignment loss in Stage 2.
    qformer_loss_lambda: float = 0.2

    # Stage 2 only: path to a Stage 1 checkpoint to load the QFormer weights from
    # (frozen). When None and training_stage=="stage2", QFormer is randomly
    # initialized — only intended for ablation runs.
    qformer_ckpt_path: Optional[str] = None

    # Stage 2 only: when True, unfreeze the QFormer and continue training it via
    # the Stage-1 discrete (CTF) heads. The QFormer output is still used as the
    # alignment target for the MSAT reasoning tokens, but with the gradient
    # detached so that QFormer parameters are updated ONLY through the discrete
    # head CTF loss. The discrete heads are built in Stage 2 and their weights
    # are loaded from the same Stage-1 checkpoint as the QFormer; they remain
    # trainable and co-adapt with the QFormer.
    stage2_train_qformer_with_ctf: bool = False
    # CTF loss weight applied in Stage 2 when stage2_train_qformer_with_ctf is True.
    stage2_ctf_loss_weight: float = 1.0

    # ── Coarse-to-Fine discrete heads (Stage 1 only) ──────────────────────
    ctf_num_levels: int = 3
    ctf_num_bins: int = 8
    # Active action dim used by the discrete heads. For gr1 = 29
    # (left_arm 7 + left_hand 6 + right_arm 7 + right_hand 6 + waist 3).
    ctf_action_dim: int = 29
    # Hidden size of the per-head MLP (= backbone_embedding_dim *
    # ctf_head_hidden_ratio).
    ctf_head_hidden_ratio: float = 4.0
    # Native-discrete dim indices (e.g. gripper). Empty for gr1.
    ctf_discrete_action_indices: List[int] = field(default_factory=list)
    # Per-step normalized action range (defaults to [-1, 1] per dim, matching
    # the q01/q99 normalization). Aggregated range for CTF is min*horizon,
    # max*horizon. List length must equal ctf_action_dim.
    ctf_per_step_action_min: Optional[List[float]] = None
    ctf_per_step_action_max: Optional[List[float]] = None

    # ── Per-embodiment discrete heads (opt-in; off by default) ───────────
    # Both flags default False → existing single-embodiment CTF path stays
    # byte-for-byte identical. See train_config_FineAct.py for full docs.
    per_embodiment_discrete_specs: bool = False
    merge_eef_discrete_heads: bool = False
    # When per_embodiment_discrete_specs=True, populated by the launcher
    # (launch_train_FineAct.py) from each dataset's meta/modality.json:
    # {emb_id (int): {"action_dim": int,
    #                  "discrete_indices": List[int],
    #                  "per_step_min": List[float],
    #                  "per_step_max": List[float]}}
    per_embodiment_discrete_specs_dict: Optional[Dict[int, Dict[str, Any]]] = None
    # Zero-touch DDP fix: run a 0.0-weighted forward through every per-emb
    # head set that the current batch did NOT touch, so DDP (with
    # find_unused_parameters=False) doesn't error on missing grads. Only
    # consulted when per_embodiment_discrete_specs=True.
    zero_touch_unused_discrete_heads: bool = False

    # ── Backbone wiring ──────────────────────────────────────────────────
    # Stage 1: select_layer is overridden to (RLDXConfig.select_layer -
    # tune_top_llm_layers) at model build time so the LLM is truncated.
    # Stage 2: the QFormer reads the SAME boundary's hidden state from the
    # full LLM. This is hidden_states[select_layer - tune_top_llm_layers + 1]
    # in the HF returned tuple (= output of layer index select_layer -
    # tune_top_llm_layers - 1, i.e. the last frozen layer).
    # We compute it dynamically from the active config.

    # Loss weights (Stage 1).
    fineact_action_loss_weight: float = 1.0
    fineact_ctf_loss_weight: float = 1.0

    # Mirror RLDXConfig.__init__ so the @dataclass decorator does NOT auto-
    # generate an __init__ that skips PretrainedConfig.__init__. Without this,
    # `_attn_implementation_internal` is never set and the strict
    # RLDXConfig.__getattr__ raises on `self.config._attn_implementation`
    # during PreTrainedModel.__init__.
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        for key, value in kwargs.items():
            setattr(self, key, value)
        self._fill_missing_defaults()


register_model_config("RLDX-1-FineAct", RLDXFineActConfig)
