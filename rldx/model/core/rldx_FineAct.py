"""RLDX-FineAct: two-stage VLA training that adds a Coarse-to-Fine action-encoder
(QFormer) on top of the standard RLDX backbone+action model.

Stage 1 (action_aware_pretraining):
    - Truncate the LLM at the boundary between frozen and (originally)
      trainable layers (e.g. 18 - tune_top_llm_layers=4 = 14 layers kept).
    - The QFormer cross-attends to the FULL hidden state at the last kept
      layer and produces num_qformer_queries action-discriminative tokens.
    - Those tokens (a) feed the action model in place of the cog-only
      features, and (b) drive per-action-dim Coarse-to-Fine discrete heads.
    - Loss = flow-matching action loss + CTF discrete loss.

Stage 2 (policy_finetuning):
    - Load a fresh PT VLA model (full LLM with top-N trainable as usual).
    - Append num_qformer_queries learnable tokens between state_features and
      action_features in the MSAT SA-stream.
    - Run MSAT (FineAct variant, tracks all block hidden states).
    - At qformer_align_block_idx (3/4 depth), pull the learnable-token
      hidden states, project, and align with the FROZEN Stage-1 QFormer's
      output (cosine similarity, weight qformer_loss_lambda).
    - Loss = flow-matching action loss + qformer_loss_lambda * alignment loss.

At inference time only Stage 2 is exercised; the QFormer is not run because
the user only needs the learnable tokens to pass through MSAT.
"""

from typing import Dict, List, Optional, Tuple

import torch
from torch import nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel, PreTrainedModel
from transformers.feature_extraction_utils import BatchFeature
import tree

from rldx.configs.model.rldx_FineAct import RLDXFineActConfig
from rldx.model.core.rldx import RLDXActionModel
from rldx.model.modules.action_model.msat_FineAct import MSATFineAct
from rldx.model.modules.backbone.adapter_FineAct import VTCQwen3VLBackboneFineAct
from rldx.model.modules.qformer_FineAct import (
    DiscreteActionHead,
    QFormer,
    compute_ctf_discrete_loss,
    compute_ctf_discrete_loss_per_embodiment,
)
from rldx.utils.dist import rank_zero_print as _print


class RLDXFineActActionModel(RLDXActionModel):
    """RLDXActionModel variant: swaps MSAT for MSATFineAct and (Stage 2 only)
    adds learnable reasoning tokens + alignment projector.

    The base class builds ``self.model`` as MSAT inside ``__init__``. We post-
    construct override it with MSATFineAct sharing the SAME diffusion_model_cfg,
    then load the base-class state_dict so weights are preserved when the
    parent class is later swapped (relevant for pretrained-VLA loading).
    """

    def __init__(self, config: RLDXFineActConfig):
        super().__init__(config)

        # Replace MSAT with MSATFineAct (same kwargs). The original ``self.model``
        # was just initialized; we copy its state_dict into the replacement so
        # downstream from-scratch random init is preserved (and later
        # checkpoint loading via state_dict matches by key).
        old_msat_state = self.model.state_dict()
        diffusion_cfg = dict(config.diffusion_model_cfg)
        diffusion_cfg["use_physics"] = getattr(config, "use_physics", False)
        diffusion_cfg["physics_dim"] = getattr(config, "physics_dim", 0)
        self.model = MSATFineAct(**diffusion_cfg)
        self.model.load_state_dict(old_msat_state, strict=True)

        # Re-apply trainable bookkeeping — the parent already called
        # set_trainable_parameters on the original MSAT, but we just swapped
        # self.model out, so the new module is at default requires_grad=True.
        self.set_trainable_parameters(
            config.tune_projector, config.tune_diffusion_model, config.tune_vlln
        )

        self.training_stage = config.training_stage
        self.num_reasoning_tokens = config.num_qformer_queries

        # Stage 2 only: learnable extra tokens on the SA stream + alignment projector.
        if self.training_stage == "stage2":
            self.reasoning_tokens = nn.Embedding(
                self.num_reasoning_tokens, self.input_embedding_dim
            )
            nn.init.normal_(self.reasoning_tokens.weight, mean=0.0, std=0.02)

            # Project MSAT-domain hidden state to QFormer (= backbone) hidden dim.
            sa_dim = self.input_embedding_dim
            self.alignment_projector = nn.Sequential(
                nn.Linear(sa_dim, config.backbone_embedding_dim),
                nn.SiLU(),
                nn.Linear(config.backbone_embedding_dim, config.backbone_embedding_dim),
                nn.SiLU(),
                nn.Linear(config.backbone_embedding_dim, config.backbone_embedding_dim),
            )
            _print(
                f"[FineAct ActionModel] Stage 2 init: {self.num_reasoning_tokens} learnable "
                f"reasoning tokens (input_embedding_dim={sa_dim} -> backbone_embedding_dim="
                f"{config.backbone_embedding_dim})"
            )
        else:
            self.reasoning_tokens = None
            self.alignment_projector = None

        # The align block index is 1-indexed in all_hidden (where index 0 is
        # the initial state before any block).
        self.qformer_align_block_idx = config.qformer_align_block_idx
        self.qformer_loss_lambda = config.qformer_loss_lambda

    # ── Stage-aware forward ─────────────────────────────────────────────
    def forward(
        self,
        backbone_output: BatchFeature,
        action_input: BatchFeature,
        qformer_target: Optional[torch.Tensor] = None,
    ) -> BatchFeature:
        """Stage-aware forward.

        Args:
            backbone_output: must contain ``backbone_features`` (and
                ``backbone_attention_mask``). For Stage 1 these are the
                QFormer queries (num_qformer_queries × D). For Stage 2 they
                are the standard cog-only tokens.
            action_input: standard action input (state, action, embodiment_id, action_mask).
            qformer_target: Stage 2 only. (B, K, D) frozen QFormer queries
                used as the alignment target. None disables the alignment loss.
        """
        if self.training_stage == "stage2" and self.reasoning_tokens is not None:
            return self._forward_stage2(backbone_output, action_input, qformer_target)
        # Stage 1 / inference / fallback: use the standard parent forward.
        return super().forward(backbone_output, action_input)

    def _forward_stage2(
        self,
        backbone_output: BatchFeature,
        action_input: BatchFeature,
        qformer_target: Optional[torch.Tensor],
    ) -> BatchFeature:
        from rldx.model.modules.action_model.rtc import (
            build_noisy_trajectory_rtc,
            build_per_token_time,
            sample_training_prefix,
        )

        self.set_frozen_modules_to_eval_mode()
        backbone_output = self.process_backbone_output(backbone_output)

        vl_embeds = backbone_output.backbone_features
        device = vl_embeds.device
        embodiment_id = action_input.embodiment_id

        state_features = self.state_encoder(action_input.state, embodiment_id)

        # State dropout / noise (mirrors parent).
        if self.state_dropout_prob > 0:
            do_dropout = (
                torch.rand(state_features.shape[0], device=state_features.device)
                < self.state_dropout_prob
            )
            do_dropout = do_dropout[:, None, None].to(dtype=state_features.dtype)
            state_features = state_features * (1 - do_dropout) + self.mask_token * do_dropout
        if self.training and self.state_additive_noise_scale > 0:
            noise_state = torch.randn_like(state_features) * self.state_additive_noise_scale
            state_features = state_features + noise_state

        # Noised action trajectory.
        actions = action_input.action
        batch_size = actions.shape[0]
        noise = torch.randn(actions.shape, device=actions.device, dtype=actions.dtype)
        t_raw = self.sample_time(batch_size, device=actions.device, dtype=actions.dtype)

        if self.training and self._rtc.enabled_training():
            prefix_mask = sample_training_prefix(
                batch_size,
                self.action_horizon,
                self._rtc.training_max_delay,
                device=actions.device,
            )
            t_tok = build_per_token_time(t_raw, prefix_mask)
            noisy_trajectory = build_noisy_trajectory_rtc(actions, noise, t_tok)
        else:
            prefix_mask = None
            t_tok = t_raw.unsqueeze(1).expand(-1, self.action_horizon).contiguous()
            t = t_raw[:, None, None]
            noisy_trajectory = (1 - t) * noise + t * actions

        velocity = actions - noise
        action_features = self.action_encoder(noisy_trajectory, t_tok, embodiment_id)

        if self.config.add_pos_embed:
            pos_ids = torch.arange(action_features.shape[1], dtype=torch.long, device=device)
            pos_embs = self.position_embedding(pos_ids).unsqueeze(0)
            action_features = action_features + pos_embs

        # ── Insert learnable reasoning tokens between state and action ───
        reasoning_tokens = (
            self.reasoning_tokens.weight.unsqueeze(0).expand(state_features.shape[0], -1, -1)
        ).to(action_features.dtype)
        sa_embs = torch.cat((state_features, reasoning_tokens, action_features), dim=1)

        encoder_attention_mask = backbone_output.get("backbone_attention_mask", None)
        if encoder_attention_mask is not None and encoder_attention_mask.all():
            encoder_attention_mask = None

        physics_embs, physics_attn_mask, physics_velocity = self.physics.prepare_train(
            action_input, t_raw
        )

        msat_out, all_hidden = self.model(
            hidden_states=sa_embs,
            encoder_hidden_states=vl_embeds,
            timestep=t_raw,
            return_all_hidden_states=True,
            encoder_attention_mask=encoder_attention_mask,
            physics_embs=physics_embs,
            physics_attention_mask=physics_attn_mask,
        )

        if isinstance(msat_out, dict):
            action_model_output = msat_out["action"]
            physics_model_output = msat_out["physics"]
        else:
            action_model_output = msat_out
            physics_model_output = None

        pred = self.action_decoder(action_model_output, embodiment_id)
        pred_actions = pred[:, -actions.shape[1] :]

        action_mask = action_input.action_mask
        loss_mask = action_mask
        if prefix_mask is not None:
            postfix = (~prefix_mask).to(dtype=action_mask.dtype).unsqueeze(-1)
            loss_mask = action_mask * postfix
        action_loss = F.mse_loss(pred_actions, velocity, reduction="none") * loss_mask
        action_loss_scalar = action_loss.sum() / (loss_mask.sum() + 1e-6)

        results = {
            "loss": action_loss_scalar,
            "action_loss": action_loss,
            "action_mask": action_mask,
            "backbone_features": vl_embeds,
            "state_features": state_features,
        }

        # ── Alignment loss ──────────────────────────────────────────────
        if qformer_target is not None and 0 <= self.qformer_align_block_idx < len(all_hidden):
            n_reasoning = self.num_reasoning_tokens
            n_action = actions.shape[1]
            align_layer = all_hidden[self.qformer_align_block_idx]
            # Layout from the end is always [... | reasoning | action].
            reasoning_hidden = align_layer[:, -(n_reasoning + n_action) : -n_action, :]
            projected = self.alignment_projector(reasoning_hidden)
            cos = F.cosine_similarity(projected, qformer_target.to(projected.dtype), dim=-1)
            align_loss = (-cos).mean() * self.qformer_loss_lambda
            results["loss"] = results["loss"] + align_loss
            results["align_loss"] = align_loss
        else:
            results["align_loss"] = torch.zeros((), device=device, dtype=action_loss_scalar.dtype)

        # Physics loss (preserved).
        physics_loss = self.physics.compute_loss(
            physics_model_output, physics_velocity, action_mask, physics_attn_mask
        )
        if physics_loss is not None:
            results["loss"] = results["loss"] + self.physics.physics_loss_weight * physics_loss
            results["physics_loss"] = physics_loss

        return results

    # Inference path: use the parent ``get_action`` but make sure the SA stream
    # contains the learnable reasoning tokens. The base ``get_action`` builds
    # sa_embs as ``cat((state_features, action_features))`` directly inside
    # ``get_action_with_features``; rather than fork that method we override
    # the SA construction by intercepting via a small helper.
    def get_action_with_features(
        self,
        backbone_features: torch.Tensor,
        state_features: torch.Tensor,
        embodiment_id: torch.Tensor,
        backbone_output: BatchFeature,
        action_input: BatchFeature = None,
    ) -> BatchFeature:
        # Stage 1 inference is not supported (Stage 1 is a pretraining-only run).
        if self.training_stage == "stage2" and self.reasoning_tokens is not None:
            return self._get_action_stage2(
                backbone_features, state_features, embodiment_id, backbone_output, action_input
            )
        return super().get_action_with_features(
            backbone_features, state_features, embodiment_id, backbone_output, action_input
        )

    @torch.no_grad()
    def _get_action_stage2(
        self,
        backbone_features: torch.Tensor,
        state_features: torch.Tensor,
        embodiment_id: torch.Tensor,
        backbone_output: BatchFeature,
        action_input: BatchFeature,
    ) -> BatchFeature:
        """Inference forward with learnable reasoning tokens (no QFormer call).

        Mirrors ``RLDXActionModel.get_action_with_features`` but inserts the
        learnable reasoning tokens between state and action in the MSAT SA
        stream. RTC and physics paths are passed through but the alignment
        loss is not computed at inference.
        """
        vl_embeds = backbone_features
        batch_size = vl_embeds.shape[0]
        device = vl_embeds.device
        dtype = vl_embeds.dtype
        horizon = self.config.action_horizon

        phys_state = self.physics.prepare_inference(action_input, batch_size, device, dtype)

        actions = torch.randn(
            size=(batch_size, horizon, self.action_dim), dtype=dtype, device=device
        )

        if hasattr(self, "denoising_timesteps") and self.denoising_timesteps is not None:
            timesteps_list = list(self.denoising_timesteps) + [1.0]
        else:
            n = self.num_inference_timesteps
            timesteps_list = [t / float(n) for t in range(n)] + [1.0]

        encoder_attention_mask = backbone_output.get("backbone_attention_mask", None)
        if encoder_attention_mask is not None and encoder_attention_mask.all():
            encoder_attention_mask = None

        reasoning_tokens = (
            self.reasoning_tokens.weight.unsqueeze(0).expand(batch_size, -1, -1)
        ).to(dtype)

        for i in range(len(timesteps_list) - 1):
            t_cont = float(timesteps_list[i])
            dt = float(timesteps_list[i + 1] - timesteps_list[i])
            t_scalar = torch.full((batch_size,), t_cont, device=device, dtype=dtype)
            t_tok = t_scalar.unsqueeze(1).expand(-1, horizon).clone()
            af = self.action_encoder(actions, t_tok, embodiment_id)
            if self.config.add_pos_embed:
                pos_ids = torch.arange(af.shape[1], dtype=torch.long, device=device)
                af = af + self.position_embedding(pos_ids).unsqueeze(0)
            sa = torch.cat((state_features, reasoning_tokens, af), dim=1)
            phy_embs = self.physics.build_tokens(phys_state, t_scalar)
            mo = self.model(
                hidden_states=sa,
                encoder_hidden_states=vl_embeds,
                timestep=t_scalar,
                encoder_attention_mask=encoder_attention_mask,
                physics_embs=phy_embs,
                physics_attention_mask=phys_state.attn_mask,
            )
            ao = mo["action"] if isinstance(mo, dict) else mo
            pred_velocity = self.action_decoder(ao, embodiment_id)[:, -horizon:]
            actions = actions + dt * pred_velocity
            phys_state = self.physics.update_state(
                phys_state, mo if isinstance(mo, dict) else mo, dt
            )

        return BatchFeature(
            data={
                "action_pred": actions,
                "backbone_features": vl_embeds,
                "state_features": state_features,
            }
        )


class RLDXFineAct(PreTrainedModel):
    """Top-level FineAct model: backbone + QFormer + (Stage 1 CTF heads) + action model."""

    config_class = RLDXFineActConfig
    supports_gradient_checkpointing = True

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *model_args, **kwargs):
        # Mirror RLDX.from_pretrained: skip backbone download since checkpoint
        # carries full backbone weights.
        tlk = dict(kwargs.pop("transformers_loading_kwargs", None) or {})
        tlk.setdefault("skip_pretrained_weights", True)
        kwargs["transformers_loading_kwargs"] = tlk
        return super().from_pretrained(pretrained_model_name_or_path, *model_args, **kwargs)

    def __init__(
        self,
        config: RLDXFineActConfig,
        transformers_loading_kwargs: dict = {"trust_remote_code": True},
    ):
        super().__init__(config)
        self.config = config

        # Compute boundary index. For the full LLM with select_layer kept and
        # tune_top_llm_layers trainable, the last frozen layer is at index
        # (select_layer - tune_top_llm_layers - 1); its OUTPUT is at
        # outputs.hidden_states[select_layer - tune_top_llm_layers].
        full_select_layer = int(getattr(config, "select_layer", 18))
        n_top_trainable = int(getattr(config, "tune_top_llm_layers", 4))
        boundary_layer_idx = full_select_layer - n_top_trainable  # e.g. 14
        self._boundary_layer_idx = boundary_layer_idx
        _print(
            f"[FineAct] training_stage={config.training_stage}, "
            f"select_layer={full_select_layer}, tune_top_llm_layers={n_top_trainable}, "
            f"boundary_layer_idx={boundary_layer_idx}"
        )

        # ── Stage-specific backbone configuration ─────────────────────────
        if config.training_stage == "stage1":
            stage_select_layer = boundary_layer_idx
            stage_cog_mode = "full"
            stage_tune_top_llm_layers = 0
            intermediate_layer_index = boundary_layer_idx  # = same as last_hidden_state index
            expose_intermediate = False
        elif config.training_stage == "stage2":
            stage_select_layer = full_select_layer
            stage_cog_mode = "cog_only"
            stage_tune_top_llm_layers = n_top_trainable
            intermediate_layer_index = boundary_layer_idx
            expose_intermediate = True
        else:
            raise ValueError(
                f"Unknown training_stage={config.training_stage!r}; expected stage1 or stage2."
            )

        backbone_kwargs = {
            "use_cog_tokens": True,
            "cog_mode": stage_cog_mode,
            "n_cog_tokens": getattr(config, "n_cog_tokens", 64),
            "intermediate_layer_index": intermediate_layer_index,
            "expose_intermediate": expose_intermediate,
        }

        if getattr(config, "use_motion", False):
            backbone_kwargs["motion_config"] = {
                "use_motion": True,
                "motion_insert_layer": getattr(config, "motion_insert_layer", 9),
                "motion_d_hid": getattr(config, "motion_d_hid", 512),
                "motion_window": tuple(getattr(config, "motion_window", (5, 9, 9))),
                "motion_ext_chnls": tuple(getattr(config, "motion_ext_chnls", (256,))),
                "motion_int_chnls": tuple(
                    getattr(config, "motion_int_chnls", (256, 256, 512))
                ),
                "motion_corr_func": getattr(config, "motion_corr_func", "cosine"),
                "motion_n_encoders": getattr(config, "motion_n_encoders", 1),
                "motion_use_layerscale": getattr(config, "motion_use_layerscale", False),
                "motion_layerscale_init": getattr(config, "motion_layerscale_init", 1e-5),
                "motion_use_layernorm": getattr(config, "motion_use_layernorm", False),
                "motion_use_syncbn": getattr(config, "motion_use_syncbn", False),
                "motion_injection_point": getattr(
                    config, "motion_injection_point", "vision_encoder"
                ),
                "motion_pool_type": getattr(config, "motion_pool_type", "avg"),
                "motion_drop": getattr(config, "motion_drop", True),
                "motion_gradient_check": getattr(config, "motion_gradient_check", False),
            }

        if config.backbone_model_type != "vtc_qwen3_vl":
            raise ValueError(
                f"Unsupported backbone_model_type={config.backbone_model_type!r}; "
                "only 'vtc_qwen3_vl' is supported."
            )

        self.backbone = VTCQwen3VLBackboneFineAct(
            model_name=config.model_name,
            tune_llm=config.tune_llm,
            tune_visual=config.tune_visual,
            select_layer=stage_select_layer,
            reproject_vision=config.reproject_vision,
            use_flash_attention=config.use_flash_attention,
            load_bf16=config.load_bf16,
            tune_top_llm_layers=stage_tune_top_llm_layers,
            trainable_params_fp32=config.backbone_trainable_params_fp32,
            transformers_loading_kwargs=transformers_loading_kwargs,
            skip_pretrained_weights=transformers_loading_kwargs.pop("skip_pretrained_weights", False),
            **backbone_kwargs,
        )

        if getattr(config, "freeze_cog_tokens", False):
            if hasattr(self.backbone, "cog_emb"):
                self.backbone.cog_emb.requires_grad_(False)
                _print("[FineAct] freeze_cog_tokens: cog_emb frozen")

        # ── Action model (FineAct variant: stage-aware MSAT + reasoning tokens) ──
        self.action_model = RLDXFineActActionModel(config)

        # ── QFormer ─────────────────────────────────────────────────────
        self.qformer = QFormer(
            num_queries=config.num_qformer_queries,
            hidden_dim=config.backbone_embedding_dim,
            num_layers=config.qformer_num_layers,
            num_heads=config.qformer_num_heads,
            dropout=config.qformer_dropout,
            mlp_ratio=config.qformer_mlp_ratio,
            use_self_attn=config.qformer_use_self_attn,
            use_cross_attn=config.qformer_use_cross_attn,
            use_mlp=config.qformer_use_mlp,
            use_norm=config.qformer_use_norm,
            use_residual=config.qformer_use_residual,
        )
        # Stage 2: by default the QFormer is frozen and only acts as an
        # alignment target. When ``stage2_train_qformer_with_ctf`` is True we
        # leave it trainable so it can be updated via the Stage-1 CTF heads.
        self.stage2_train_qformer_with_ctf = bool(
            getattr(config, "stage2_train_qformer_with_ctf", False)
        )
        if config.training_stage == "stage2":
            if self.stage2_train_qformer_with_ctf:
                for p in self.qformer.parameters():
                    p.requires_grad = True
                _print(
                    "[FineAct] Stage 2: QFormer TRAINABLE "
                    "(stage2_train_qformer_with_ctf=True)"
                )
            else:
                for p in self.qformer.parameters():
                    p.requires_grad = False
                _print("[FineAct] Stage 2: QFormer frozen")

        # ── Discrete heads ──────────────────────────────────────────────
        # Built in Stage 1 always, and in Stage 2 only when
        # ``stage2_train_qformer_with_ctf`` is True (so the CTF loss can flow
        # back into the QFormer).
        _should_build_ctf = config.training_stage == "stage1" or (
            config.training_stage == "stage2" and self.stage2_train_qformer_with_ctf
        )
        # Opt-in per-embodiment path. When per_embodiment_discrete_specs is
        # False (the default), control falls through to the original
        # _build_discrete_heads call below — preserving byte-for-byte legacy
        # behavior. Per-embodiment attributes are initialised to None on
        # both branches so other methods can probe them uniformly.
        self.per_emb_discrete_heads = None
        self.per_emb_head_key = None
        self.per_emb_is_dim_discrete = None
        self.per_emb_action_dim = None
        self.per_emb_per_step_min = None
        self.per_emb_per_step_max = None
        if _should_build_ctf:
            if getattr(config, "per_embodiment_discrete_specs", False):
                self._build_per_embodiment_discrete_heads(config)
                # Legacy attrs stay None so forward() can branch on them.
                self.discrete_heads = None
                self.is_dim_discrete = None
            else:
                self._build_discrete_heads(config)
        else:
            self.discrete_heads = None
            self.is_dim_discrete = None

        # Mirror the standard processor collator for HF training.
        from rldx.model.core.processing_rldx import RLDXDataCollator

        self.collator = RLDXDataCollator(
            model_name=config.model_name,
            model_type=config.backbone_model_type,
            transformers_loading_kwargs=transformers_loading_kwargs,
        )

        # FineAct ignores memory module (gr1 default; can be added later).
        self.use_memory = False
        self.memory = None

        self._summarize_trainable()

    def _build_discrete_heads(self, config: RLDXFineActConfig) -> None:
        head_hidden_size = int(config.backbone_embedding_dim * config.ctf_head_hidden_ratio)
        action_dim = config.ctf_action_dim
        discrete_indices_set = set()
        for idx in (config.ctf_discrete_action_indices or []):
            if idx < 0:
                idx += action_dim
            discrete_indices_set.add(idx)

        per_step_min = config.ctf_per_step_action_min or [-1.0] * action_dim
        per_step_max = config.ctf_per_step_action_max or [1.0] * action_dim
        if len(per_step_min) < action_dim or len(per_step_max) < action_dim:
            raise ValueError(
                f"ctf_per_step_action_min/max must have length >= ctf_action_dim ({action_dim})."
            )
        config.ctf_per_step_action_min = list(per_step_min)
        config.ctf_per_step_action_max = list(per_step_max)

        self.discrete_heads = nn.ModuleList()
        self.is_dim_discrete = []
        for i in range(action_dim):
            if i in discrete_indices_set:
                output_classes = 2
                num_levels_for_head = 1
                self.is_dim_discrete.append(True)
            else:
                output_classes = config.ctf_num_bins
                num_levels_for_head = config.ctf_num_levels
                self.is_dim_discrete.append(False)
            head = DiscreteActionHead(
                input_dim=config.backbone_embedding_dim,
                hidden_dim=head_hidden_size,
                output_classes=output_classes,
                num_levels=num_levels_for_head,
                dropout=0.1,
            )
            self.discrete_heads.append(head)
        _print(
            f"[FineAct Stage1] Built {action_dim} discrete heads "
            f"(num_levels={config.ctf_num_levels}, num_bins={config.ctf_num_bins}, "
            f"native_discrete_indices={sorted(discrete_indices_set)})"
        )

    def _build_per_embodiment_discrete_heads(self, config: RLDXFineActConfig) -> None:
        """Per-embodiment DiscreteActionHead builder. Used only when
        ``config.per_embodiment_discrete_specs`` is True. EEF-shaped
        embodiments (action_dim == 7) optionally share a single canonical
        head set ("eef_shared") when ``config.merge_eef_discrete_heads``
        is also True; otherwise each embodiment gets its own set keyed by
        ``str(emb_id)``.

        Mirrors the FineAct reference at
        ``gr00t/model/action_head/flow_matching_action_head_*.py:700-757``.
        """
        spec_dict = getattr(config, "per_embodiment_discrete_specs_dict", None)
        if not spec_dict:
            raise ValueError(
                "per_embodiment_discrete_specs=True but "
                "per_embodiment_discrete_specs_dict is empty. The launcher "
                "(launch_train_FineAct.py) should have populated it from "
                "each dataset's meta/modality.json."
            )

        head_hidden_size = int(config.backbone_embedding_dim * config.ctf_head_hidden_ratio)
        merge_eef = bool(getattr(config, "merge_eef_discrete_heads", False))

        # Materialise as plain Python dicts; only the ModuleDict (with its
        # nn.ModuleList values) participates in autograd / state_dict.
        self.per_emb_discrete_heads = nn.ModuleDict()
        self.per_emb_head_key: Dict[int, str] = {}
        self.per_emb_is_dim_discrete: Dict[int, List[bool]] = {}
        self.per_emb_action_dim: Dict[int, int] = {}
        self.per_emb_per_step_min: Dict[int, List[float]] = {}
        self.per_emb_per_step_max: Dict[int, List[float]] = {}

        _eef_canonical_key: Optional[str] = None
        _eef_canonical_is_discrete: Optional[List[bool]] = None

        def _build_head_list(
            a_dim: int, d_idx: List[int]
        ) -> Tuple[nn.ModuleList, List[bool]]:
            d_set = set()
            for idx in d_idx:
                if idx < 0:
                    idx += a_dim
                d_set.add(idx)
            heads = nn.ModuleList()
            is_discrete: List[bool] = []
            for i in range(a_dim):
                if i in d_set:
                    output_classes = 2
                    num_levels_for_head = 1
                    is_discrete.append(True)
                else:
                    output_classes = config.ctf_num_bins
                    num_levels_for_head = config.ctf_num_levels
                    is_discrete.append(False)
                heads.append(
                    DiscreteActionHead(
                        input_dim=config.backbone_embedding_dim,
                        hidden_dim=head_hidden_size,
                        output_classes=output_classes,
                        num_levels=num_levels_for_head,
                        dropout=0.1,
                    )
                )
            return heads, is_discrete

        # Sort by emb_id so the build order is deterministic across ranks.
        for emb_id in sorted(int(k) for k in spec_dict.keys()):
            spec = spec_dict[emb_id]
            a_dim = int(spec["action_dim"])
            d_idx = list(spec.get("discrete_indices", []))
            p_min = list(spec.get("per_step_min", [-1.0] * a_dim))
            p_max = list(spec.get("per_step_max", [1.0] * a_dim))
            if len(p_min) < a_dim or len(p_max) < a_dim:
                raise ValueError(
                    f"per_step_min/max for emb_id={emb_id} shorter than action_dim={a_dim}."
                )
            is_eef = (a_dim == 7)
            if merge_eef and is_eef:
                if _eef_canonical_key is None:
                    heads, is_discrete = _build_head_list(a_dim, d_idx)
                    _eef_canonical_key = "eef_shared"
                    _eef_canonical_is_discrete = is_discrete
                    self.per_emb_discrete_heads[_eef_canonical_key] = heads
                    _print(
                        f"[merge_eef] built canonical EEF heads from emb_id={emb_id} "
                        f"-> key='{_eef_canonical_key}' (action_dim={a_dim})"
                    )
                else:
                    is_discrete = list(_eef_canonical_is_discrete)
                    _print(
                        f"[merge_eef] emb_id={emb_id} -> reuse '{_eef_canonical_key}' "
                        f"(canonical from earlier emb)"
                    )
                head_key = _eef_canonical_key
            else:
                head_key = str(emb_id)
                heads, is_discrete = _build_head_list(a_dim, d_idx)
                self.per_emb_discrete_heads[head_key] = heads
                _print(
                    f"[per-emb] emb_id={emb_id} (action_dim={a_dim}) -> key='{head_key}'"
                )
            self.per_emb_head_key[emb_id] = head_key
            self.per_emb_is_dim_discrete[emb_id] = is_discrete
            self.per_emb_action_dim[emb_id] = a_dim
            self.per_emb_per_step_min[emb_id] = p_min
            self.per_emb_per_step_max[emb_id] = p_max

        _print(
            f"[FineAct Stage1] Built per-embodiment discrete heads "
            f"(unique_head_sets={len(self.per_emb_discrete_heads)}, "
            f"covered_emb_ids={sorted(self.per_emb_action_dim.keys())}, "
            f"merge_eef={merge_eef})"
        )

    def _strip_cog_tokens_for_qformer(
        self, hidden: torch.Tensor, mask: Optional[torch.Tensor]
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """If ``qformer_exclude_cog_tokens`` is set, drop the trailing
        ``n_cog_tokens`` positions from ``hidden`` (and ``mask``). Cog token
        embeddings are always appended at the END of the LLM sequence
        (see adapter_FineAct.py line ~203), so a suffix slice is exact."""
        if not getattr(self.config, "qformer_exclude_cog_tokens", False):
            return hidden, mask
        n_cog = int(getattr(self.config, "n_cog_tokens", 0))
        if n_cog <= 0 or hidden.shape[1] <= n_cog:
            return hidden, mask
        hidden = hidden[:, :-n_cog, :]
        if mask is not None:
            mask = mask[:, :-n_cog]
        return hidden, mask

    def _summarize_trainable(self) -> None:
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        _print(
            f"[FineAct] total params: {total_params:,}, trainable: {trainable_params:,} "
            f"({100 * trainable_params / total_params:.2f}%)"
        )

    # ── Standard model plumbing ─────────────────────────────────────────
    @property
    def device(self):
        return next(iter(self.parameters())).device

    @property
    def dtype(self):
        return next(iter(self.parameters())).dtype

    def prepare_input(self, inputs: dict) -> Tuple[BatchFeature, BatchFeature]:
        if "vlm_content" in inputs:
            vlm_content_list = inputs["vlm_content"]
            if not isinstance(vlm_content_list, list):
                vlm_content_list = [vlm_content_list]
            prep = self.collator([{"vlm_content": vlm} for vlm in vlm_content_list])["inputs"]
            inputs.pop("vlm_content")
            inputs.update(prep)

        backbone_inputs = self.backbone.prepare_input(inputs)
        action_inputs = self.action_model.prepare_input(inputs)

        def to_device_with_dtype(x):
            if not torch.is_tensor(x):
                return x
            if torch.is_floating_point(x):
                return x.to(self.device, dtype=self.dtype)
            else:
                return x.to(self.device)

        backbone_inputs = tree.map_structure(to_device_with_dtype, backbone_inputs)
        action_inputs = tree.map_structure(to_device_with_dtype, action_inputs)
        return backbone_inputs, action_inputs

    # ── Forward (training) ──────────────────────────────────────────────
    def forward(self, inputs: dict) -> BatchFeature:
        backbone_inputs, action_inputs = self.prepare_input(inputs)
        backbone_outputs = self.backbone(backbone_inputs)

        if self.config.training_stage == "stage1":
            return self._forward_stage1(backbone_outputs, action_inputs)
        else:
            return self._forward_stage2(backbone_outputs, action_inputs)

    def _forward_stage1(
        self, backbone_outputs: BatchFeature, action_inputs: BatchFeature
    ) -> BatchFeature:
        # Stage 1 backbone is truncated to the boundary layer; its
        # backbone_features is the FULL hidden state at that layer.
        full_hidden = backbone_outputs["backbone_features"]
        full_mask = backbone_outputs.get("backbone_attention_mask", None)

        qf_ctx, qf_mask = self._strip_cog_tokens_for_qformer(full_hidden, full_mask)
        qformer_out = self.qformer(context=qf_ctx, context_mask=qf_mask)

        # Replace backbone features with QFormer queries for the action model.
        action_backbone = BatchFeature(
            data={
                "backbone_features": qformer_out,
                "backbone_attention_mask": torch.ones(
                    qformer_out.shape[0],
                    qformer_out.shape[1],
                    device=qformer_out.device,
                    dtype=full_mask.dtype if full_mask is not None else torch.long,
                ),
            }
        )
        action_outputs = self.action_model(action_backbone, action_inputs)

        # CTF discrete loss. When per_embodiment_discrete_specs is False
        # (default) the else-branch reproduces the legacy single-head call
        # byte-for-byte.
        if getattr(self.config, "per_embodiment_discrete_specs", False):
            ctf_loss = compute_ctf_discrete_loss_per_embodiment(
                qformer_y_pred=qformer_out,
                actions=action_inputs.action,
                embodiment_id=action_inputs.embodiment_id,
                per_emb_discrete_heads=self.per_emb_discrete_heads,
                per_emb_head_key=self.per_emb_head_key,
                per_emb_is_dim_discrete=self.per_emb_is_dim_discrete,
                per_emb_action_dim=self.per_emb_action_dim,
                per_emb_per_step_min=self.per_emb_per_step_min,
                per_emb_per_step_max=self.per_emb_per_step_max,
                action_horizon=self.config.action_horizon,
                ctf_num_levels=self.config.ctf_num_levels,
                ctf_num_bins=self.config.ctf_num_bins,
                zero_touch_unused=bool(
                    getattr(self.config, "zero_touch_unused_discrete_heads", False)
                ),
            )
        else:
            ctf_loss = compute_ctf_discrete_loss(
                qformer_y_pred=qformer_out,
                actions=action_inputs.action,
                discrete_heads=self.discrete_heads,
                is_dim_discrete=self.is_dim_discrete,
                per_step_action_min=self.config.ctf_per_step_action_min,
                per_step_action_max=self.config.ctf_per_step_action_max,
                action_horizon=self.config.action_horizon,
                ctf_num_levels=self.config.ctf_num_levels,
                ctf_num_bins=self.config.ctf_num_bins,
            )

        action_loss_w = float(self.config.fineact_action_loss_weight)
        ctf_loss_w = float(self.config.fineact_ctf_loss_weight)
        total = action_loss_w * action_outputs["loss"] + ctf_loss_w * ctf_loss
        action_outputs["loss"] = total
        action_outputs["ctf_loss"] = ctf_loss
        return action_outputs

    def _forward_stage2(
        self, backbone_outputs: BatchFeature, action_inputs: BatchFeature
    ) -> BatchFeature:
        intermediate = backbone_outputs.get("intermediate_features", None)
        intermediate_mask = backbone_outputs.get("intermediate_attention_mask", None)
        if intermediate is None:
            raise RuntimeError(
                "Stage 2 backbone did not expose intermediate_features. Ensure "
                "VTCQwen3VLBackboneFineAct.expose_intermediate=True and "
                "intermediate_layer_index is set."
            )

        qf_ctx, qf_mask = self._strip_cog_tokens_for_qformer(intermediate, intermediate_mask)

        if self.stage2_train_qformer_with_ctf:
            # QFormer is trained via Stage-1 CTF heads. Detach the backbone
            # context so the CTF/discrete-head gradient stops at the QFormer
            # input and does NOT flow back into the LLM/cog_emb — we want CTF
            # to update only qformer.* and discrete_heads.* parameters. Then
            # run QFormer with autograd so the discrete-head loss reaches its
            # params, and use a detached copy as the alignment target so the
            # cosine-similarity loss does NOT update the QFormer either
            # (gradient only updates the MSAT-side projector).
            qf_ctx = qf_ctx.detach()
            qformer_out = self.qformer(context=qf_ctx, context_mask=qf_mask)
            qformer_target = qformer_out.detach()
        else:
            # Default Stage 2: frozen QFormer used only as alignment target.
            qformer_was_training = self.qformer.training
            self.qformer.eval()
            with torch.no_grad():
                qformer_out = self.qformer(context=qf_ctx, context_mask=qf_mask)
            if qformer_was_training:
                self.qformer.train()
            qformer_target = qformer_out

        # Strip intermediate fields from backbone_outputs before passing to
        # action model (action model only uses backbone_features +
        # backbone_attention_mask).
        action_backbone = BatchFeature(
            data={
                "backbone_features": backbone_outputs["backbone_features"],
                "backbone_attention_mask": backbone_outputs.get("backbone_attention_mask", None),
            }
        )
        action_outputs = self.action_model(action_backbone, action_inputs, qformer_target=qformer_target)

        # CTF loss feeds the grad-carrying QFormer output to the Stage-1
        # discrete heads. This is the only signal that updates the QFormer in
        # this mode. Branches mirror _forward_stage1: per-embodiment path is
        # only taken when the opt-in flag is on AND its head structure was
        # actually built in __init__; else legacy single-head path.
        _use_per_emb = (
            getattr(self.config, "per_embodiment_discrete_specs", False)
            and self.per_emb_discrete_heads is not None
        )
        if self.stage2_train_qformer_with_ctf and (
            self.discrete_heads is not None or _use_per_emb
        ):
            if _use_per_emb:
                ctf_loss = compute_ctf_discrete_loss_per_embodiment(
                    qformer_y_pred=qformer_out,
                    actions=action_inputs.action,
                    embodiment_id=action_inputs.embodiment_id,
                    per_emb_discrete_heads=self.per_emb_discrete_heads,
                    per_emb_head_key=self.per_emb_head_key,
                    per_emb_is_dim_discrete=self.per_emb_is_dim_discrete,
                    per_emb_action_dim=self.per_emb_action_dim,
                    per_emb_per_step_min=self.per_emb_per_step_min,
                    per_emb_per_step_max=self.per_emb_per_step_max,
                    action_horizon=self.config.action_horizon,
                    ctf_num_levels=self.config.ctf_num_levels,
                    ctf_num_bins=self.config.ctf_num_bins,
                    zero_touch_unused=bool(
                        getattr(self.config, "zero_touch_unused_discrete_heads", False)
                    ),
                )
            else:
                ctf_loss = compute_ctf_discrete_loss(
                    qformer_y_pred=qformer_out,
                    actions=action_inputs.action,
                    discrete_heads=self.discrete_heads,
                    is_dim_discrete=self.is_dim_discrete,
                    per_step_action_min=self.config.ctf_per_step_action_min,
                    per_step_action_max=self.config.ctf_per_step_action_max,
                    action_horizon=self.config.action_horizon,
                    ctf_num_levels=self.config.ctf_num_levels,
                    ctf_num_bins=self.config.ctf_num_bins,
                )
            ctf_w = float(getattr(self.config, "stage2_ctf_loss_weight", 1.0))
            action_outputs["loss"] = action_outputs["loss"] + ctf_w * ctf_loss
            action_outputs["ctf_loss"] = ctf_loss

        return action_outputs

    # ── Inference ───────────────────────────────────────────────────────
    def get_action(self, inputs: dict = None, **kwargs) -> BatchFeature:
        if inputs is None:
            inputs = kwargs
        elif kwargs:
            collision = set(inputs).intersection(kwargs)
            if collision:
                raise ValueError(
                    f"get_action: keys collide between inputs dict and top-level kwargs: "
                    f"{sorted(collision)}."
                )
            inputs = {**inputs, **kwargs}

        # Memory not supported in FineAct yet; just drop the key.
        inputs.pop("reset_memory", None)

        backbone_inputs, action_inputs = self.prepare_input(inputs)
        backbone_outputs = self.backbone(backbone_inputs)

        if self.config.training_stage == "stage1":
            # Stage 1 inference is not the deployment path; mirror Stage-1
            # training: feed QFormer output to action model. No alignment loss.
            full_hidden = backbone_outputs["backbone_features"]
            full_mask = backbone_outputs.get("backbone_attention_mask", None)
            qf_ctx, qf_mask = self._strip_cog_tokens_for_qformer(full_hidden, full_mask)
            qformer_out = self.qformer(context=qf_ctx, context_mask=qf_mask)
            action_backbone = BatchFeature(
                data={
                    "backbone_features": qformer_out,
                    "backbone_attention_mask": torch.ones(
                        qformer_out.shape[0],
                        qformer_out.shape[1],
                        device=qformer_out.device,
                        dtype=full_mask.dtype if full_mask is not None else torch.long,
                    ),
                }
            )
            return self.action_model.get_action(action_backbone, action_inputs)

        # Stage 2 deployment: action model alone (uses learnable reasoning
        # tokens through MSAT — no QFormer call needed at inference).
        action_backbone = BatchFeature(
            data={
                "backbone_features": backbone_outputs["backbone_features"],
                "backbone_attention_mask": backbone_outputs.get("backbone_attention_mask", None),
            }
        )
        return self.action_model.get_action(action_backbone, action_inputs)


# Register with HuggingFace AutoConfig/AutoModel so saved checkpoints can be
# loaded via from_pretrained (mirrors the registration pattern in
# ``rldx/model/core/rldx.py``).
AutoConfig.register("RLDX-1-FineAct", RLDXFineActConfig)
AutoModel.register(RLDXFineActConfig, RLDXFineAct)
