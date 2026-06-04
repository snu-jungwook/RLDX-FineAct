"""FineAct backbone adapter: extends VTCQwen3VLBackbone to expose an
intermediate-layer hidden state (= the boundary between frozen/trainable LLM
layers) so the FineAct QFormer can read the same anchor in both stages.

Stage 1: backbone is built with select_layer = (orig_select_layer -
tune_top_llm_layers); the LLM is truncated to that depth and is fully frozen.
The returned `backbone_features` is the full hidden state at the last kept
layer (cog_mode="full"). `intermediate_features` aliases that same tensor.

Stage 2: backbone is built with the original select_layer (full depth) and
cog_mode="cog_only" (the action model still sees only the trailing
n_cog_tokens at the FINAL layer). `intermediate_features` is the full hidden
state at hidden_states[intermediate_layer_index] from the SAME forward pass —
the index is set to (orig_select_layer - tune_top_llm_layers) so it points to
the output of the last frozen layer (= matches the Stage-1 anchor). The
language model's final RMSNorm is also applied to this tensor before
returning, because in Stage 1 the LLM is truncated so its last_hidden_state
(= QFormer input) has the final norm applied, but HF's hidden_states tuple
exposes raw per-layer outputs for intermediate indices — without re-applying
the norm here, Stage 2 would feed the QFormer an un-normed tensor that does
NOT match the distribution it learned in Stage 1.
"""

from typing import Optional

import torch
from torch import nn
from transformers.feature_extraction_utils import BatchFeature
from transformers.utils import is_torchdynamo_compiling

from rldx.model.modules.backbone.adapter import VTCQwen3VLBackbone
from rldx.model.modules.backbone.layer_wrapper_FineAct import (
    compress_attention_mask_like_layer_wrapper,
)
from rldx.utils.dist import rank_zero_print as _print


class VTCQwen3VLBackboneFineAct(VTCQwen3VLBackbone):
    """VTC backbone that also surfaces a frozen-boundary hidden state.

    The base class only returns ``last_hidden_state`` from the language model
    (selected via ``cog_mode``). FineAct needs the hidden state at a fixed
    intermediate layer (the boundary between frozen and trainable LLM
    layers), regardless of which stage is running, so the QFormer always
    cross-attends to features at the SAME representational depth.

    Args (in addition to VTCQwen3VLBackbone):
        intermediate_layer_index: HF hidden_states tuple index for the layer
            output to return as ``intermediate_features``. With N kept LLM
            layers the tuple has length N+1 ([embed, layer_0_out, ...,
            layer_{N-1}_out]); to read the output of layer (N-1-T) (the last
            frozen layer when T top layers are trainable) use index N-T.
        expose_intermediate: if False, do not bother computing /returning
            intermediate_features (for Stage 1 where last_hidden_state ==
            layer-13 output and intermediate_features would just alias).
    """

    def __init__(
        self,
        *args,
        intermediate_layer_index: Optional[int] = None,
        expose_intermediate: bool = True,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.intermediate_layer_index = intermediate_layer_index
        self.expose_intermediate = expose_intermediate
        if expose_intermediate:
            _print(
                f"[FineAct backbone] intermediate_layer_index={intermediate_layer_index} "
                f"(QFormer reads outputs.hidden_states[{intermediate_layer_index}])"
            )

    # NOTE: We must duplicate _forward_qwen_with_cog_tokens because the base
    # implementation throws away ``outputs.hidden_states`` after returning only
    # ``outputs.last_hidden_state``. Subclassing without copying would force
    # us to run the LLM twice in Stage 2.
    def _forward_qwen_with_cog_tokens_fineact(self, qwen_input: dict):
        """Mirror of base ``_forward_qwen_with_cog_tokens`` but additionally
        returns ``outputs.hidden_states`` so the caller can pick out the
        intermediate-layer hidden state."""
        input_ids = qwen_input.get("input_ids", None)
        attention_mask = qwen_input.get("attention_mask", None)
        position_ids = qwen_input.get("position_ids", None)
        past_key_values = qwen_input.get("past_key_values", None)
        inputs_embeds = qwen_input.get("inputs_embeds", None)
        pixel_values = qwen_input.get("pixel_values", None)
        pixel_values_videos = qwen_input.get("pixel_values_videos", None)
        image_grid_thw = qwen_input.get("image_grid_thw", None)
        video_grid_thw = qwen_input.get("video_grid_thw", None)
        cache_position = qwen_input.get("cache_position", None)
        image_wise_encoding = qwen_input.get("image_wise_encoding", None)
        num_views = qwen_input.get("num_views", None)
        num_frames = qwen_input.get("num_frames", None)

        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if inputs_embeds is None:
            inputs_embeds = self.qwen_model.model.get_input_embeddings()(input_ids)

        device = inputs_embeds.device
        image_mask = None
        video_mask = None

        moss_kwargs = {}
        if num_frames is not None:
            moss_kwargs["num_frames"] = (
                int(num_frames[0]) if isinstance(num_frames, torch.Tensor) else int(num_frames)
            )
        if num_views is not None:
            moss_kwargs["num_views"] = (
                int(num_views[0]) if isinstance(num_views, torch.Tensor) else int(num_views)
            )

        if pixel_values is not None:
            image_embeds, deepstack_image_embeds = self.qwen_model.model.get_image_features(
                pixel_values, image_grid_thw, **moss_kwargs
            )
            image_embeds = torch.cat(image_embeds, dim=0).to(device, inputs_embeds.dtype)
            image_mask, _ = self.qwen_model.model.get_placeholder_mask(
                input_ids, inputs_embeds=inputs_embeds, image_features=image_embeds
            )
            inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)

        if pixel_values_videos is not None:
            video_embeds, deepstack_video_embeds = self.qwen_model.model.get_video_features(
                pixel_values_videos, video_grid_thw
            )
            video_embeds = torch.cat(video_embeds, dim=0).to(device, inputs_embeds.dtype)
            _, video_mask = self.qwen_model.model.get_placeholder_mask(
                input_ids, inputs_embeds=inputs_embeds, video_features=video_embeds
            )
            inputs_embeds = inputs_embeds.masked_scatter(video_mask, video_embeds)

        visual_pos_masks = None
        deepstack_visual_embeds = None
        if image_mask is not None and video_mask is not None:
            image_mask = image_mask[..., 0]
            video_mask = video_mask[..., 0]
            visual_pos_masks = image_mask | video_mask
            deepstack_visual_embeds = []
            image_mask_joint = image_mask[visual_pos_masks]
            video_mask_joint = video_mask[visual_pos_masks]
            for img_embed, vid_embed in zip(deepstack_image_embeds, deepstack_video_embeds):
                embed_joint = img_embed.new_zeros(visual_pos_masks.sum(), img_embed.shape[-1]).to(
                    img_embed.device
                )
                embed_joint[image_mask_joint, :] = img_embed
                embed_joint[video_mask_joint, :] = vid_embed
                deepstack_visual_embeds.append(embed_joint)
        elif image_mask is not None:
            image_mask = image_mask[..., 0]
            visual_pos_masks = image_mask
            deepstack_visual_embeds = deepstack_image_embeds
        elif video_mask is not None:
            video_mask = video_mask[..., 0]
            visual_pos_masks = video_mask
            deepstack_visual_embeds = deepstack_video_embeds

        # motion module token handling (mirror of base impl)
        moss_tokens = None
        n_motion_tokens = 0
        motion_insert_pos = 0
        if self.moss_proj is not None:
            visual = self.qwen_model.model.visual
            if visual._moss_features is not None:
                moss_tokens = self._process_moss_features(
                    visual._moss_features, visual._moss_meta
                ).to(inputs_embeds.dtype)
                n_motion_tokens = moss_tokens.shape[1]
                visual._moss_features = None
                visual._moss_meta = None

        bsz = inputs_embeds.size(0)
        placeholder_token_id = 248068

        if moss_tokens is not None:
            image_token_id = self.qwen_model.model.config.image_token_id
            first_img_pos = (input_ids[0] == image_token_id).nonzero(as_tuple=True)[0][0].item()
            motion_insert_pos = first_img_pos

            text_emb = inputs_embeds[:, :first_img_pos, :]
            image_emb = inputs_embeds[:, first_img_pos:, :]
            inputs_embeds = torch.cat([text_emb, moss_tokens, image_emb], dim=1)

            text_att = attention_mask[:, :first_img_pos]
            image_att = attention_mask[:, first_img_pos:]
            moss_att = torch.ones(bsz, n_motion_tokens, dtype=attention_mask.dtype, device=device)
            attention_mask = torch.cat([text_att, moss_att, image_att], dim=1)

            text_ids = input_ids[:, :first_img_pos]
            image_ids = input_ids[:, first_img_pos:]
            moss_ids = torch.full(
                (bsz, n_motion_tokens), placeholder_token_id, dtype=input_ids.dtype, device=device
            )
            input_ids = torch.cat([text_ids, moss_ids, image_ids], dim=1)

            if visual_pos_masks is not None:
                text_vis = visual_pos_masks[:, :first_img_pos]
                image_vis = visual_pos_masks[:, first_img_pos:]
                moss_vis = torch.zeros(
                    bsz, n_motion_tokens, dtype=visual_pos_masks.dtype, device=device
                )
                visual_pos_masks = torch.cat([text_vis, moss_vis, image_vis], dim=1)

        # Append cog token embeddings (kept in both Stage 1 and Stage 2 per design).
        meta_raw = self.cog_emb.to(inputs_embeds.dtype).unsqueeze(0).expand(bsz, -1, -1)
        full_emb = torch.cat([inputs_embeds, meta_raw], dim=1)

        meta_ones = torch.ones(bsz, self.n_cog_tokens, dtype=attention_mask.dtype, device=device)
        full_att_mask = torch.cat([attention_mask, meta_ones], dim=1)

        if visual_pos_masks is not None:
            vis_pad = torch.zeros(
                bsz, self.n_cog_tokens, dtype=visual_pos_masks.dtype, device=device
            )
            visual_pos_masks = torch.cat([visual_pos_masks, vis_pad], dim=1)

        meta_ids = torch.full(
            (bsz, self.n_cog_tokens),
            placeholder_token_id,
            dtype=input_ids.dtype,
            device=device,
        )
        extended_input_ids = torch.cat([input_ids, meta_ids], dim=1)

        if position_ids is None:
            attention_mask_tensor = (
                full_att_mask
                if not isinstance(full_att_mask, dict)
                else full_att_mask["full_attention"]
            )
            if attention_mask_tensor is not None and attention_mask_tensor.ndim == 4:
                attention_mask_tensor = torch.diagonal(attention_mask_tensor[:, 0], dim1=1, dim2=2)
                if attention_mask_tensor.dtype.is_floating_point:
                    attention_mask_tensor = (
                        attention_mask_tensor / torch.finfo(attention_mask_tensor.dtype).min
                    )
                    attention_mask_tensor = (1.0 - attention_mask_tensor).int()

            prefill_compiled_stage = is_torchdynamo_compiling() and (
                (extended_input_ids is not None and extended_input_ids.shape[1] != 1)
                or (full_emb is not None and full_emb.shape[1] != 1)
            )
            prefill_noncompiled_stage = not is_torchdynamo_compiling() and (
                (cache_position is not None and cache_position[0] == 0)
                or (past_key_values is None or past_key_values.get_seq_length() == 0)
            )
            if (
                prefill_compiled_stage or prefill_noncompiled_stage
            ) or self.qwen_model.model.rope_deltas is None:
                position_ids, rope_deltas = self.qwen_model.model.get_rope_index(
                    extended_input_ids,
                    image_grid_thw,
                    video_grid_thw,
                    attention_mask=attention_mask_tensor,
                )
                self.qwen_model.model.rope_deltas = rope_deltas
            else:
                batch_size, seq_length, _ = full_emb.shape
                delta = (
                    (cache_position[0] + self.qwen_model.model.rope_deltas).to(device)
                    if cache_position is not None
                    else 0
                )
                position_ids = torch.arange(seq_length, device=device)
                position_ids = position_ids.view(1, -1).expand(batch_size, -1)
                if cache_position is not None:
                    delta = delta.repeat_interleave(batch_size // delta.shape[0], dim=0)
                position_ids = position_ids.add(delta)
                position_ids = position_ids.unsqueeze(0).expand(3, -1, -1)

        motion_drop_info = None
        if n_motion_tokens > 0 and self.motion_drop:
            motion_drop_info = {"start": motion_insert_pos, "count": n_motion_tokens}
        outputs = self.qwen_model.model.language_model(
            input_ids=extended_input_ids,
            position_ids=position_ids,
            attention_mask=full_att_mask,
            past_key_values=past_key_values,
            inputs_embeds=full_emb,
            cache_position=cache_position,
            visual_pos_masks=visual_pos_masks,
            deepstack_visual_embeds=deepstack_visual_embeds,
            output_hidden_states=True,
            image_wise_encoding=image_wise_encoding,
            num_views=num_views,
            motion_drop_info=motion_drop_info,
        )

        # LayerWrapper compresses old-frame image tokens at internal_projection
        # (and drops motion-module tokens when present) but the attention_mask
        # we held above is the pre-compression one. Rebuild it to match the
        # post-compression sequence length so QFormer cross-attention and
        # downstream consumers see consistent shapes.
        last_hs = outputs.last_hidden_state
        if last_hs.shape[1] != full_att_mask.shape[1]:
            iwe_flag = False
            if image_wise_encoding is not None:
                if isinstance(image_wise_encoding, torch.Tensor):
                    iwe_flag = (
                        bool(image_wise_encoding[0])
                        if image_wise_encoding.shape[0] > 1
                        else image_wise_encoding.bool().item()
                    )
                else:
                    iwe_flag = bool(image_wise_encoding)
            nv_for_compress = num_views if iwe_flag else None
            full_att_mask = compress_attention_mask_like_layer_wrapper(
                full_att_mask,
                extended_input_ids,
                img_pattern=[151652],
                num_views=nv_for_compress,
                motion_drop_info=motion_drop_info,
            )

        return last_hs, full_att_mask, outputs.hidden_states

    def forward_qwen(self, vl_input: BatchFeature) -> BatchFeature:
        if "pixel_values" in vl_input and vl_input["pixel_values"].ndim == 3:
            pv = vl_input["pixel_values"]
            vl_input["pixel_values"] = pv.reshape(-1, pv.shape[-1])

        if "image_grid_thw" in vl_input and vl_input["image_grid_thw"].ndim == 3:
            grid = vl_input["image_grid_thw"]
            vl_input["image_grid_thw"] = grid.reshape(-1, 3)

        image_mask = None
        if "input_ids" in vl_input:
            image_token_id = self.qwen_model.model.config.image_token_id
            image_mask = vl_input["input_ids"] == image_token_id

        if not self.use_cog_tokens:
            raise RuntimeError(
                "VTCQwen3VLBackboneFineAct expects use_cog_tokens=True (cog_emb is "
                "always appended to the LLM input in both FineAct stages)."
            )

        last_hs, attn_mask, hidden_states = self._forward_qwen_with_cog_tokens_fineact(vl_input)

        # Backbone features (action-model facing) per cog_mode.
        if self.cog_mode == "cog_only":
            features = last_hs[:, -self.n_cog_tokens :, :]
            features_mask = attn_mask[:, -self.n_cog_tokens :]
            if image_mask is not None:
                image_mask = image_mask[:, -self.n_cog_tokens :]
        else:
            features = last_hs
            features_mask = attn_mask

        features = self.qwen_linear(features)

        intermediate_features = None
        intermediate_attention_mask = None
        if self.expose_intermediate and self.intermediate_layer_index is not None:
            try:
                intermediate_features = hidden_states[self.intermediate_layer_index]
            except IndexError as e:
                raise IndexError(
                    f"intermediate_layer_index={self.intermediate_layer_index} out of range "
                    f"for hidden_states of length {len(hidden_states)}. Check select_layer "
                    f"and tune_top_llm_layers settings."
                ) from e
            # Stage 1's backbone is truncated, so its last_hidden_state is the
            # output of the last kept layer AFTER the language model's final
            # RMSNorm (Qwen3VLTextModel.forward applies `self.norm` once at
            # the end). HF's hidden_states tuple stores RAW per-layer outputs
            # for all intermediate entries and only replaces the last one with
            # the normed last_hidden_state, so reading hidden_states[k] for
            # k != len-1 gives an UN-normed tensor. Apply the same final norm
            # here so the QFormer sees the same distribution it was trained
            # on in Stage 1.
            intermediate_features = self.qwen_model.model.language_model.norm(
                intermediate_features
            )
            # Intermediate features cover the FULL sequence (text + image + cog).
            intermediate_attention_mask = attn_mask

        return features, features_mask, image_mask, intermediate_features, intermediate_attention_mask

    def forward(self, vl_input: BatchFeature) -> BatchFeature:
        self.set_frozen_modules_to_eval_mode()
        keys_to_use = [
            "input_ids",
            "attention_mask",
            "pixel_values",
            "image_grid_thw",
            "image_wise_encoding",
            "num_views",
        ]
        filtered = {k: vl_input[k] for k in keys_to_use}
        if "num_frames" in vl_input:
            filtered["num_frames"] = vl_input["num_frames"]
        vl_input = filtered
        (
            outputs,
            attention_mask,
            image_mask,
            intermediate_features,
            intermediate_attention_mask,
        ) = self.forward_qwen(vl_input)

        data = {
            "backbone_features": outputs,
            "backbone_attention_mask": attention_mask,
            "image_mask": image_mask,
        }
        if intermediate_features is not None:
            data["intermediate_features"] = intermediate_features
            data["intermediate_attention_mask"] = intermediate_attention_mask
        return BatchFeature(data=data)
