"""FineAct helper for `LayerWrapper`-style attention-mask compression.

The base ``LayerWrapper`` (rldx/model/modules/backbone/layer_wrapper.py)
compresses old-frame image tokens at ``internal_projection`` (layer 4):
they are merged into a single representative token, and motion-module
tokens inserted just before the image block are dropped at the same
layer. The wrapper applies this compression to ``kwargs["attention_mask"]``
in-flight so the next layer sees the shorter sequence, but the
``attention_mask`` returned by the language-model forward pass is the
pre-compression one.

The base FineAct adapter only exposes the trailing ``n_cog_tokens`` of
``last_hidden_state`` (``cog_only`` mode), so the length mismatch between
``last_hidden_state`` and ``attention_mask`` is invisible there. FineAct
Stage 1 (``cog_mode == "full"``) feeds the FULL hidden state to the
QFormer and tripped on the mismatch — the QFormer's MultiheadAttention
checks ``key_padding_mask.shape[1] == context.shape[1]``.

This module mirrors ``LayerWrapper.forward``'s mask-compression logic but
operates on ``(attention_mask, input_ids, ...)`` directly so it can be
called outside the language-model graph.
"""

from typing import Optional, Sequence

import torch


def _left_pad_seq_list(seqs: Sequence[torch.Tensor]) -> torch.Tensor:
    """Mirror of ``LayerWrapper.left_pad_emb_list`` for 1-D sequences."""
    rev = [s.flip(0) for s in seqs]
    padded_rev = torch.nn.utils.rnn.pad_sequence(rev, batch_first=True, padding_value=0)
    return padded_rev.flip(1)


def _get_removing_indices(
    input_ids: torch.Tensor,
    img_pattern: Sequence[int],
    num_views: Optional[Sequence[int]] = None,
):
    """Mirror of ``LayerWrapper.get_removing_indices``."""
    pat_len = len(img_pattern)
    windows = input_ids.unfold(dimension=1, size=pat_len, step=1)
    pattern_tensor = torch.tensor(list(img_pattern), device=input_ids.device).view(1, 1, -1)
    matches = (windows == pattern_tensor).all(dim=-1)

    bsz = input_ids.shape[0]
    match_lists = [
        torch.nonzero(matches[b], as_tuple=False).squeeze(-1) for b in range(bsz)
    ]
    begin_idx = torch.tensor(
        [m[0] for m in match_lists], device=input_ids.device
    ).unsqueeze(1)
    if num_views is not None:
        end_idx = torch.tensor(
            [m[-1 * int(nv)] for m, nv in zip(match_lists, num_views)],
            device=input_ids.device,
        ).unsqueeze(1)
    else:
        end_idx = torch.tensor(
            [m[-1] for m in match_lists], device=input_ids.device
        ).unsqueeze(1)
    return begin_idx, end_idx


def compress_attention_mask_like_layer_wrapper(
    attention_mask: torch.Tensor,
    input_ids: torch.Tensor,
    *,
    img_pattern: Sequence[int] = (151652,),
    num_views: Optional[Sequence[int]] = None,
    motion_drop_info: Optional[dict] = None,
) -> torch.Tensor:
    """Reproduce the attention-mask compression that ``LayerWrapper`` applies
    at ``internal_projection``.

    Args:
        attention_mask: (B, L) pre-compression attention mask.
        input_ids: (B, L) token ids matching ``attention_mask``.
        img_pattern: Image-token id pattern marking the compressible image
            block (``LayerWrapper`` default: ``[151652]``).
        num_views: When ``image_wise_encoding`` is enabled, the per-batch
            number of views — the LAST ``num_views`` image tokens are kept
            (newest frame), the rest collapse into a single token.
        motion_drop_info: ``{"start": int, "count": int}`` describing the
            motion-module token block that gets dropped at this layer
            (mirrors ``LayerWrapper``'s ``kwargs["motion_drop_info"]``).

    Returns:
        attention_mask compressed to match the post-``internal_projection``
        sequence length.
    """
    bsz, seq_len = attention_mask.shape
    device = attention_mask.device

    token_indices = torch.arange(seq_len, device=device).view(1, -1).expand(bsz, -1)
    begin_idx, end_idx = _get_removing_indices(input_ids, img_pattern, num_views=num_views)

    compress_mask = (end_idx > begin_idx).reshape(-1)
    keep_mask_front = token_indices < begin_idx
    keep_mask_back = token_indices >= end_idx

    if motion_drop_info is not None and motion_drop_info.get("count", 0) > 0:
        ms = motion_drop_info["start"]
        mc = motion_drop_info["count"]
        motion_drop_mask = (token_indices >= ms) & (token_indices < ms + mc)
        keep_mask_front = keep_mask_front & ~motion_drop_mask

    one_token = torch.ones(1, device=device, dtype=attention_mask.dtype)
    empty = attention_mask.new_empty(0)

    att_list = [
        torch.cat(
            [
                attention_mask[b][keep_mask_front[b]],
                one_token if compress_mask[b] else empty,
                attention_mask[b][keep_mask_back[b]],
            ]
        )
        for b in range(bsz)
    ]
    return _left_pad_seq_list(att_list)
