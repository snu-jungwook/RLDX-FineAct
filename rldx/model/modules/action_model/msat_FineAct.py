"""MSAT_FineAct: MSAT subclass that tracks hidden states from BOTH double and single
stream blocks so the FineAct Stage 2 alignment loss can read the SA-stream output at
any block index (e.g. 3/4 depth = block 9 of 12 with the default 4 double + 8 single).

The base class only tracks the SA stream after each double block; learnable alignment
tokens placed inside SA need to be readable after intermediate single blocks too.
"""

from typing import Optional

import torch
from torch import nn

from rldx.model.modules.action_model.blocks import ModulationOut
from rldx.model.modules.action_model.msat import MSAT


class MSATFineAct(MSAT):
    """MSAT variant that returns a per-block list of SA-stream hidden states."""

    def _forward_inner(
        self,
        sa_embs,
        vl_embs,
        timesteps,
        return_all_hidden_states=False,
        encoder_attention_mask=None,
        physics_embs=None,
        physics_attention_mask=None,
    ):
        # Physics path is not used by FineAct training; defer to the base impl
        # (which does not track single-block hidden states, but FineAct does
        # not exercise this branch).
        if self.use_physics and physics_embs is not None:
            return super()._forward_inner(
                sa_embs,
                vl_embs,
                timesteps,
                return_all_hidden_states=return_all_hidden_states,
                encoder_attention_mask=encoder_attention_mask,
                physics_embs=physics_embs,
                physics_attention_mask=physics_attention_mask,
            )

        temb = self.timestep_encoder(timesteps)

        time_token = None
        has_time_token = False
        if self.temb_type == "input_token":
            t_emb = self.time_token_proj(temb).unsqueeze(1)
            time_token = t_emb.repeat(1, self.num_temb_tokens, 1)
            has_time_token = True

        N_vl_for_single = None

        shared_modulations = None
        shared_single_modulation = None
        if self.temb_type == "shared_mod":
            sa_mod1_raw, sa_mod2_raw = self.shared_sa_mod(temb)
            vl_mod1_raw, vl_mod2_raw = self.shared_vl_mod(temb)
            shared_modulations = {
                "sa_mod1_raw": sa_mod1_raw,
                "sa_mod2_raw": sa_mod2_raw,
                "vl_mod1_raw": vl_mod1_raw,
                "vl_mod2_raw": vl_mod2_raw,
            }
            shared_single_mod_raw, _ = self.shared_single_mod(temb)
            if hasattr(self, "shared_single_mod_proj"):
                shared_single_modulation = ModulationOut(
                    shift=self.shared_single_mod_proj(shared_single_mod_raw.shift),
                    scale=self.shared_single_mod_proj(shared_single_mod_raw.scale),
                    gate=self.shared_single_mod_proj(shared_single_mod_raw.gate),
                )
            else:
                shared_single_modulation = shared_single_mod_raw

        sa, vl = sa_embs.contiguous(), vl_embs.contiguous()

        # Prepend time_token to SA: [time_token | S | (R) | A]
        if has_time_token:
            sa = torch.cat([time_token, sa], dim=1)

        all_hidden = [sa]

        pe = None
        if self.use_rope:
            B = sa.shape[0]
            N_vl = vl.shape[1]
            N_sa_total = sa.shape[1]
            device = sa.device

            total_len = N_vl + N_sa_total
            ids = torch.zeros(B, total_len, 2, dtype=torch.long, device=device)
            sa_stream_start_idx = N_vl

            if self.positional_embeddings == "rope_sa_only":
                current_idx = sa_stream_start_idx
                if has_time_token:
                    ids[:, current_idx : current_idx + self.num_temb_tokens, 1] = (
                        torch.arange(self.num_temb_tokens, device=device).unsqueeze(0).expand(B, -1)
                    )
                    current_idx += self.num_temb_tokens
                sa_len = N_sa_total - (self.num_temb_tokens if has_time_token else 0)
                start_pos = self.num_temb_tokens if has_time_token else 0
                ids[:, current_idx:, 1] = (
                    torch.arange(start_pos, start_pos + sa_len, device=device)
                    .unsqueeze(0)
                    .expand(B, -1)
                )
            elif self.positional_embeddings == "rope_vl_sa":
                ids[:, :N_vl, 0] = torch.arange(N_vl, device=device).unsqueeze(0).expand(B, -1)
                current_idx = sa_stream_start_idx
                if has_time_token:
                    ids[:, current_idx : current_idx + self.num_temb_tokens, 1] = (
                        torch.arange(self.num_temb_tokens, device=device).unsqueeze(0).expand(B, -1)
                    )
                    current_idx += self.num_temb_tokens
                sa_len = N_sa_total - (self.num_temb_tokens if has_time_token else 0)
                start_pos = (self.num_temb_tokens if has_time_token else 0) + 1
                ids[:, current_idx:, 1] = (
                    torch.arange(start_pos, start_pos + sa_len, device=device)
                    .unsqueeze(0)
                    .expand(B, -1)
                )

            pe = self.rope_embedder(ids)

        block_idx = 0
        for blk in self.double_blocks:
            sa, vl = blk(
                sa,
                vl,
                temb,
                pe=pe,
                shared_modulations=shared_modulations,
                has_time_token=has_time_token,
                block_idx=block_idx,
                encoder_attention_mask=encoder_attention_mask,
            )
            all_hidden.append(sa)
            block_idx += 1

        # Separate time_token before single stream block
        if has_time_token:
            time_token = sa[:, : self.num_temb_tokens, :]
            sa = sa[:, self.num_temb_tokens :, :]

        # N_action_pure here is the LENGTH of the SA stream (state + reasoning + action)
        # AFTER the time_token is stripped — this is what we need to slice off the
        # SA portion from the joint x = [VL | time | SA] in the single-stream loop.
        N_sa_pure = sa.shape[1]

        if len(self.single_blocks) > 0:
            vl_projected = self.vl_proj_to_sa(vl)
            N_vl_for_single = vl.shape[1]

            if has_time_token:
                x = torch.cat([vl_projected, time_token, sa], dim=1)
            else:
                x = torch.cat([vl_projected, sa], dim=1)

        if len(self.single_blocks) > 0:
            pe_single = None
            if self.use_rope:
                B_single = x.shape[0]
                N_total = x.shape[1]
                device_single = x.device

                N_action_pure = sa.shape[1]
                action_start_idx_in_x = N_total - N_action_pure

                ids_single = torch.zeros(
                    B_single, N_total, 2, dtype=torch.long, device=device_single
                )

                if self.positional_embeddings == "rope_sa_only":
                    current_idx = N_vl_for_single
                    if has_time_token:
                        ids_single[:, current_idx : current_idx + self.num_temb_tokens, 1] = (
                            torch.arange(self.num_temb_tokens, device=device_single)
                            .unsqueeze(0)
                            .expand(B_single, -1)
                        )
                        current_idx += self.num_temb_tokens
                    start_pos = (self.num_temb_tokens if has_time_token else 0) + 1
                    ids_single[:, action_start_idx_in_x:, 1] = (
                        torch.arange(start_pos, start_pos + N_action_pure, device=device_single)
                        .unsqueeze(0)
                        .expand(B_single, -1)
                    )
                elif self.positional_embeddings == "rope_vl_sa":
                    ids_single[:, :N_vl_for_single, 0] = (
                        torch.arange(N_vl_for_single, device=device_single)
                        .unsqueeze(0)
                        .expand(B_single, -1)
                    )
                    current_idx = N_vl_for_single
                    if has_time_token:
                        ids_single[:, current_idx : current_idx + self.num_temb_tokens, 1] = (
                            torch.arange(self.num_temb_tokens, device=device_single)
                            .unsqueeze(0)
                            .expand(B_single, -1)
                        )
                        current_idx += self.num_temb_tokens
                    start_pos = (self.num_temb_tokens if has_time_token else 0) + 1
                    ids_single[:, action_start_idx_in_x:, 1] = (
                        torch.arange(start_pos, start_pos + N_action_pure, device=device_single)
                        .unsqueeze(0)
                        .expand(B_single, -1)
                    )

                pe_single = self.rope_embedder(ids_single)

            single_attn_mask = None
            if encoder_attention_mask is not None:
                B_mask = x.shape[0]
                N_x = x.shape[1]
                N_vl_mask = N_vl_for_single
                N_rest = N_x - N_vl_mask
                rest_mask = torch.ones(
                    B_mask, N_rest, device=x.device, dtype=encoder_attention_mask.dtype
                )
                kv_mask = torch.cat([encoder_attention_mask, rest_mask], dim=1)
                single_attn_mask = kv_mask[:, None, None, :]
                single_attn_mask = torch.where(
                    single_attn_mask == 0,
                    torch.tensor(float("-inf"), device=x.device, dtype=x.dtype),
                    torch.tensor(0.0, device=x.device, dtype=x.dtype),
                )

            for blk in self.single_blocks:
                x = blk(
                    x,
                    temb,
                    pe=pe_single if pe_single is not None else pe,
                    shared_modulation=shared_single_modulation,
                    time_token=time_token if has_time_token else None,
                    block_idx=block_idx,
                    attn_mask=single_attn_mask,
                )
                block_idx += 1
                # Track SA-stream hidden state at this block depth so FineAct
                # alignment can read out learnable-token positions later.
                if return_all_hidden_states:
                    all_hidden.append(x[:, -N_sa_pure:, :])

            sa = x[:, -N_sa_pure:, :]

        out = self._output_projection(sa, temb)

        if return_all_hidden_states:
            return out, all_hidden
        return out
