"""RLDXFineActPipeline: pipeline for two-stage FineAct training.

Builds the FineAct model and handles:
  - Loading weights from a base PT-VLA checkpoint via the standard
    ``start_from_checkpoint`` mechanism (Stage 1 + Stage 2).
  - Stage 2 only: also loading the Stage-1 QFormer weights (from a
    second checkpoint path passed via ``config.model.qformer_ckpt_path``).
    Only the ``qformer.*`` keys are pulled in; everything else from
    Stage 1 is ignored (Stage 2 starts the VLA fresh from PT, per design).
"""

import json
from pathlib import Path
from typing import Dict

import numpy as np
from rldx.configs.base_config import Config
from rldx.configs.model.rldx_FineAct import RLDXFineActConfig
from rldx.data.dataset.factory import DatasetFactory
from rldx.experiment.dist_utils import get_rank
from rldx.model.core.processing_rldx import RLDXProcessor
from rldx.model.core.rldx_FineAct import RLDXFineAct
from rldx.model.pipeline import ModelPipeline
from rldx.model.registry import register_model
from rldx.utils.dist import rank_zero_print as _print
from safetensors import safe_open
from termcolor import colored
import torch
from transformers import AutoProcessor
import transformers.modeling_utils as modeling_utils


_COMPLEX_TENSOR_SKIP_KEYS = {
    "action_model.model.rope_embedder.freqs_cis_0",
    "action_model.model.rope_embedder.freqs_cis_1",
}


def _load_checkpoint_state_dict(ckpt_path: Path, _patched_loader, skip_keys: set) -> Dict:
    if (ckpt_path / "model.safetensors.index.json").exists():
        with open(ckpt_path / "model.safetensors.index.json") as _f:
            index = json.load(_f)
        shard_files = set(index["weight_map"].values())
        full_state_dict: Dict[str, torch.Tensor] = {}
        for shard_file in sorted(shard_files):
            shard_dict = _patched_loader(str(ckpt_path / shard_file))
            for k in skip_keys:
                shard_dict.pop(k, None)
            full_state_dict.update(shard_dict)
        return full_state_dict
    elif (ckpt_path / "model.safetensors").exists():
        state_dict = _patched_loader(str(ckpt_path / "model.safetensors"))
        for k in skip_keys:
            state_dict.pop(k, None)
        return state_dict
    raise FileNotFoundError(f"No model weights found in {ckpt_path}")


def _load_state_dict_with_shape_filter(model, state_dict: dict, skip_keys: set):
    model_state = model.state_dict()
    filtered = {}
    shape_mismatched = []
    for key, value in state_dict.items():
        if key in skip_keys:
            continue
        if key in model_state:
            if value.shape == model_state[key].shape:
                filtered[key] = value
            else:
                shape_mismatched.append(
                    f"  {key}: ckpt={list(value.shape)} vs model={list(model_state[key].shape)}"
                )
    missing, unexpected = model.load_state_dict(filtered, strict=False)
    missing = [k for k in missing if k not in skip_keys]
    return missing, unexpected, shape_mismatched


def convert_tensors_to_lists(obj):
    if torch.is_tensor(obj) or isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {key: convert_tensors_to_lists(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [convert_tensors_to_lists(item) for item in obj]
    return obj


class RLDXFineActPipeline(ModelPipeline):
    model_class = RLDXFineAct
    processor_class = RLDXProcessor

    def __init__(self, config: Config, save_cfg_dir: Path):
        super().__init__(config)
        self.save_cfg_dir = save_cfg_dir

        transformers_loading_kwargs = {
            "trust_remote_code": self.config.training.transformers_trust_remote_code,
            "local_files_only": self.config.training.transformers_local_files_only,
        }
        if self.model_config.model_revision is not None:
            transformers_loading_kwargs["revision"] = self.model_config.model_revision
        if self.config.training.transformers_cache_dir is not None:
            transformers_loading_kwargs["cache_dir"] = self.config.training.transformers_cache_dir
        if self.config.training.transformers_access_token is not None:
            transformers_loading_kwargs["token"] = self.config.training.transformers_access_token

        self.transformers_loading_kwargs = transformers_loading_kwargs

    @property
    def model_config(self):
        return self.config.model

    def setup(self):
        self.model = self._create_model()
        self.train_dataset, self.eval_dataset = self._create_dataset(self.save_cfg_dir)
        self.data_collator = self._create_collator()

    def _create_model(self):
        cfg: RLDXFineActConfig = self.config.model

        if self.config.training.start_from_checkpoint is not None:
            ckpt_path = Path(self.config.training.start_from_checkpoint)
            _print(f"\n[FineAct] Loading PT-VLA checkpoint from {ckpt_path}")

            _orig = modeling_utils.load_state_dict

            def _patched(checkpoint_file, *args, **kwargs):
                if str(checkpoint_file).endswith(".safetensors"):
                    tensors = {}
                    with safe_open(checkpoint_file, framework="pt") as f:
                        for key in f.keys():
                            t = f.get_tensor(key)
                            if t.is_complex():
                                continue
                            tensors[key] = t.contiguous()
                    return tensors
                return _orig(checkpoint_file, *args, **kwargs)

            modeling_utils.load_state_dict = _patched

            loading_kwargs = {**self.transformers_loading_kwargs, "skip_pretrained_weights": True}
            model = self.model_class(cfg, transformers_loading_kwargs=loading_kwargs)

            state_dict = _load_checkpoint_state_dict(ckpt_path, _patched, _COMPLEX_TENSOR_SKIP_KEYS)

            from rldx.model.modules.action_model.physics_head import remap_physics_keys

            state_dict = remap_physics_keys(state_dict)

            missing_keys, unexpected_keys, shape_mismatched = _load_state_dict_with_shape_filter(
                model, state_dict, _COMPLEX_TENSOR_SKIP_KEYS
            )

            if shape_mismatched:
                _print(
                    colored(
                        f"[FineAct] Shape-mismatched keys ({len(shape_mismatched)}):", "yellow"
                    )
                )
                for msg in shape_mismatched:
                    _print(colored(msg, "yellow"))

            if missing_keys:
                _print(
                    colored(
                        f"[FineAct] Missing keys (newly added FineAct modules, "
                        f"{len(missing_keys)}):",
                        "yellow",
                    )
                )
                for k in missing_keys[:60]:
                    _print(colored(f"  {k}", "yellow"))
                if len(missing_keys) > 60:
                    _print(colored(f"  ... and {len(missing_keys) - 60} more", "yellow"))

            if unexpected_keys:
                _print(
                    colored(
                        f"[FineAct] Unexpected keys from PT-VLA ckpt ({len(unexpected_keys)}):",
                        "yellow",
                    )
                )
                for k in unexpected_keys[:30]:
                    _print(colored(f"  {k}", "yellow"))
                if len(unexpected_keys) > 30:
                    _print(colored(f"  ... and {len(unexpected_keys) - 30} more", "yellow"))

            mask_token_missing = any("mask_token" in key for key in missing_keys)
            if (
                mask_token_missing
                and getattr(model.action_model, "mask_token", None) is not None
            ):
                with torch.no_grad():
                    model.action_model.mask_token.data.copy_(
                        0.02 * torch.randn_like(model.action_model.mask_token)
                    )
                _print("[FineAct] mask_token re-initialized (not in PT-VLA ckpt)")

            model._new_param_names = set(missing_keys)
            modeling_utils.load_state_dict = _orig
        else:
            model = self.model_class(cfg, transformers_loading_kwargs=self.transformers_loading_kwargs)

        # Stage 2 only: load QFormer weights from a Stage 1 checkpoint.
        if cfg.training_stage == "stage2" and cfg.qformer_ckpt_path:
            self._load_qformer_from_stage1(model, Path(cfg.qformer_ckpt_path))
            # QFormer / discrete-head params just loaded from Stage 1 are no
            # longer "newly initialized" — exempt them from the new-param
            # warmup callback so they train at the regular LR.
            if hasattr(model, "_new_param_names") and model._new_param_names:
                model._new_param_names = {
                    k for k in model._new_param_names
                    if not (k.startswith("qformer.") or k.startswith("discrete_heads."))
                }

        # Sync physics config for serialization.
        for _key in ("use_physics", "physics_delta_indices", "physics_use_flow_matching"):
            if hasattr(self.config.model, _key):
                setattr(model.config, _key, getattr(self.config.model, _key))

        _print(colored(f"\n[FineAct] Final model config: {model.config}", "yellow"))
        if get_rank() == 0:
            with open(self.save_cfg_dir / "final_model_config.json", "w") as f:
                f.write(model.config.to_filtered_json())

        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        _print(f"\n[FineAct] Total params: {total_params:,}")
        _print(
            f"[FineAct] Trainable params: {trainable_params:,} "
            f"({100 * trainable_params / total_params:.2f}%)"
        )
        return model

    def _load_qformer_from_stage1(self, model: RLDXFineAct, qformer_ckpt_path: Path) -> None:
        """Load Stage-1 weights (QFormer, plus discrete heads when needed) into
        the Stage-2 model.

        When ``stage2_train_qformer_with_ctf`` is True we also pull the
        ``discrete_heads.*`` tensors from the same checkpoint and leave the
        QFormer trainable so it can be updated via the CTF loss. Otherwise the
        QFormer is frozen (original behavior)."""
        train_qformer_with_ctf = bool(
            getattr(self.config.model, "stage2_train_qformer_with_ctf", False)
        )
        _print(f"\n[FineAct] Loading QFormer weights from Stage 1 ckpt: {qformer_ckpt_path}")

        def _patched(checkpoint_file, *args, **kwargs):
            if str(checkpoint_file).endswith(".safetensors"):
                tensors = {}
                with safe_open(checkpoint_file, framework="pt") as f:
                    for key in f.keys():
                        t = f.get_tensor(key)
                        if t.is_complex():
                            continue
                        tensors[key] = t.contiguous()
                return tensors
            raise RuntimeError(f"Unexpected non-safetensors path {checkpoint_file}")

        sd = _load_checkpoint_state_dict(qformer_ckpt_path, _patched, _COMPLEX_TENSOR_SKIP_KEYS)
        # Filter to QFormer keys only.
        prefix = "qformer."
        qformer_sd = {k: v for k, v in sd.items() if k.startswith(prefix)}
        if not qformer_sd:
            raise RuntimeError(
                f"No qformer.* keys found in Stage 1 checkpoint at {qformer_ckpt_path}. "
                f"Did you point --qformer-ckpt-path to a Stage 1 RLDXFineAct checkpoint?"
            )

        # Strip the leading 'qformer.' so we can load straight into model.qformer.
        qformer_sd_stripped = {k[len(prefix) :]: v for k, v in qformer_sd.items()}
        missing, unexpected = model.qformer.load_state_dict(qformer_sd_stripped, strict=False)
        if missing:
            _print(
                colored(
                    f"[FineAct] QFormer load — missing keys: {len(missing)}", "yellow"
                )
            )
            for k in missing[:20]:
                _print(colored(f"  {k}", "yellow"))
        if unexpected:
            _print(
                colored(
                    f"[FineAct] QFormer load — unexpected keys: {len(unexpected)}", "yellow"
                )
            )
            for k in unexpected[:20]:
                _print(colored(f"  {k}", "yellow"))

        if train_qformer_with_ctf:
            for p in model.qformer.parameters():
                p.requires_grad = True
            _print(
                colored(
                    f"[FineAct] Loaded {len(qformer_sd_stripped)} QFormer tensors "
                    f"(TRAINABLE — stage2_train_qformer_with_ctf=True).",
                    "green",
                )
            )
        else:
            for p in model.qformer.parameters():
                p.requires_grad = False
            _print(
                colored(
                    f"[FineAct] Loaded {len(qformer_sd_stripped)} QFormer tensors (frozen).",
                    "green",
                )
            )

        # Discrete heads: only relevant when training QFormer with CTF in Stage 2.
        if train_qformer_with_ctf:
            if getattr(model, "discrete_heads", None) is None:
                raise RuntimeError(
                    "stage2_train_qformer_with_ctf=True but model.discrete_heads is None. "
                    "Build path in RLDXFineAct.__init__ should have constructed them."
                )
            dh_prefix = "discrete_heads."
            dh_sd = {
                k[len(dh_prefix) :]: v for k, v in sd.items() if k.startswith(dh_prefix)
            }
            if not dh_sd:
                raise RuntimeError(
                    f"stage2_train_qformer_with_ctf=True but no discrete_heads.* keys "
                    f"found in Stage 1 checkpoint at {qformer_ckpt_path}."
                )
            dh_missing, dh_unexpected = model.discrete_heads.load_state_dict(
                dh_sd, strict=False
            )
            if dh_missing:
                _print(
                    colored(
                        f"[FineAct] Discrete heads load — missing keys: {len(dh_missing)}",
                        "yellow",
                    )
                )
                for k in dh_missing[:20]:
                    _print(colored(f"  {k}", "yellow"))
            if dh_unexpected:
                _print(
                    colored(
                        f"[FineAct] Discrete heads load — unexpected keys: {len(dh_unexpected)}",
                        "yellow",
                    )
                )
                for k in dh_unexpected[:20]:
                    _print(colored(f"  {k}", "yellow"))
            _print(
                colored(
                    f"[FineAct] Loaded {len(dh_sd)} discrete_heads tensors (trainable).",
                    "green",
                )
            )

    def _get_statistics(self) -> dict[str, dict[str, dict[str, dict[str, list[float]]]]] | None:
        return None

    def _get_embodiment_id_mapping(self) -> dict[str, int]:
        return None

    def _create_dataset(self, save_cfg_dir: Path):
        _use_pretrained_processor = self.config.training.start_from_checkpoint is not None

        if _use_pretrained_processor:
            processor = AutoProcessor.from_pretrained(
                Path(self.config.training.start_from_checkpoint) / "processor",
                modality_configs=self.config.data.modality_configs,
                image_max_area=self.model_config.image_max_area,
                image_resize_m=self.model_config.image_resize_m,
                random_crop_fraction=self.model_config.random_crop_fraction,
                random_rotation_angle=self.model_config.random_rotation_angle,
                color_jitter_params=self.model_config.color_jitter_params,
                model_name=self.model_config.model_name,
                model_type=self.model_config.backbone_model_type,
                formalize_language=self.model_config.formalize_language,
                apply_sincos_state_encoding=self.model_config.apply_sincos_state_encoding,
                max_action_horizon=self.model_config.action_horizon,
                transformers_loading_kwargs=self.transformers_loading_kwargs,
                use_relative_action=self.model_config.use_relative_action,
                memory_length=getattr(self.model_config, "memory_length", 1)
                if getattr(self.model_config, "use_memory", False)
                else 1,
                general_embodiment_train_ratio=getattr(
                    self.model_config, "general_embodiment_train_ratio", 0
                ),
                conversation_image_first=getattr(
                    self.model_config, "conversation_image_first", False
                ),
                physics_keys=getattr(self.model_config, "physics_keys", None),
                physics_dims=getattr(self.model_config, "physics_dims", None),
                allow_missing_physics=getattr(self.model_config, "allow_missing_physics", False),
                **self.transformers_loading_kwargs,
            )
        else:
            processor = self.processor_class(
                modality_configs=self.config.data.modality_configs,
                statistics=self._get_statistics(),
                use_percentiles=self.model_config.use_percentiles,
                embodiment_id_mapping=self._get_embodiment_id_mapping(),
                image_max_area=self.model_config.image_max_area,
                image_resize_m=self.model_config.image_resize_m,
                random_crop_fraction=self.model_config.random_crop_fraction,
                random_rotation_angle=self.model_config.random_rotation_angle,
                color_jitter_params=self.model_config.color_jitter_params,
                model_name=self.model_config.model_name,
                model_type=self.model_config.backbone_model_type,
                formalize_language=self.model_config.formalize_language,
                max_state_dim=self.model_config.max_state_dim,
                max_action_dim=self.model_config.max_action_dim,
                apply_sincos_state_encoding=self.model_config.apply_sincos_state_encoding,
                max_action_horizon=self.model_config.action_horizon,
                transformers_loading_kwargs=self.transformers_loading_kwargs,
                use_relative_action=self.model_config.use_relative_action,
                memory_length=getattr(self.model_config, "memory_length", 1)
                if getattr(self.model_config, "use_memory", False)
                else 1,
                general_embodiment_train_ratio=self.model_config.general_embodiment_train_ratio,
                conversation_image_first=getattr(
                    self.model_config, "conversation_image_first", False
                ),
                physics_keys=getattr(self.model_config, "physics_keys", None),
                physics_dims=getattr(self.model_config, "physics_dims", None),
                allow_missing_physics=getattr(self.model_config, "allow_missing_physics", False),
            )

        if get_rank() == 0:
            with open(self.save_cfg_dir / "final_processor_config.json", "w") as f:
                json.dump({k: str(v) for k, v in vars(processor).items()}, f, indent=2)

        self.processor = processor
        dataset_factory = DatasetFactory(config=self.config)
        train_dataset, eval_dataset = dataset_factory.build(processor=self.processor)

        stats = train_dataset.get_dataset_statistics()
        stats_dict = convert_tensors_to_lists(stats)
        with open(save_cfg_dir / "dataset_statistics.json", "w") as f:
            json.dump(stats_dict, f, indent=2)
        _print("[FineAct] Saved dataset statistics for inference")

        return train_dataset, eval_dataset

    def _create_collator(self):
        return self.processor.collator


register_model(RLDXFineActConfig, RLDXFineActPipeline)
